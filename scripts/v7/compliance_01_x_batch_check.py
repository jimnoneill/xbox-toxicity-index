#!/usr/bin/env python
"""Check case-study post IDs with X's batch compliance endpoint (no read credits). Usage: compliance_01_x_batch_check.py [--resume]"""
import json
import os
import sys
import time

import pandas as pd
import requests

sys.stdout.reconfigure(line_buffering=True)

DATA = os.path.expanduser("~/x_box/pipeline/data")
OUT = f"{DATA}/rehydration_20261130"
API = "https://api.x.com/2/compliance/jobs"
ARCHIVES = [("BasedMikeLee_archive_v2.parquet", "personal"), ("SenMikeLee_2022_2026.parquet", "official")]

os.makedirs(OUT, exist_ok=True)
H = {"Authorization": "Bearer " + json.load(open(os.path.expanduser("~/x_box/.secrets/x_api.json")))["bearer_token"]}
id_file = f"{OUT}/compliance_input_ids.txt"
job_file = f"{OUT}/compliance_job.json"


def auth_for(url):
    return H if url.startswith(("https://api.x.com/", "https://api.twitter.com/")) else {}


def get(url, **kw):
    for attempt in range(5):
        try:
            return requests.get(url, timeout=120, **kw)
        except requests.RequestException as e:
            print(f"network error {type(e).__name__}, retrying")
            time.sleep(30)
    sys.exit("network kept failing")


def open_job():
    lst = get(API, headers=H, params={"type": "tweets", "status": "created"})
    if lst.status_code == 200:
        now = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
        for job in lst.json().get("data", []):
            if str(job.get("upload_expires_at", ""))[:19] > now and job.get("upload_url"):
                print(f"reusing open job {job['id']}")
                return job
    for attempt in range(40):
        r = requests.post(API, headers=H, json={"type": "tweets", "name": "case_study_compliance"}, timeout=30)
        if r.status_code == 200:
            return r.json()["data"]
        print(f"create HTTP {r.status_code}: {r.text[:300]}")
        if r.status_code != 409:
            sys.exit("could not create a compliance job")
        time.sleep(60)
    sys.exit("could not create a compliance job")


if "--resume" in sys.argv:
    job = json.load(open(job_file))
else:
    ids = sorted({str(i) for f, _ in ARCHIVES for i in pd.read_parquet(f"{DATA}/{f}", columns=["id"])["id"]})
    with open(id_file, "w") as f:
        f.write("\n".join(ids) + "\n")
    job = open_job()
    with open(job_file, "w") as f:
        json.dump(job, f)
    os.chmod(job_file, 0o600)
    with open(id_file, "rb") as f:
        up = requests.put(job["upload_url"], data=f, headers={"Content-Type": "text/plain", **auth_for(job["upload_url"])}, timeout=300)
    print(f"uploaded {len(ids)} IDs: HTTP {up.status_code}")
    if up.status_code >= 300:
        sys.exit(f"upload failed: {up.text[:300]}")

for i in range(480):
    time.sleep(30)
    g = get(f"{API}/{job['id']}", headers=H)
    st = g.json()["data"]["status"] if g.status_code == 200 else f"HTTP {g.status_code}"
    print(f"poll {i}: {st}")
    if st == "complete":
        break
    if st in ("failed", "expired"):
        sys.exit(f"job {st}")
else:
    sys.exit("timed out; rerun with --resume")

d = get(job["download_url"], headers=auth_for(job["download_url"]))
if d.status_code != 200:
    sys.exit(f"download failed HTTP {d.status_code}")
with open(f"{OUT}/compliance_results.jsonl", "w") as f:
    f.write(d.text)
ev = pd.DataFrame([json.loads(line) for line in d.text.splitlines() if line.strip()])
# reason "deleted" (action delete) means the post is gone; "tweet_edited" (action rehydrate) means a newer version exists.
print("events by reason:", ev["reason"].value_counts().to_dict() if len(ev) else {})
