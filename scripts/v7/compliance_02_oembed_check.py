"""Free fallback: check each Lee post ID with X's public oEmbed endpoint (200 live, 403/404 gone); resumes from its CSV."""
import csv
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

sys.stdout.reconfigure(line_buffering=True)

OUT = "/home/joneill/x_box/pipeline/data/rehydration_20261130"
DATA = "/home/joneill/x_box/pipeline/data"
RESULTS = f"{OUT}/oembed_results.csv"
FINAL = {200, 403, 404}
WORKERS = 4

based = pd.read_parquet(f"{DATA}/BasedMikeLee_archive_v2.parquet", columns=["id", "created_at"])
sen = pd.read_parquet(f"{DATA}/SenMikeLee_2022_2026.parquet", columns=["id", "created_at"])
based["account"] = "BasedMikeLee"
sen["account"] = "SenMikeLee"
posts = pd.concat([based, sen], ignore_index=True)
posts["id"] = posts["id"].astype(str)
posts["month"] = posts["created_at"].astype(str).str[:7]
account_of = dict(zip(posts["id"], posts["account"]))

done = {}
if os.path.exists(RESULTS):
    prev = pd.read_csv(RESULTS, dtype={"id": str})
    prev = prev[prev["code"].isin(FINAL)]
    done = dict(zip(prev["id"], prev["code"]))
todo = [i for i in sorted(account_of) if i not in done]
print(f"IDs: {len(account_of)}, already checked: {len(done)}, to check: {len(todo)}")

lock = threading.Lock()
pace = {"interval": 0.12, "next": 0.0, "pause_until": 0.0}
counts = {}
start = time.time()
n_done = 0
local = threading.local()


def session():
    if not hasattr(local, "s"):
        local.s = requests.Session()
    return local.s


def wait_turn():
    while True:
        with lock:
            now = time.time()
            t = max(pace["next"], pace["pause_until"])
            if now >= t:
                pace["next"] = now + pace["interval"]
                return
        time.sleep(min(t - now, 5))


def check(tid):
    url = f"https://twitter.com/{account_of[tid]}/status/{tid}"
    code = -1
    for attempt in range(6):
        wait_turn()
        try:
            code = session().get("https://publish.twitter.com/oembed", params={"url": url, "omit_script": "true"}, timeout=20).status_code
        except requests.RequestException:
            code = -1
        if code in FINAL:
            return code
        if code == 429:
            with lock:
                pace["interval"] = min(pace["interval"] * 2, 5.0)
                pace["pause_until"] = time.time() + 60
                print(f"429 rate limited, pausing 60s, interval now {pace['interval']:.2f}s")
        time.sleep(5 * (attempt + 1))
    return code


out_f = open(RESULTS, "a", newline="")
writer = csv.writer(out_f)
if out_f.tell() == 0:
    writer.writerow(["id", "account", "code", "checked_utc"])


def run(tid):
    global n_done
    code = check(tid)
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with lock:
        writer.writerow([tid, account_of[tid], code, stamp])
        counts[code] = counts.get(code, 0) + 1
        n_done += 1
        if n_done == 100 or n_done % 1000 == 0:
            out_f.flush()
            rate = n_done / (time.time() - start)
            left_min = (len(todo) - n_done) / rate / 60
            print(f"{n_done}/{len(todo)} checked, {rate:.1f}/s, about {left_min:.0f} min left, codes {counts}")


with ThreadPoolExecutor(WORKERS) as pool:
    list(pool.map(run, todo))
out_f.close()

res = pd.read_csv(RESULTS, dtype={"id": str}).drop_duplicates("id", keep="last")
posts = posts.merge(res[["id", "code"]], on="id", how="left")
posts["code"] = posts["code"].fillna(-2).astype(int)
posts["gone"] = posts["code"].isin([403, 404])
posts["checked"] = posts["code"].isin(list(FINAL))
print("codes:", posts["code"].value_counts().to_dict())
summary = posts.groupby("account").agg(n=("id", "size"), checked=("checked", "sum"), gone=("gone", "sum"))
summary["pct_gone"] = (100 * summary["gone"] / summary["n"]).round(2)
print(summary.to_string())
by_month = posts.groupby(["account", "month"]).agg(n=("id", "size"), gone=("gone", "sum")).reset_index()
by_month["pct_gone"] = (100 * by_month["gone"] / by_month["n"]).round(2)
by_month.to_csv(f"{OUT}/oembed_gone_by_month.csv", index=False)
print(by_month[by_month["month"].isin(["2024-11", "2025-03"])].to_string(index=False))
posts.loc[posts["gone"], ["id", "account", "created_at", "code"]].to_csv(f"{OUT}/oembed_gone_ids.csv", index=False)
with open(f"{OUT}/oembed_summary.json", "w") as f:
    json.dump({
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_ids": len(account_of),
        "codes": posts["code"].value_counts().to_dict(),
        "by_account": summary.reset_index().to_dict(orient="records"),
    }, f, indent=2, default=str)
print("done")
