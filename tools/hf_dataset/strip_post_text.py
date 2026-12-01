#!/usr/bin/env python
"""Make text-free copies of the Hugging Face label files: post IDs replace text, recovered by exact text match to the public sources."""
import html
import json
import os
import re

import pandas as pd

HOME = os.path.expanduser("~")
BACKUP = f"{HOME}/x_box/private_backups/hf_dataset_pre_strip_20261201"  # snapshot of the dataset before the change
STAGE = f"{HOME}/x_box/release_stage/hf_dataset_stripped_20261201"
DATA = f"{HOME}/x_box/pipeline/data"
SRC = f"{HOME}/x_box/pipeline/jose_tz_package"
os.makedirs(STAGE, exist_ok=True)


def norm(s):
    return re.sub(r"\s+", " ", html.unescape(str(s))).strip()


def unique_ids(keys, ids):
    table = pd.DataFrame({"k": keys.values, "id": ids.astype(str).values}).groupby("k")["id"].agg(set)
    return {k: next(iter(v)) for k, v in table.items() if len(v) == 1}


report = {}
drop = pd.read_csv(f"{DATA}/rehydration_20261130/lee_drop_list.csv", dtype={"id": str})
not_on_x = set(drop.loc[drop["reason"] != "older_version_of_edited_post", "id"])

# Personal-account labels: keep post IDs and labels; drop text, raw engagement counts, and posts no longer on X.
m = pd.read_parquet(f"{BACKUP}/labels_mikelee_2k.parquet")
m["tweet_id"] = m["tweet_id"].astype(str)
report["labels_mikelee_2k"] = {"rows_before": len(m), "removed_not_on_x": int(m["tweet_id"].isin(not_on_x).sum())}
m = m[~m["tweet_id"].isin(not_on_x)].drop(columns=["text", "engagement"])
m.to_parquet(f"{STAGE}/labels_mikelee_2k.parquet", index=False)
report["labels_mikelee_2k"]["rows_after"] = len(m)

# Senators (2021) and Trump posts: recover IDs from the two public collections.
sen = pd.read_parquet(f"{SRC}/senator_tweets_hf.parquet", columns=["id", "text"])
tr = pd.read_parquet(f"{SRC}/trump_tweets.parquet", columns=["id_str", "text"])
sen_ids = unique_ids(sen["text"].map(norm), sen["id"])
tr_ids = unique_ids(tr["text"].map(norm), tr["id_str"])
d = pd.read_parquet(f"{BACKUP}/labels_diverse_v2.parquet")
k = d["text"].map(norm)
hit_s, hit_t = k.map(sen_ids), k.map(tr_ids)
d["tweet_id"] = hit_s.where(hit_s.notna(), hit_t)
d["source_collection"] = None
d.loc[hit_s.notna(), "source_collection"] = "m-newhauser/senator-tweets"
d.loc[hit_s.isna() & hit_t.notna(), "source_collection"] = "Trump Twitter Archive"
d = d.drop(columns=["text"])
d = d[["tweet_id", "source_collection"] + [c for c in d.columns if c not in ("tweet_id", "source_collection")]]
d.to_parquet(f"{STAGE}/labels_diverse_v2.parquet", index=False)
report["labels_diverse_v2"] = {"rows": len(d), "ids_recovered": int(d["tweet_id"].notna().sum())}

# Advocacy and anger labels: account plus exact text against the congresstweets 2017-2023 file, then exact text if unique.
a = pd.read_parquet(f"{BACKUP}/labels_advocacy_anger_1k.parquet")
a["k"] = a["text"].map(norm)
a["kk"] = a["screen_name"].str.lower() + "|" + a["k"]
ct = pd.read_parquet(f"{DATA}/congresstweets_2017_2023.parquet", columns=["id", "screen_name", "text"])
ct["k"] = ct["text"].map(norm)
ct = ct[ct["k"].isin(set(a["k"]))]
by_kk = unique_ids(ct["screen_name"].str.lower() + "|" + ct["k"], ct["id"])
by_k = unique_ids(ct["k"], ct["id"])
a["tweet_id"] = a["kk"].map(by_kk).where(a["kk"].map(by_kk).notna(), a["k"].map(by_k))
a = a.drop(columns=["text", "k", "kk"])
a = a[["tweet_id"] + [c for c in a.columns if c != "tweet_id"]]
a.to_parquet(f"{STAGE}/labels_advocacy_anger_1k.parquet", index=False)
report["labels_advocacy_anger_1k"] = {"rows": len(a), "ids_recovered": int(a["tweet_id"].notna().sum())}

for f in ("labels_mikelee_2k.parquet", "labels_diverse_v2.parquet", "labels_advocacy_anger_1k.parquet"):
    cols = list(pd.read_parquet(f"{STAGE}/{f}").columns)
    assert not [c for c in cols if "text" in c.lower() or c == "engagement"], (f, cols)
with open(f"{STAGE}/strip_report.json", "w") as fh:
    json.dump(report, fh, indent=2)
print(json.dumps(report, indent=2))
