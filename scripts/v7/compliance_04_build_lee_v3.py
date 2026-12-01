"""Build compliance-cleaned Lee archives (v3): drop posts no longer available on X and older versions of edited posts."""
import json

import pandas as pd

D = "/home/joneill/x_box/pipeline/data"
R = f"{D}/rehydration_20261130"

ev = pd.read_json(f"{R}/compliance_results.jsonl", lines=True, dtype={"id": str})
ev["id"] = ev["id"].astype(str)
gone = pd.read_csv(f"{R}/oembed_gone_ids.csv", dtype={"id": str})

reasons = {}
for pid, code in zip(gone["id"], gone["code"]):
    reasons[pid] = f"not_available_http_{code}"
for pid in ev.loc[ev["reason"] == "deleted", "id"]:
    reasons[pid] = "deleted"
for pid in ev.loc[ev["reason"] == "tweet_edited", "id"]:
    reasons.setdefault(pid, "older_version_of_edited_post")

summary = {"check_date": "2026-11-30", "rule": "drop every post that no longer loads on X (oEmbed 403/404, includes all X compliance deletions) and every post X compliance flags as an older version of an edited post"}
rows = []
for src, dst, acct in [("BasedMikeLee_archive_v2.parquet", "BasedMikeLee_archive_v3.parquet", "BasedMikeLee"),
                       ("SenMikeLee_2022_2026.parquet", "SenMikeLee_2022_2026_v3.parquet", "SenMikeLee")]:
    df = pd.read_parquet(f"{D}/{src}")
    ids = df["id"].astype(str)
    dropped = ids.isin(reasons)
    df[~dropped].to_parquet(f"{D}/{dst}", index=False)
    for pid in ids[dropped]:
        rows.append((pid, acct, reasons[pid]))
    kept = df[~dropped]["created_at"].astype(str)
    by_reason = pd.Series([reasons[p] for p in ids[dropped]]).value_counts().to_dict()
    summary[acct] = {"source": src, "output": dst, "before": int(len(df)), "dropped": int(dropped.sum()),
                     "after": int((~dropped).sum()), "dropped_by_reason": by_reason,
                     "first_post": kept.min()[:10], "last_post": kept.max()[:10]}
    print(acct, summary[acct])

pd.DataFrame(rows, columns=["id", "account", "reason"]).to_csv(f"{R}/lee_drop_list.csv", index=False)
missing = set(reasons) - {r[0] for r in rows}
summary["flagged_ids_not_found_in_archives"] = len(missing)
with open(f"{R}/lee_v3_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print("flagged IDs not found in either archive:", len(missing))
