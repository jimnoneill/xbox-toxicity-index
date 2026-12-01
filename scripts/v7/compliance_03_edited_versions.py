"""Compare X compliance events with the oEmbed check and test whether edited posts are duplicated in the archive."""
import difflib

import pandas as pd

D = "/home/joneill/x_box/pipeline/data"
R = f"{D}/rehydration_20261130"

ev = pd.read_json(f"{R}/compliance_results.jsonl", lines=True, dtype={"id": str})
ev["id"] = ev["id"].astype(str)
print("event fields:", ev.columns.tolist())
keep = [c for c in ("id", "action", "reason", "created_at", "redacted_at") if c in ev.columns]
print("example events:", ev.groupby("reason").head(1)[keep].to_dict(orient="records"))

b = pd.read_parquet(f"{D}/BasedMikeLee_archive_v2.parquet")
b["account"] = "BasedMikeLee"
s = pd.read_parquet(f"{D}/SenMikeLee_2022_2026.parquet")
s["account"] = "SenMikeLee"
cols = ["id", "created_at", "text", "account"]
a = pd.concat([b[cols], s[cols]], ignore_index=True)
a["id"] = a["id"].astype(str)
a["t"] = pd.to_datetime(a["created_at"], utc=True)
a["month"] = a["created_at"].astype(str).str[:7]

edited = set(ev.loc[ev["reason"] == "tweet_edited", "id"])
deleted = set(ev.loc[ev["reason"] == "deleted", "id"])
gone = set(pd.read_csv(f"{R}/oembed_gone_ids.csv", dtype={"id": str})["id"])
print(f"compliance deleted {len(deleted)}, oEmbed gone {len(gone)}, overlap {len(deleted & gone)}, union {len(deleted | gone)}")
print(f"deleted that oEmbed still loads: {len(deleted - gone)} | edited that oEmbed calls gone: {len(edited & gone)}")
print("edited by account:", a[a["id"].isin(edited)]["account"].value_counts().to_dict())

a = a.sort_values(["account", "t"]).reset_index(drop=True)
newer_of = {}
for acct, grp in a.groupby("account"):
    times = grp["t"].tolist()
    ids = grp["id"].tolist()
    texts = grp["text"].fillna("").astype(str).tolist()
    for i, pid in enumerate(ids):
        if pid not in edited:
            continue
        best = None
        j = i + 1
        while j < len(ids) and (times[j] - times[i]).total_seconds() <= 3900:
            r = difflib.SequenceMatcher(None, texts[i], texts[j]).ratio()
            if r >= 0.6 and (best is None or r > best[1]):
                best = (ids[j], r)
            j += 1
        if best:
            newer_of[pid] = best
print(f"edited old versions: {len(edited)}; with a newer version also in our archive: {len(newer_of)}")
a["dup_old_version"] = a["id"].isin(set(newer_of))
for m in ["2024-11", "2025-03"]:
    x = a[(a["account"] == "BasedMikeLee") & (a["month"] == m)]
    print(m, "archive", len(x), "| old versions with newer copy", int(x["dup_old_version"].sum()),
          "| edited flagged", int(x["id"].isin(edited).sum()), "| deleted", int(x["id"].isin(deleted).sum()),
          "| oEmbed gone", int(x["id"].isin(gone).sum()))

counts = pd.read_csv(f"{D}/lee_merged_vs_counts_20261008.csv").rename(columns={"m": "month"})
mm = a[a["account"] == "BasedMikeLee"].groupby("month").agg(n=("id", "size"), dup=("dup_old_version", "sum")).reset_index()
mm = mm.merge(counts[["month", "api"]], on="month", how="inner")
mm["gap_before"] = mm["n"] - mm["api"]
mm["gap_after"] = mm["n"] - mm["dup"] - mm["api"]
print(mm[["month", "n", "api", "gap_before", "dup", "gap_after"]].to_string(index=False))
print("months off by more than 1 percent, before:", int((mm["gap_before"].abs() > 0.01 * mm["api"]).sum()),
      "after removing duplicate old versions:", int((mm["gap_after"].abs() > 0.01 * mm["api"]).sum()))
pd.DataFrame([(k, v[0], round(v[1], 3)) for k, v in newer_of.items()], columns=["old_id", "newer_id", "similarity"]).to_csv(
    f"{R}/edited_old_to_newer.csv", index=False)
