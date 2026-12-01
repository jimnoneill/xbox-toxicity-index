"""Remove the posts dropped by the check against X from every stored copy on the analysis server. Dry run by default; --apply writes."""
import glob
import hashlib
import html
import io
import json
import os
import re
import sys
import zipfile

import numpy as np
import pandas as pd

APPLY = "--apply" in sys.argv
H = os.path.expanduser("~")
X = f"{H}/x_box"
D = f"{X}/pipeline/data"
O = f"{X}/pipeline/output"
REC = f"{D}/rehydration_20261130"
drop = pd.read_csv(f"{REC}/lee_drop_list.csv", dtype={"id": str})
IDS = set(drop["id"])
GONE = set(drop.loc[drop["reason"] != "older_version_of_edited_post", "id"])
log = []
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
norm = lambda s: re.sub(r"\s+", " ", html.unescape(str(s))).strip()

# texts of the removed posts, read before any archive is purged
_t = pd.concat([pd.read_parquet(f"{D}/BasedMikeLee_archive_v2.parquet", columns=["id", "created_at", "text"]),
                pd.read_parquet(f"{D}/SenMikeLee_2022_2026.parquet", columns=["id", "created_at", "text"])])
_t["id"] = _t["id"].astype(str)
_t = _t[_t["id"].isin(IDS)]
DROP_KEYS = set(zip(_t["created_at"].astype(str), _t["text"].map(norm)))
FULL_TEXT = dict(zip(_t["id"], _t["text"].astype(str)))
SNIPS = {pid: norm(t)[:45] for pid, t in FULL_TEXT.items() if len(norm(t)) >= 45}
SNIP_REASON = dict(zip(drop["id"], drop["reason"]))


def record(path, before, after, note=""):
    log.append({"path": path.replace(H + "/", ""), "rows_before": before, "rows_after": after, "note": note})
    print(f"{'WRITE' if APPLY else 'plan '} {path.replace(H + '/', '')}: {before} -> {after} {note}")


def parquet(path, col):
    df = pd.read_parquet(path)
    keep = ~df[col].astype(str).isin(IDS)
    record(path, len(df), int(keep.sum()))
    if APPLY and (~keep).any():
        df[keep].to_parquet(path, index=False)
    return keep


def aligned_npy(pattern, keep, note):
    for p in sorted(glob.glob(pattern)):
        a = np.load(p)
        assert len(a) == len(keep), (p, len(a), len(keep))
        record(p, len(a), int(keep.sum()), note)
        if APPLY:
            np.save(p, a[keep.values])


def xlsx_bytes(path):
    import openpyxl
    src = openpyxl.load_workbook(path, read_only=True)
    ws = src.worksheets[0]
    out = openpyxl.Workbook(write_only=True)
    wo = out.create_sheet(ws.title)
    rows = ws.iter_rows(values_only=True)
    header = next(rows)
    k, c, t = (list(header).index(x) for x in ("id", "created_at", "text"))
    wo.append(header)
    n = kept = 0
    for r in rows:
        n += 1
        # a few ids were stored as rounded numbers when the spreadsheet was made; match those rows by time and text
        removed = r[k] in IDS if isinstance(r[k], str) else (str(r[c]), norm(r[t])) in DROP_KEYS
        if not removed:
            wo.append(r)
            kept += 1
    buf = io.BytesIO()
    out.save(buf)
    return n, kept, buf.getvalue()


def raw_pages(pattern):
    for p in sorted(glob.glob(pattern)):
        d = json.load(open(p))
        before = len(d.get("data", []))
        d["data"] = [t for t in d.get("data", []) if str(t.get("id")) not in IDS]
        inc = d.get("includes", {}).get("tweets")
        if inc is not None:
            d["includes"]["tweets"] = [t for t in inc if str(t.get("id")) not in IDS]
        if before != len(d["data"]):
            record(p, before, len(d["data"]), "raw API page")
            if APPLY:
                json.dump(d, open(p, "w"))


# ---- row-aligned arrays first, while the companion files still hold the pre-purge row order ----
v2 = pd.read_parquet(f"{D}/BasedMikeLee_archive_v2.parquet", columns=["id"])["id"].astype(str)
off = pd.read_parquet(f"{D}/SenMikeLee_2022_2026.parquet", columns=["id"])["id"].astype(str)
ppl = pd.read_parquet(f"{O}/v7/ti/post_probs_lee.parquet", columns=["id"])["id"].astype(str)
assert (ppl.values == v2.values).all(), "ti/_probs_lee arrays are not in the archive order"
aligned_npy(f"{O}/v7/ti/_probs_lee/*.npy", ~v2.isin(IDS), "aligned to the personal archive order")
aligned_npy(f"{O}/v7/t6/_probs_official/*.npy", ~off.isin(IDS), "aligned to the official archive order")
e_lee = pd.read_parquet(f"{O}/v7/emotion4/lee.parquet", columns=["id"])["id"].astype(str)
e_off = pd.read_parquet(f"{O}/v7/emotion4/lee_official.parquet", columns=["id"])["id"].astype(str)
aligned_npy(f"{O}/v7/emotion4/lee_probs.npy", ~e_lee.isin(IDS), "aligned to emotion4/lee.parquet")
aligned_npy(f"{O}/v7/emotion4/lee_official_probs.npy", ~e_off.isin(IDS), "aligned to emotion4/lee_official.parquet")

# ---- tables keyed by post ID ----
for p, col in [(f"{D}/BasedMikeLee_archive_v2.parquet", "id"), (f"{D}/BasedMikeLee_repull_20261008.parquet", "id"),
               (f"{D}/SenMikeLee_2022_2026.parquet", "id"), (glob.glob(f"{D}/*labels_mikelee_2k.parquet")[0], "tweet_id"),
               (f"{O}/BasedMikeLee_classified_tweets.parquet", "tweet_id"), (f"{O}/BasedMikeLee_full_12head.parquet", "tweet_id"),
               (f"{O}/v7/emotion4/lee.parquet", "id"), (f"{O}/v7/emotion4/lee_official.parquet", "id"),
               (f"{O}/v7/ti/post_probs_lee.parquet", "id"), (f"{O}/v7/ti/post_probs_lee.before_emotion_order_fix.parquet", "id"),
               (f"{O}/v7/temporal/lee_location_ref/lee_tweet_location.parquet", "id"),
               (f"{X}/private_backups/hf_dataset_pre_strip_20261201/labels_mikelee_2k.parquet", "tweet_id")]:
    parquet(p, col)

# ---- shadow root of the rerun: real (non-link) post-level copies ----
SHADOW = os.path.realpath(f"{O}/v7/lee_v3_20261130")
for p in glob.glob(f"{O}/v7/lee_v3_20261130/**/*.parquet", recursive=True):
    if os.path.islink(p) or not os.path.realpath(p).startswith(SHADOW + "/"):
        continue
    cols = [c for c in pd.read_parquet(p, columns=None).columns if c in ("id", "tweet_id")] if os.path.getsize(p) < 300 * 1024 ** 2 else []
    if cols and pd.read_parquet(p, columns=cols)[cols[0]].astype(str).isin(IDS).any():
        parquet(p, cols[0])

# ---- raw API pages ----
raw_pages(f"{D}/lee_repull_raw_20261008/*.json")
raw_pages(f"{D}/senmikelee_raw_20261009/*.json")

# ---- the February spreadsheet, its two copies and the zip of Jose's package ----
xl = [f"{X}/BasedMikeLee_full_archive.xlsx", f"{X}/pipeline/jose_tz_package/BasedMikeLee_full_archive.xlsx"]
assert sha(xl[0]) == sha(xl[1]), "the two spreadsheet copies differ"
before, after, purged = xlsx_bytes(xl[0])
for p in xl:
    record(p, before, after, "spreadsheet")
    if APPLY:
        open(p, "wb").write(purged)
zp = f"{X}/pipeline/jose_tz_package.zip"
zin = zipfile.ZipFile(zp)
names = zin.namelist()
target = [n for n in names if n.endswith("BasedMikeLee_full_archive.xlsx")]
assert len(target) == 1
record(zp, before, after, "zip entry " + target[0])
if APPLY:
    tmp = zp + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            zout.writestr(info, purged if info.filename == target[0] else zin.read(info.filename))
    zin.close()
    os.replace(tmp, zp)

# ---- annotation records: keep rows and labels; blank the text of posts no longer on X ----
for p in [f"{X}/pipeline/annotation/sets/main_v1.json", f"{X}/pipeline/annotation/sets/overlap_v1.json",
          f"{O}/annotation/batch_1_100tweets.csv", f"{O}/annotation/batch_1_annotated.csv"]:
    raw = open(p, encoding="utf8").read()
    flat = norm(raw)
    quoted = {pid: SNIP_REASON[pid] for pid, sn in SNIPS.items() if sn in flat}
    gone_here = [pid for pid, r in quoted.items() if r != "older_version_of_edited_post"]
    record(p, len(quoted), len(quoted), f"annotation record; quoted removed posts by reason {pd.Series(quoted).value_counts().to_dict()}; text blanked for {len(gone_here)}")
    if APPLY and gone_here:
        for pid in gone_here:
            raw = raw.replace(FULL_TEXT[pid], "[post no longer available on X]")
        left = [pid for pid in gone_here if SNIPS[pid] in norm(raw)]
        assert not left, (p, "text not found verbatim; review by hand", left)
        open(p, "w", encoding="utf8").write(raw)

# ---- older local copies of the classifier cards ----
sys.path.insert(0, REC)
from strip_head_cards import strip  # noqa: E402
for p in glob.glob(f"{X}/pipeline/models/setfit_*/README.md"):
    t = open(p, encoding="utf8").read()
    if "<li>" in t or "widget:" in t:
        record(p, "examples", "removed", "classifier card")
        if APPLY:
            open(p, "w", encoding="utf8").write(strip(t))

json.dump(log, open(f"{REC}/purge_log_{'applied' if APPLY else 'dryrun'}.json", "w"), indent=1)
print("entries:", len(log))
