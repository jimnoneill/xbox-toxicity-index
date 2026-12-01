"""Build an isolated shadow pipeline root whose Lee inputs are the v3 (compliance-cleaned) archives.

Real files are never written: every directory a Lee script writes into is a real directory in the shadow holding
copies; everything else is a read-only symlink. Run once; refuses to run if the shadow already exists.
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path.home() / "x_box/pipeline"
BASE = R / "output/v7/lee_v3_20261130"
SH = BASE / "pipeline"
if SH.exists():
    sys.exit(f"{SH} exists; remove it first")
SH.mkdir(parents=True)
log = {}

# scripts are copied so Path(__file__).resolve() points at the shadow root
shutil.copytree(R / "scripts/v7", SH / "scripts/v7", ignore=shutil.ignore_patterns("__pycache__"))
os.symlink(R / "xbox", SH / "xbox")

# data: symlinks, except the two archives (v3 copies under the v2 names) and the filtered official raw pages
drop = pd.read_csv(R / "data/rehydration_20261130/lee_drop_list.csv", dtype={"id": str})
drop_ids = set(drop["id"])
(SH / "data").mkdir()
REPLACED = {"BasedMikeLee_archive_v2.parquet", "SenMikeLee_2022_2026.parquet", "senmikelee_raw_20261009"}
for p in (R / "data").iterdir():
    if p.name not in REPLACED:
        os.symlink(p, SH / "data" / p.name)
shutil.copy2(R / "data/BasedMikeLee_archive_v3.parquet", SH / "data/BasedMikeLee_archive_v2.parquet")
shutil.copy2(R / "data/SenMikeLee_2022_2026_v3.parquet", SH / "data/SenMikeLee_2022_2026.parquet")
raw_out = SH / "data/senmikelee_raw_20261009"
raw_out.mkdir()
kept = removed = 0
for p in sorted((R / "data/senmikelee_raw_20261009").glob("page_*.json")):
    d = json.load(open(p))
    if "data" in d:
        before = len(d["data"])
        d["data"] = [tw for tw in d["data"] if str(tw["id"]) not in drop_ids]
        kept += len(d["data"])
        removed += before - len(d["data"])
    (raw_out / p.name).write_text(json.dumps(d))
log["official_raw_pages"] = dict(kept=kept, removed=removed)

# output/v7: write dirs become real copies; everything else is symlinked
WRITE = {"t1", "t6", "t6b", "temporal", "ti", "p3"}
BIG = 100 * 1024 ** 2
(SH / "output/v7").mkdir(parents=True)
for p in (R / "output/v7").iterdir():
    if p.name == BASE.name:
        continue
    dst = SH / "output/v7" / p.name
    if p.name not in WRITE:
        os.symlink(p, dst)
        continue
    dst.mkdir()
    for q in p.iterdir():
        if q.is_dir():
            if p.name == "t6" and q.name == "_probs_official":
                continue
            if p.name == "p3":
                shutil.copytree(q, dst / q.name)
            else:
                os.symlink(q, dst / q.name)
        elif q.stat().st_size < BIG:
            shutil.copy2(q, dst / q.name)
        else:
            os.symlink(q, dst / q.name)

# official classifier probabilities: same row order as the parquet, filtered with the same mask
off2 = pd.read_parquet(R / "data/SenMikeLee_2022_2026.parquet", columns=["id"])
off3 = pd.read_parquet(SH / "data/SenMikeLee_2022_2026.parquet", columns=["id"])
keep = ~off2["id"].astype(str).isin(drop_ids)
assert (off2["id"].astype(str)[keep].values == off3["id"].astype(str).values).all()
po = SH / "output/v7/t6/_probs_official"
po.mkdir()
for f in (R / "output/v7/t6/_probs_official").iterdir():
    if f.suffix == ".npy":
        a = np.load(f)
        assert len(a) == len(off2), (f.name, len(a), len(off2))
        np.save(po / f.name, a[keep.values])
    else:
        shutil.copy2(f, po / f.name)
log["official_probs"] = dict(before=int(len(off2)), after=int(keep.sum()))

# personal post-level probabilities filtered to v3 ids
pp = pd.read_parquet(R / "output/v7/ti/post_probs_lee.parquet")
v3 = set(pd.read_parquet(SH / "data/BasedMikeLee_archive_v2.parquet", columns=["id"])["id"].astype(str))
m = pp["id"].astype(str).isin(v3)
(SH / "output/v7/ti/post_probs_lee.parquet").unlink()
pp[m].to_parquet(SH / "output/v7/ti/post_probs_lee.parquet", index=False)
log["post_probs_lee"] = dict(before=int(len(pp)), after=int(m.sum()), v3_ids=len(v3),
                             v3_ids_without_probs=len(v3 - set(pp["id"].astype(str))))

# RQ1 strict-v2 Lee transfer: copies of the two scripts that resolve paths from __file__, the rest symlinked
W = SH / "manuscript/epjds_submission_work"
W.mkdir(parents=True)
RW = R / "manuscript/epjds_submission_work"
for p in RW.iterdir():
    if p.name not in ("rq1_gbt_v2", "rq1_strict_v2_fig5"):
        os.symlink(p, W / p.name)
(W / "rq1_gbt_v2").mkdir()
for q in (RW / "rq1_gbt_v2").iterdir():
    if q.name == "run_gbt.py":
        shutil.copy2(q, W / "rq1_gbt_v2" / q.name)
    elif q.name != "__pycache__":
        os.symlink(q, W / "rq1_gbt_v2" / q.name)
(W / "rq1_strict_v2_fig5/fig8").mkdir(parents=True)
shutil.copy2(RW / "rq1_strict_v2_fig5/fig5_v2.py", W / "rq1_strict_v2_fig5/fig5_v2.py")
for q in (RW / "rq1_strict_v2_fig5/fig8").glob("*.py"):
    shutil.copy2(q, W / "rq1_strict_v2_fig5/fig8" / q.name)

(BASE / "setup_log.json").write_text(json.dumps(log, indent=2))
print(json.dumps(log, indent=2))
