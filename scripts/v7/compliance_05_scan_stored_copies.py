"""Find every stored file under ~/x_box that holds one of the removed case-study posts (by ID or quoted text); writes an inventory."""
import html
import json
import os
import re
import sys
import zipfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.stdout.reconfigure(line_buffering=True)
HOME = os.path.expanduser("~")
ROOT = f"{HOME}/x_box"
D = f"{ROOT}/pipeline/data"
PRUNE = {"venv", "pyextra", "pylib_v7", "checkpoints", ".git", "pyhf_new", "node_modules", "__pycache__", "lee_v3_20261130"}
RECORDS = f"{D}/rehydration_20261130"
IDCOLS = ("id", "tweet_id", "post_id", "id_str", "status_id")
BIG = 1500 * 1024 ** 2

drop = pd.read_csv(f"{RECORDS}/lee_drop_list.csv", dtype={"id": str})
ids = set(drop["id"])
b = pd.read_parquet(f"{D}/BasedMikeLee_archive_v2.parquet", columns=["id", "text"])
s = pd.read_parquet(f"{D}/SenMikeLee_2022_2026.parquet", columns=["id", "text"])
both = pd.concat([b, s])
both["id"] = both["id"].astype(str)
norm = lambda x: re.sub(r"\s+", " ", html.unescape(str(x))).strip()
snips = {norm(t)[:45] for t in both.loc[both["id"].isin(ids), "text"] if len(norm(t)) >= 45}
num_re = re.compile(r"\b\d{15,20}\b")
lens = {len(b): "BasedMikeLee v2 order", len(s): "SenMikeLee v2 order", 49415: "February archive order"}

found = []
SNIP_MAX = 5 * 1024 ** 2
snip_re = re.compile("|".join(re.escape(x) for x in sorted(snips))) if snips else None  # empty once the archives are purged


def quoted(txt):
    return len(set(snip_re.findall(txt))) if snip_re else 0


def note(path, kind, n, detail=""):
    found.append({"path": path.replace(HOME + "/", ""), "kind": kind, "matches": int(n), "detail": detail})
    print(found[-1], flush=True)


for dirpath, dirnames, filenames in os.walk(ROOT):
    dirnames[:] = [d for d in dirnames if d not in PRUNE]
    for fn in filenames:
        p = os.path.join(dirpath, fn)
        if os.path.islink(p) or p.startswith(RECORDS):
            continue
        try:
            size = os.path.getsize(p)
            ext = fn.rsplit(".", 1)[-1].lower() if "." in fn else ""
            if size > BIG:
                continue
            if ext == "parquet":
                names = pq.ParquetFile(p).schema_arrow.names
                cols = [c for c in names if c in IDCOLS]
                if cols:
                    t = pq.read_table(p, columns=cols).to_pandas()
                    n = sum(int(t[c].astype(str).isin(ids).sum()) for c in cols)
                    if n:
                        note(p, "parquet rows", n, f"cols={cols} rows={len(t)} text={'text' in names}")
            elif ext == "csv":
                head = open(p, encoding="utf8", errors="replace").readline().strip().split(",")
                cols = [c.strip('"') for c in head if c.strip('"') in IDCOLS]
                if cols:
                    t = pd.read_csv(p, usecols=cols, dtype=str)
                    n = sum(int(t[c].isin(ids).sum()) for c in cols)
                    if n:
                        note(p, "csv rows", n, f"cols={cols} rows={len(t)} text={'text' in head}")
                if size < SNIP_MAX:
                    txt = norm(open(p, encoding="utf8", errors="replace").read())
                    k = quoted(txt)
                    if k:
                        note(p, "quoted text", k)
            elif ext in ("json", "jsonl", "md", "txt", "log"):
                if size < 200 * 1024 ** 2:
                    txt = open(p, encoding="utf8", errors="replace").read()
                    n = len(set(num_re.findall(txt)) & ids)
                    if n:
                        note(p, "ids in text", n)
                    if size < SNIP_MAX:
                        k = quoted(norm(txt))
                        if k:
                            note(p, "quoted text", k)
            elif ext == "xlsx":
                df = pd.read_excel(p, dtype=str)
                cols = [c for c in df.columns if c in IDCOLS]
                n = sum(int(df[c].isin(ids).sum()) for c in cols)
                txt = norm(" ".join(df.astype(str).fillna("").values.ravel()))
                k = quoted(txt)
                if n or k:
                    note(p, "xlsx", n, f"rows={len(df)} quoted={k}")
            elif ext == "docx":
                x = zipfile.ZipFile(p).read("word/document.xml").decode("utf8", "replace")
                txt = norm(" ".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", x)))
                k = quoted(txt)
                n = len(set(num_re.findall(txt)) & ids)
                if n or k:
                    note(p, "docx", n, f"quoted={k}")
            elif ext == "zip":
                note(p, "zip (inspect)", 0, ",".join(zipfile.ZipFile(p).namelist()[:5]))
            elif ext == "npy":
                a = np.load(p, mmap_mode="r")
                if a.shape and a.shape[0] in lens:
                    note(p, "row-aligned array", a.shape[0], lens[a.shape[0]])
        except Exception as e:
            note(p, "ERROR", 0, f"{type(e).__name__}: {str(e)[:80]}")

out = pd.DataFrame(found).sort_values("path")
out.to_csv(f"{RECORDS}/purge_inventory_dryrun.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 110, "display.max_rows", 500)
print(out.to_string(index=False))
print("files:", len(out), "| snippets:", len(snips))
