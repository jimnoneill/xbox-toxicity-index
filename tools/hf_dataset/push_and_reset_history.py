#!/usr/bin/env python
"""Upload the text-free label files and card, reset the dataset history, delete superseded stored files, and verify. Needs huggingface_hub>=0.30."""
import os

import pandas as pd
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

REPO = "jimnoneill/xbox-political-compulsion-dataset"
STAGE = os.path.expanduser("~/x_box/release_stage/hf_dataset_stripped_20261201")
CARD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "DATASET_CARD.md")
FILES = ["labels_mikelee_2k.parquet", "labels_diverse_v2.parquet", "labels_advocacy_anger_1k.parquet"]


def clean(path):
    cols = list(pd.read_parquet(path).columns)
    return not [c for c in cols if "text" in c.lower() or c == "engagement"]


api = HfApi()
assert api.dataset_info(REPO).private, "the dataset must stay private"
old_sha = api.dataset_info(REPO).sha
assert all(clean(f"{STAGE}/{f}") for f in FILES)

ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=f"{STAGE}/{f}") for f in FILES]
ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=CARD))
api.create_commit(REPO, ops, repo_type="dataset", commit_message="Remove post text; keep labels with post IDs")
api.super_squash_history(REPO, repo_type="dataset", commit_message="Training labels with post IDs; no post text")

# Squashing leaves superseded files retrievable by commit hash until their stored objects are deleted.
info = api.dataset_info(REPO, files_metadata=True)
current = {s.lfs.sha256 for s in info.siblings if getattr(s, "lfs", None)}
old = [f for f in api.list_lfs_files(REPO, repo_type="dataset") if f.file_oid not in current]
if old:
    api.permanently_delete_lfs_files(REPO, old, rewrite_history=True, repo_type="dataset")

print("commits:", len(api.list_repo_commits(REPO, repo_type="dataset")), "| deleted stored objects:", len(old))
for f in FILES:
    assert clean(hf_hub_download(REPO, f, repo_type="dataset", force_download=True))
try:
    hf_hub_download(REPO, FILES[0], repo_type="dataset", revision=old_sha, force_download=True)
    print("WARNING: the previous revision is still downloadable")
except Exception:
    print("previous revision no longer downloadable")
