"""Recreate the classifier repository on Hugging Face from a verified snapshot, so that no earlier revision remains.

Squashing the history of a Hugging Face repository leaves the old commits reachable by their hashes until the hub
removes unreferenced commits. Deleting and recreating the repository removes them at once.

    python recreate_repo.py stage SNAPSHOT_DIR STAGE_DIR MODEL_CARD.md TEXTS.parquet [...]
    python recreate_repo.py go STAGE_DIR RECEIPT.json OLD_REVISION [OLD_REVISION ...]

stage: links the classifier files of the snapshot into STAGE_DIR, writes the model card, rebuilds the eight head
cards (strip_head_cards.py) and checks them against the training posts. Files outside the eight classifier folders
are not staged. go: deletes the repository, creates it again under the same name, uploads STAGE_DIR, compares every
file with the staged copy, and checks that the old revisions no longer resolve.
"""
import hashlib
import json
import os
import shutil
import sys
import time

import requests

import strip_head_cards as S

REPO = "jimnoneill/xbox-compulsion-classifier"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def staged_files(stage):
    out = []
    for root, dirs, files in os.walk(stage):
        dirs[:] = [d for d in dirs if d != ".cache"]
        out += [os.path.relpath(os.path.join(root, f), stage).replace(os.sep, "/") for f in files]
    return sorted(out)


def stage(snap, dst, card, texts):
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    for h in S.HEADS:
        src = os.path.join(snap, f"setfit_{h}")
        for root, _, files in os.walk(src):
            for f in files:
                rel = os.path.relpath(os.path.join(root, f), snap)
                os.makedirs(os.path.dirname(os.path.join(dst, rel)), exist_ok=True)
                os.link(os.path.join(root, f), os.path.join(dst, rel))
    shutil.copyfile(os.path.join(snap, ".gitattributes"), os.path.join(dst, ".gitattributes"))
    shutil.copyfile(card, os.path.join(dst, "README.md"))
    for h in S.HEADS:
        p = os.path.join(dst, f"setfit_{h}", "README.md")
        os.remove(p)
        open(p, "w", encoding="utf8").write(S.clean(open(os.path.join(snap, f"setfit_{h}", "README.md"), encoding="utf8").read()))
    t = S.training_texts(texts)
    bad = {h: S.problems(open(os.path.join(dst, f"setfit_{h}", "README.md"), encoding="utf8").read(), t) for h in S.HEADS}
    bad["README.md"] = S.problems(open(os.path.join(dst, "README.md"), encoding="utf8").read(), t)
    bad = {k: v for k, v in bad.items() if v}
    assert not bad, bad
    print("staged", len(staged_files(dst)), "files; cards checked against", len(t), "training posts")


def go(dst, receipt, old):
    from huggingface_hub import HfApi
    api = HfApi()
    local = staged_files(dst)
    assert len(local) == 8 * 13 + 2, len(local)
    api.delete_repo(REPO, repo_type="model")
    for attempt in range(10):
        try:
            api.create_repo(REPO, repo_type="model", private=False)
            break
        except Exception as e:
            print("create retry", attempt, type(e).__name__)
            time.sleep(15)
    commit = api.upload_folder(repo_id=REPO, folder_path=dst, ignore_patterns=[".cache/*"],
                               commit_message="Political provocation classifiers for the Toxicity Index")
    info = api.model_info(REPO, files_metadata=True)
    remote = {s.rfilename: s for s in info.siblings}
    assert sorted(remote) == local, set(remote) ^ set(local)
    mismatch = []
    for name in local:
        p = os.path.join(dst, name)
        s = remote[name]
        if s.lfs is not None:
            if s.lfs.sha256 != sha256(p):
                mismatch.append(name)
        else:
            r = requests.get(f"https://huggingface.co/{REPO}/raw/{info.sha}/{name}", timeout=60)
            if r.content != open(p, "rb").read():
                mismatch.append(name)
    assert not mismatch, mismatch
    gone = {}
    for rev in old:
        r = requests.get(f"https://huggingface.co/{REPO}/raw/{rev}/setfit_ragebait/README.md", timeout=60)
        gone[rev] = r.status_code
    out = {"repo": REPO, "recreated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "revision": info.sha,
           "private": info.private, "files": len(local), "all_files_match_stage": True, "old_revisions_http": gone,
           "commit_url": getattr(commit, "commit_url", str(commit))}
    json.dump(out, open(receipt, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "stage":
        stage(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
    elif sys.argv[1] == "go":
        go(sys.argv[2], sys.argv[3], sys.argv[4:])
