"""Remove training-post text from the eight SetFit head cards (widget examples, label examples, inference example)."""
import os
import re
import sys

HEADS = ["agency_language", "engagement_bait", "epistemic_manipulation", "genuine_anger", "performative_outrage",
         "political_advocacy", "ragebait", "tribal_signal"]
NOTE = "Not shown. The training posts are not redistributed; see the main model card for their sources."


def strip(t):
    t2, n1 = re.subn(r"\nwidget:\n(?:- text:.*\n(?:    .*\n)*)+", "\n", t)
    t2, n2 = re.subn(r"(### Model Labels\n)\| Label \| Examples[^\n]*\n\|:-+\|:-+\|\n(?:\| \S+ +\| [^\n]*\n)+",
                     lambda m: m.group(1) + "| Label | Examples |\n|:------|:---------|\n" + "".join(
                         f"| {lab} | {NOTE} |\n" for lab in re.findall(r"\n\| (\S+) +\| <ul>", m.group(0))), t2)
    t2, n3 = re.subn(r'preds = model\("(?:[^"\\]|\\.)*"\)', 'preds = model("Example post text")', t2)
    assert (n1, n2, n3) == (1, 1, 1), (n1, n2, n3)
    assert "<li>" not in t2 and "widget:" not in t2
    return t2


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "local":
        root = os.path.expanduser("~/x_box/pipeline/models_v2")
        for h in HEADS:
            p = f"{root}/setfit_{h}/README.md"
            if os.path.exists(p):
                t = open(p, encoding="utf8").read()
                if "<li>" in t or "widget:" in t:
                    open(p, "w", encoding="utf8").write(strip(t))
                    print("stripped", p)
    else:
        from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
        api = HfApi()
        repo = "jimnoneill/xbox-compulsion-classifier"
        ops = []
        for h in HEADS:
            t = open(hf_hub_download(repo, f"setfit_{h}/README.md", force_download=True), encoding="utf8").read()
            ops.append(CommitOperationAdd(path_in_repo=f"setfit_{h}/README.md", path_or_fileobj=strip(t).encode("utf8")))
        api.create_commit(repo, ops, commit_message="Remove training-post text from the classifier cards")
        info = api.model_info(repo)
        for h in HEADS:
            t = open(hf_hub_download(repo, f"setfit_{h}/README.md", force_download=True), encoding="utf8").read()
            assert "<li>" not in t and "widget:" not in t, h
        print("model revision", info.sha, "| private:", info.private, "| eight cards verified")
