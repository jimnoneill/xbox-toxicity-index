"""Rebuild the eight SetFit head cards without training-post text, and check every card against every training post.

SetFit writes training posts into a generated card in three places: widget examples in the YAML header, a label
table with examples, and the inference example. The header is rebuilt from a fixed template rather than edited,
because the widget examples are multi-line YAML strings that pattern edits can leave behind.

    python strip_head_cards.py clean SRC_DIR DST_DIR TEXTS.parquet [TEXTS.parquet ...]
    python strip_head_cards.py check DIR TEXTS.parquet [TEXTS.parquet ...]

TEXTS are private files that hold the training posts; they are used only to check that no card quotes a post.
"""
import os
import re
import sys

import pandas as pd

HEADS = ["agency_language", "engagement_bait", "epistemic_manipulation", "genuine_anger", "performative_outrage",
         "political_advocacy", "ragebait", "tribal_signal"]
NOTE = "Not shown. The training posts are not redistributed; see the main model card for their sources."
HEADER = """---
tags:
- setfit
- sentence-transformers
- text-classification
- generated_from_setfit_trainer
metrics:
- accuracy
pipeline_tag: text-classification
library_name: setfit
inference: true
base_model: sentence-transformers/all-mpnet-base-v2
---
"""
HEADER_KEYS = {"tags", "widget", "metrics", "pipeline_tag", "library_name", "inference", "base_model", "model-index"}
URL_OK = ("https://github.com/huggingface/setfit", "https://github.com/jimnoneill/xbox-toxicity-index","https://huggingface.co/", "https://www.sbert.net",
          "https://scikit-learn.org/", "https://arxiv.org/", "https://doi.org/")
norm = lambda s: re.sub(r"\s+", " ", str(s)).strip().lower()


def clean(t):
    assert t.startswith("---\n")
    end = t.index("\n---\n", 4)
    keys = set(re.findall(r"^([A-Za-z_-]+):", t[4:end], flags=re.M))
    assert keys <= HEADER_KEYS, keys - HEADER_KEYS
    mi = re.search(r"^model-index:\n(?:[ -].*\n)+", t[4:end] + "\n", flags=re.M)
    header = HEADER[:-4] + (mi.group(0) if mi else "") + "---\n"
    body = t[end + 5:]
    m = re.search(r"### Model Labels\n(.*?)(?=\n## )", body, flags=re.S)
    labels = re.findall(r"^\| (\S+) +\|", m.group(1), flags=re.M)
    labels = [x for x in labels if x not in ("Label", ":------")] or ["1", "0"]
    table = "| Label | Examples |\n|:------|:---------|\n" + "".join(f"| {x} | {NOTE} |\n" for x in labels)
    body = body[:m.start(1)] + table + body[m.end(1):]
    body, n = re.subn(r'preds = model\(.*?\)\n```', 'preds = model("Example post text")\n```', body, flags=re.S)
    assert n == 1, n
    return header + body


def training_texts(paths):
    out = []
    for p in paths:
        df = pd.read_parquet(p)
        cols = ["text"] if "text" in df.columns else [c for c in df.columns if pd.api.types.is_string_dtype(df[c])]
        for c in cols:
            if df[c].astype(str).str.len().mean() > 30:
                out += [norm(x) for x in df[c].dropna().astype(str)]
    out = [x for x in out if len(x) >= 20]
    assert out, "no training posts loaded"
    return out


def problems(t, texts):
    found = []
    flat = norm(t)
    for bad in ("widget:", "<li>", "twimg", "t.co/", "- text:"):
        if bad in t:
            found.append(bad)
    for url in re.findall(r"https?://[^\s)\]>'\"]+", t):
        if not url.startswith(URL_OK):
            found.append(url[:80])
    for x in texts:
        k = min(40, len(x))
        for s in {x[:k], x[(len(x) - k) // 2:(len(x) - k) // 2 + k], x[-k:]}:
            if s in flat:
                found.append("quotes a training post")
                break
    return found


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "clean":
        src, dst, texts = sys.argv[2], sys.argv[3], training_texts(sys.argv[4:])
        for h in HEADS:
            t = clean(open(os.path.join(src, f"setfit_{h}", "README.md"), encoding="utf8").read())
            assert not problems(t, texts), (h, problems(t, texts)[:5])
            out = os.path.join(dst, f"setfit_{h}", "README.md")
            if os.path.lexists(out):
                os.remove(out)
            open(out, "w", encoding="utf8").write(t)
        print("eight cards rebuilt and checked against", len(texts), "training posts")
    else:
        root, texts = sys.argv[2], training_texts(sys.argv[3:])
        bad = {h: problems(open(os.path.join(root, f"setfit_{h}", "README.md"), encoding="utf8").read(), texts)
               for h in HEADS}
        bad = {h: sorted(set(v))[:5] for h, v in bad.items() if v}
        print("cards with problems:", bad if bad else "none")
        sys.exit(1 if bad else 0)
