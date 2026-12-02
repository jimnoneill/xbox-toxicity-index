"""Add one reviewer's changes, as tracked changes, to a .docx exported from a shared Google Doc.

Co-authors' suggestions in the export (tracked insertions and deletions) and their comments are kept exactly. The
reviewer's layer edits only text that no co-author has touched, never nests a revision inside another, leaves comment
markers where they are, and gives its revisions ids above every id in the export (Google's exports reuse ids among
their own revisions). The result is meant for transcribing into the shared document by hand, so a rewritten sentence
is one deletion and one insertion, and word-level changes are kept only for swaps of a word or two.

    python -I gdoc_layer.py EXPORT.docx PLAN.json OUT.docx

PLAN.json:
    {"author": "...", "initials": "..",
     "paragraphs": {"<index>": "<new text>"},
     "comments": [["<text found in exactly one paragraph>", "<comment>"]],
     "replies": {"<id of an existing comment>": "<reply>"},
     "highlight": ["<inserted text to highlight in yellow>"],
     "forbid": "<optional regex that no new text may match>"}
<index> counts the export's body paragraphs in document order, table cells included. <new text> is the paragraph
as it reads with every co-author suggestion rejected and only this reviewer's changes accepted. Comment anchors are
looked up in that same text.

Checks on the result (any failure stops before writing): rejecting everything gives the export's base text;
accepting only the reviewer's layer gives the plan; accepting only the co-authors' layer gives what the export
shows; every co-author revision element, every paragraph without new markup and every other package part is
byte-identical; the reviewer's ids are unique.
"""
import copy
import difflib
import json
import random
import re
import sys
import zipfile
from datetime import datetime, timezone

import ftfy
from lxml import etree

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W14 = "http://schemas.microsoft.com/office/word/2010/wordml"
W15 = "http://schemas.microsoft.com/office/word/2012/wordml"
W16CID = "http://schemas.microsoft.com/office/word/2016/wordml/cid"
W16CEX = "http://schemas.microsoft.com/office/word/2018/wordml/cex"
XS = "{http://www.w3.org/XML/1998/namespace}space"
PARSER = etree.XMLParser(huge_tree=True, resolve_entities=False)
REV_PARTS = ("word/document.xml", "word/comments.xml", "word/commentsExtended.xml", "word/commentsIds.xml",
             "word/commentsExtensible.xml")
# children of w:rPr that must follow w:highlight (ECMA-376 CT_RPr order)
AFTER_HIGHLIGHT = {"u", "effect", "bdr", "shd", "fitText", "vertAlign", "rtl", "cs", "em", "lang", "eastAsianLayout",
                   "specVanish", "oMath", "rPrChange"}


def w(t):
    return f"{{{W}}}{t}"


REV = {w("ins"), w("del")}
MARKERS = {w("commentRangeStart"), w("commentRangeEnd"), w("bookmarkStart"), w("bookmarkEnd"), w("proofErr")}
tok = lambda s: re.findall(r"\s+|[^\s]+", s)


def ptext(p):
    return "".join(t.text or "" for t in p.iter(w("t")))


def view(p, accept):
    """Paragraph text with the revisions of the authors in `accept` accepted and all others rejected."""
    s = []
    for t in p.iter(w("t"), w("delText")):
        anc = [a for a in t.iterancestors() if a.tag in REV]
        ins_ok = all(a.get(w("author")) in accept for a in anc if a.tag == w("ins"))
        if t.tag == w("t") and not any(a.tag == w("del") for a in anc) and ins_ok:
            s.append(t.text or "")
        elif t.tag == w("delText") and ins_ok and not any(
                a.tag == w("del") and a.get(w("author")) in accept for a in anc):
            s.append(t.text or "")
    return "".join(s)


def exists(p, accept):
    """False for a paragraph whose mark was inserted by an author whose changes are rejected."""
    m = p.find(f"{w('pPr')}/{w('rPr')}/{w('ins')}")
    return m is None or m.get(w("author")) in accept


def views(paras, accept):
    return [view(p, accept) for p in paras if exists(p, accept)]


def sentences(s):
    parts = re.split(r"(?<=[.!?:;])(\s+)(?=[A-Z“(@])", s)
    out = [parts[k] + (parts[k + 1] if k + 1 < len(parts) else "") for k in range(0, len(parts), 2)]
    assert "".join(out) == s
    return out


def hunks(old, new):
    """(start, end, replacement) on `old`: sentence first; word level inside a sentence only for small swaps."""
    ops = []

    def words(x, y):
        a, b = tok(x), tok(y)
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            ops.append((op, "".join(a[i1:i2]), "".join(b[j1:j2])))

    sa, sb = sentences(old), sentences(new)
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, sa, sb, autojunk=False).get_opcodes():
        x, y = "".join(sa[i1:i2]), "".join(sb[j1:j2])
        if op != "replace":
            ops.append((op, x, y))
            continue
        olds, news, k = sa[i1:i2], sb[j1:j2], 0
        for s1 in olds:
            sim = [difflib.SequenceMatcher(None, tok(s1), tok(s2), autojunk=False) for s2 in news[k:]]
            hit = next((n for n, m in enumerate(sim) if m.ratio() >= 0.6), None)
            if hit is None:
                ops.append(("delete", s1, ""))
                continue
            if hit:
                ops.append(("insert", "", "".join(news[k:k + hit])))
            m, s2 = sim[hit], news[k + hit]
            ta, tb = tok(s1), tok(s2)
            sizes = [max(sum(1 for x in ta[i1:i2] if x.strip()), sum(1 for x in tb[j1:j2] if x.strip()))
                     for o, i1, i2, j1, j2 in m.get_opcodes() if o != "equal"]
            if m.ratio() >= 0.75 and max(sizes, default=0) <= 2 and sum(sizes) <= 3:
                words(s1, s2)
            else:
                ops.append(("replace", s1, s2))
            k += hit + 1
        if k < len(news):
            ops.append(("insert", "", "".join(news[k:])))
    out, pos = [], 0
    for op, x, y in ops:
        if op != "equal":
            if out and out[-1][1] == pos:
                s0, e0, y0 = out[-1]
                out[-1] = (s0, pos + len(x), y0 + y)
            else:
                out.append((pos, pos + len(x), y))
        pos += len(x)
    assert pos == len(old)
    res = old
    for s, e, y in reversed(out):
        res = res[:s] + y + res[e:]
    assert res == new
    return out


def segments(p):
    """Direct children of a paragraph with their span in its reject-all text."""
    out, pos = [], 0
    for c in p:
        if c.tag == w("pPr"):
            continue
        if c.tag == w("r"):
            n, kind = len("".join(t.text or "" for t in c.iter(w("t")))), "run"
        elif c.tag == w("del"):
            n, kind = len("".join(t.text or "" for t in c.iter(w("delText")))), "locked"
        elif c.tag == w("ins"):
            n, kind = 0, "locked"
        elif c.tag == w("hyperlink"):
            n, kind = len(ptext(c)), "locked"
        elif c.tag in MARKERS:
            n, kind = 0, "marker"
        else:
            raise AssertionError(("unexpected paragraph child", c.tag))
        out.append((c, kind, pos, pos + n))
        pos += n
    return out


def split_run(r, k):
    """Split a run with one text node at offset k; return the two halves, already in place."""
    ts = [x for x in r if x.tag != w("rPr")]
    assert len(ts) == 1 and ts[0].tag in (w("t"), w("delText")), "run with more than one text node"
    left, right = copy.deepcopy(r), copy.deepcopy(r)
    tag = ts[0].tag
    left.find(tag).text, right.find(tag).text = ts[0].text[:k], ts[0].text[k:]
    for x in (left, right):
        x.find(tag).set(XS, "preserve")
    parent = r.getparent()
    i = list(parent).index(r)
    parent.remove(r)
    parent.insert(i, right)
    parent.insert(i, left)
    return left, right


def split_at(p, off):
    for c, kind, a, b in segments(p):
        if a < off < b:
            assert kind == "run", ("split inside a co-author revision", off)
            split_run(c, off - a)
            return


def new_run(rpr, text, deleted=False):
    r = etree.Element(w("r"))
    if rpr is not None:
        r.append(copy.deepcopy(rpr))
    t = etree.SubElement(r, w("delText") if deleted else w("t"))
    t.text = text
    t.set(XS, "preserve")
    return r


class Layer:
    def __init__(self, author, date, first_id):
        self.author, self.date, self.n = author, date, first_id

    def rid(self):
        self.n += 1
        return str(self.n)

    def apply_hunk(self, p, s, e, y):
        split_at(p, s)
        split_at(p, e)
        seg = segments(p)
        for c, kind, a, b in seg:
            if kind == "locked" and (a < e and b > s or (a == b and s < a < e)):
                raise AssertionError(("change overlaps a co-author revision", s, e))
        covered = [(c, kind) for c, kind, a, b in seg
                   if s <= a and b <= e and (kind == "run" and a < b or kind == "marker" and s < a < e)]
        runs = [c for c, kind in covered if kind == "run"]
        src = runs[0] if runs else next(
            (c for c, kind, a, b in reversed(seg) if kind == "run" and b == s and a < b),
            next((c for c, kind, a, b in seg if kind == "run" and a == s and a < b), None))
        rpr = src.find(w("rPr")) if src is not None else None
        last, group = None, []

        def flush():
            nonlocal last
            if not group:
                return
            d = etree.Element(w("del"), {w("id"): self.rid(), w("author"): self.author, w("date"): self.date})
            p.insert(list(p).index(group[0]), d)
            for r in group:
                p.remove(r)
                for t in r.findall(w("t")):
                    t.tag = w("delText")
                    t.set(XS, "preserve")
                d.append(r)
            last = d
            group.clear()

        for c, kind in covered:
            if kind == "marker":
                flush()
            else:
                group.append(c)
        flush()
        if y:
            ins = etree.Element(w("ins"), {w("id"): self.rid(), w("author"): self.author, w("date"): self.date})
            ins.append(new_run(rpr, y))
            if last is not None:
                last.addnext(ins)
            else:
                before = [c for c, kind, a, b in seg if kind == "run" and b == s and a < b]
                if before:
                    before[-1].addnext(ins)
                else:
                    next(c for c, kind, a, b in seg if a >= s).addprevious(ins)


def highlight(root, author, text):
    """Highlight `text` in yellow inside the author's own insertion that contains it."""
    hits = [t for t in root.iter(w("t")) if text in (t.text or "") and any(
        a.tag == w("ins") and a.get(w("author")) == author for a in t.iterancestors())]
    assert len(hits) == 1, ("highlight target", text[:60], len(hits))
    r = hits[0].getparent()
    i = r.find(w("t")).text.index(text)
    if i:
        _, r = split_run(r, i)
    if len(text) < len(r.find(w("t")).text):
        r, _ = split_run(r, len(text))
    rpr = r.find(w("rPr"))
    if rpr is None:
        rpr = etree.Element(w("rPr"))
        r.insert(0, rpr)
    for old in rpr.findall(w("highlight")):
        rpr.remove(old)
    hl = etree.Element(w("highlight"), {w("val"): "yellow"})
    after = next((c for c in rpr if etree.QName(c).localname in AFTER_HIGHLIGHT), None)
    (after.addprevious(hl) if after is not None else rpr.append(hl))


def run_plan(export, plan, out):
    author, initials = plan["author"], plan["initials"]
    date = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    forbid = plan.get("forbid")

    def check_text(t):
        assert ftfy.fix_text(t, uncurl_quotes=False, normalization=None, fix_character_width=False,
                             fix_latin_ligatures=False) == t, ("encoding damage", t[:80])
        assert not (forbid and re.search(forbid, t)), ("forbidden text", t[:80])

    zin = zipfile.ZipFile(export)
    parts = {n: zin.read(n) for n in zin.namelist()}
    root0 = etree.fromstring(parts["word/document.xml"], PARSER)
    root = etree.fromstring(parts["word/document.xml"], PARSER)
    g0 = list(root0.find(w("body")).iter(w("p")))
    g = list(root.find(w("body")).iter(w("p")))
    coauthors = {e.get(w("author")) for e in root0.iter(w("ins"), w("del"), w("rPrChange"), w("pPrChange"))}
    assert author not in coauthors, "the export already has revisions by this author"
    base = [view(p, set()) for p in g0]
    target = {int(k): v for k, v in plan["paragraphs"].items() if v != base[int(k)]}
    for gi in target:
        assert exists(g0[gi], set()), ("plan edits a paragraph a co-author inserted", gi)

    orig_max = max(int(x) for x in re.findall(rb'w:id="(\d+)"', parts["word/document.xml"]))
    layer = Layer(author, date, orig_max + 100)
    for gi, t in target.items():
        hs = hunks(base[gi], t)
        for s, e, y in hs:
            if y:
                check_text(y)
        for s, e, y in reversed(hs):
            layer.apply_hunk(g[gi], s, e, y)
    for text in plan.get("highlight", []):
        highlight(root, author, text)

    cx = etree.fromstring(parts["word/comments.xml"], PARSER)
    ce = etree.fromstring(parts["word/commentsExtended.xml"], PARSER)
    ci = etree.fromstring(parts["word/commentsIds.xml"], PARSER)
    cl = etree.fromstring(parts["word/commentsExtensible.xml"], PARSER)
    used = set(re.findall(rb'paraId="([0-9A-F]{8})"', b"".join(parts[n] for n in parts if n.endswith(".xml"))))
    durable = set(re.findall(rb'durableId="([0-9A-F]{8})"', parts["word/commentsIds.xml"]))
    rnd = random.Random(0)

    def fresh(pool):
        while True:
            h = "%08X" % rnd.randrange(0x10000000, 0x7FFFFFFF)
            if h.encode() not in pool:
                pool.add(h.encode())
                return h

    next_cid = [max([int(c.get(w("id"))) for c in cx] + [-1]) + 1]
    para_of = {c.get(w("id")): c.find(w("p")).get(f"{{{W14}}}paraId") for c in cx}

    def anchor(p, cid, parent):
        if parent is None:
            ppr = p.find(w("pPr"))
            start = etree.Element(w("commentRangeStart"), {w("id"): cid})
            (ppr.addnext(start) if ppr is not None else p.insert(0, start))
            p.append(etree.Element(w("commentRangeEnd"), {w("id"): cid}))
            etree.SubElement(etree.SubElement(p, w("r")), w("commentReference"), {w("id"): cid})
            return
        st = [e for e in root.iter(w("commentRangeStart")) if e.get(w("id")) == parent][0]
        en = [e for e in root.iter(w("commentRangeEnd")) if e.get(w("id")) == parent][0]
        rf = [e for e in root.iter(w("commentReference")) if e.get(w("id")) == parent][0].getparent()
        st.addnext(etree.Element(w("commentRangeStart"), {w("id"): cid}))
        en.addnext(etree.Element(w("commentRangeEnd"), {w("id"): cid}))
        r = etree.Element(w("r"))
        etree.SubElement(r, w("commentReference"), {w("id"): cid})
        rf.addnext(r)

    def add_comment(text, p, parent=None):
        check_text(text)
        cid = str(next_cid[0])
        next_cid[0] += 1
        pid, did = fresh(used), fresh(durable)
        c = etree.SubElement(cx, w("comment"), {w("id"): cid, w("author"): author, w("date"): date,
                                                 w("initials"): initials})
        cp = etree.SubElement(c, w("p"), {f"{{{W14}}}paraId": pid, f"{{{W14}}}textId": "77777777"})
        cp.append(new_run(None, text))
        att = {f"{{{W15}}}paraId": pid, f"{{{W15}}}done": "0"}
        if parent is not None:
            att[f"{{{W15}}}paraIdParent"] = para_of[parent]
        etree.SubElement(ce, f"{{{W15}}}commentEx", att)
        etree.SubElement(ci, f"{{{W16CID}}}commentId", {f"{{{W16CID}}}paraId": pid, f"{{{W16CID}}}durableId": did})
        etree.SubElement(cl, f"{{{W16CEX}}}commentExtensible", {f"{{{W16CEX}}}durableId": did,
                                                                f"{{{W16CEX}}}dateUtc": date})
        anchor(p, cid, parent)

    for parent, text in plan.get("replies", {}).items():
        assert parent in para_of, ("no such comment", parent)
        add_comment(text, None, parent)
    marked = set()
    for key, text in plan.get("comments", []):
        hits = [gi for gi in range(len(g)) if exists(g0[gi], set()) and key in target.get(gi, base[gi])]
        assert len(hits) == 1, ("comment anchor", key, hits)
        marked.add(hits[0])
        add_comment(text, g[hits[0]])

    # ---- checks ----
    assert views(g, set()) == views(g0, set()), "reject-all changed"
    want = [target.get(gi, base[gi]) for gi in range(len(g0)) if exists(g0[gi], set())]
    got = views(g, {author})
    assert got == want, next((k, a[:90], b[:90]) for k, (a, b) in enumerate(zip(got, want)) if a != b)
    assert views(g, coauthors) == views(g0, coauthors), "co-author layer changed"
    sig = lambda r: [etree.tostring(e) for e in r.iter(w("ins"), w("del"), w("rPrChange"), w("pPrChange"))
                     if e.get(w("author")) != author]
    assert sig(root) == sig(root0), "a co-author revision element changed"
    ours = [e for e in root.iter(w("ins"), w("del")) if e.get(w("author")) == author]
    assert not any(a.tag in REV for e in ours for a in e.iterancestors()), "nested revision"
    ids = [e.get(w("id")) for e in ours]
    assert len(ids) == len(set(ids)) and (not ids or min(map(int, ids)) > orig_max), "revision ids"
    replied = {gi for gi in range(len(g)) for e in g[gi].iter(w("commentRangeStart")) if e.get(w("id")) in
               plan.get("replies", {})}
    for gi in range(len(g0)):
        if gi not in target and gi not in marked and gi not in replied:
            assert etree.tostring(g[gi]) == etree.tostring(g0[gi]), ("untouched paragraph changed", gi)
    old_c = {c.get(w("id")): etree.tostring(c) for c in etree.fromstring(parts["word/comments.xml"], PARSER)}
    assert all(etree.tostring(c) == old_c[c.get(w("id"))] for c in cx if c.get(w("id")) in old_c)

    out_parts = dict(parts)
    out_parts["word/document.xml"] = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
    for n, x in zip(REV_PARTS[1:], (cx, ce, ci, cl)):
        out_parts[n] = etree.tostring(x, xml_declaration=True, encoding="UTF-8", standalone=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for it in zin.infolist():
            if not it.filename.endswith("/"):
                z.writestr(copy.copy(it), out_parts[it.filename])
    zo = zipfile.ZipFile(out)
    assert zo.testzip() is None
    assert all(zo.read(n) == parts[n] for n in parts if n not in REV_PARTS)
    every = coauthors | {author}
    return {"paragraphs": sorted(target), "deletions": sum(e.tag == w("del") for e in ours),
            "insertions": sum(e.tag == w("ins") for e in ours), "comments": next_cid[0] - len(old_c),
            "accepted": {gi: view(g[gi], every) for gi in target}}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    export, plan_path, out = sys.argv[1:4]
    res = run_plan(export, json.load(open(plan_path, encoding="utf-8")), out)
    print(f"{len(res['paragraphs'])} paragraphs changed {res['paragraphs']}; {res['deletions']} deletions, "
          f"{res['insertions']} insertions; {res['comments']} new comments -> {out}")
