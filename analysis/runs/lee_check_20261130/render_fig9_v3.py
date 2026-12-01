"""Render the Lee case-study figure (Figure 9 in v49) from the shadow root's v3 outputs; same plotting code as fig8."""
import os
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
OUTDIR = HERE.parent
SHROOT = HERE.parents[3]
assert SHROOT.name == "pipeline" and "lee_v3_20261130" in str(SHROOT)
sys.path.insert(0, str(SHROOT / "scripts/v7"))
import figs_common  # noqa: E402

figs_common.ROOT = str(SHROOT)
figs_common.V7 = str(SHROOT / "output/v7")
figs_common.DATA = str(SHROOT / "data")
figs_common.OUT = str(OUTDIR)
src = (HERE / "figs_04_lee_temporal_nonrepost.py").read_text()
fig8 = src.split("# ------------------------------------------------------------------ Fig 9")[0]
exec(compile(fig8, "figs_04_lee_temporal_nonrepost.py[fig8]", "exec"), {"__name__": "__main__"})
for ext in ("png", "pdf"):
    os.replace(OUTDIR / f"fig8_lee_case_study.{ext}", OUTDIR / f"fig9_lee_v3.{ext}")
print("wrote", OUTDIR / "fig9_lee_v3.png/.pdf")
