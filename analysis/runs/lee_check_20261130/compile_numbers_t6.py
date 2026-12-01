"""Assemble numbers_t6.json in the shadow t6 directory from the per-task outputs (same layout as the original file)."""
import json
from pathlib import Path

T6 = Path.home() / "x_box/pipeline/output/v7/lee_v3_20261130/pipeline/output/v7/t6"
old = json.load(open(Path.home() / "x_box/pipeline/output/v7/t6/numbers_t6.json"))
load = lambda n: json.load(open(T6 / n))
num = dict(phase="T6", completeness=load("completeness.json"), pelt=load("pelt.json"),
           volume_models=load("volume_numbers.json"), content=load("content_numbers.json"),
           contrast=load("contrast_numbers.json"), notes=old.get("notes", []))
(T6 / "numbers_t6.json").write_text(json.dumps(num, indent=1, default=float))
print("wrote", T6 / "numbers_t6.json", sorted(num))
