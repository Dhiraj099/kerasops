"""Count rows whose code calls a `backend.ops.<name>` that does not exist at Keras's top level (the pilot's main
failure). Run with Keras at the pinned commit on the path, e.g.

  KERAS_BACKEND=numpy PYTHONPATH=<keras@5c5480d> python scripts/count_invented_paths.py

Counts over every ```python block of each answer, for the original completion and Adaptive Data's rewrite.
"""
import json
import re
from pathlib import Path

from keras.src import backend

ROOT = Path(__file__).resolve().parents[1]
TOP = {n for n in dir(backend.ops) if not n.startswith("_")}
PAT = re.compile(r"backend\.ops\.([A-Za-z_][A-Za-z0-9_]*)\b(?!\.)")
BLOCK = re.compile(r"```python\n(.*?)```", re.S)


def invented(text):
    return [m for code in BLOCK.findall(text or "") for m in PAT.findall(code) if m not in TOP]


for name, path in (("pilot (Addendum 3)", "data/adaptive_pilot_831aaf21.jsonl"), ("run 4-AD (Addendum 6)", "runs/adaptive_4ad.jsonl")):
    rows = [json.loads(l) for l in open(ROOT / path)]
    orig = sum(bool(invented(r["completion"])) for r in rows)
    new = sum(bool(invented(r["enhanced_completion"])) for r in rows)
    print(f"{name}: {len(rows)} rows; with a nonexistent backend.ops.<name> call: original {orig}, "
          f"Adaptive Data's rewrite {new} ({100 * new / len(rows):.1f}%)")
