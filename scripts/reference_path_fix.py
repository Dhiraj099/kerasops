#!/usr/bin/env python3
"""Post-hoc, descriptive (not pre-registered): how much of the large-model reference's gap is Keras's internal
function layout? Rewrites only `backend.ops.<name>` calls that do not exist at the top level of `backend.ops` but do
exist in exactly one of its submodules (numpy, math, nn, core, linalg, image), e.g. `backend.ops.sqrt` ->
`backend.ops.numpy.sqrt`. Nothing else in the answer changes.

  KERAS_BACKEND=numpy python scripts/reference_path_fix.py IN.jsonl OUT.jsonl [FIELD]

FIELD is the text field to rewrite (default raw_output; enhanced_completion for Adaptive Data rows).
"""
import json
import re
import sys

from keras.src import backend

ops = backend.ops
SUBS = ("numpy", "math", "nn", "core", "linalg", "image")
top = {n for n in dir(ops) if not n.startswith("_")}
where = {}
for s in SUBS:
    for n in dir(getattr(ops, s)):
        if not n.startswith("_"):
            where.setdefault(n, []).append(s)

pat = re.compile(r"\bbackend\.ops\.([A-Za-z_]\w*)\b(?!\s*\.)")
FIELD = sys.argv[3] if len(sys.argv) > 3 else "raw_output"
n_rows = n_calls = n_changed_rows = 0
with open(sys.argv[2], "w") as out:
    for line in open(sys.argv[1]):
        r = json.loads(line)
        changed = 0

        def fix(m):
            global n_calls
            name = m.group(1)
            if name in top or len(where.get(name, [])) != 1:
                return m.group(0)
            n_calls += 1
            nonlocal_changed[0] += 1
            return f"backend.ops.{where[name][0]}.{name}"

        nonlocal_changed = [0]
        r[FIELD] = pat.sub(fix, r[FIELD])
        r["path_fixed_calls"] = nonlocal_changed[0]
        n_rows += 1
        n_changed_rows += nonlocal_changed[0] > 0
        out.write(json.dumps(r) + "\n")
print(f"{n_rows} answers; {n_changed_rows} changed; {n_calls} calls rewritten")
