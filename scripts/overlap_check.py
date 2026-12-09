#!/usr/bin/env python3
"""Code-token overlap between evaluation tasks and training rows (near-copy check).

Tokens: identifiers and numbers in a helper's body, after dropping the shared boilerplate (the `def` line,
the native-op fallback lines, `convert_to_tensor`/`cast`/dtype-promotion lines) and the op's own name.
Similarity: Jaccard of token sets. Reports each eval task's max similarity to any training row.

  python overlap_check.py --catalog synth_catalog_heldout_v2 --train ../data/sft_full_v3.jsonl
"""
import argparse, importlib, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
BOILER = re.compile(r"_use_backend_agnostic_ops|convert_to_tensor|promote_to_float_dtype|result_type\(|^\s*def |"
                    r"return backend\.ops\.\w+\.\w+\([^)]*\)\s*$|backend\.ops\.cast\(\w+, dtype\)\s*$")
TOK = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+\.?\d*(?:e-?\d+)?")
COMMON = {"backend", "ops", "numpy", "math", "nn", "image", "linalg", "dtype", "dtypes", "return", "if", "not",
          "config", "hasattr", "and", "else", "None", "True", "False"}


def body_tokens(code, name):
    lines = [l for l in code.splitlines() if l.strip() and not BOILER.search(l)]
    toks = set(TOK.findall("\n".join(lines))) - COMMON - {name, f"_{name}"}
    return toks


def code_of(row):
    for k in ("completion_code", "code"):
        if row.get(k):
            return row[k]
    text = row.get("completion") or row.get("original_completion") or ""
    m = re.search(r"```python\n(.*?)```", text, re.S)
    return m.group(1) if m else text


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--catalog", required=True)
    p.add_argument("--train", required=True)
    p.add_argument("--top", type=int, default=8)
    a = p.parse_args()
    tasks = importlib.import_module(a.catalog).TASKS
    train = []
    for l in open(a.train):
        r = json.loads(l)
        name = r.get("op_name") or r.get("op") or ""
        t = body_tokens(code_of(r), name)
        if len(t) >= 3:
            train.append((name, t))
    res = []
    for t in tasks:
        q = body_tokens(t["code"], t["name"])
        best = max(((len(q & s) / len(q | s), n) for n, s in train if q | s), default=(0.0, ""))
        res.append((best[0], t["name"], best[1]))
    res.sort(reverse=True)
    print(f"{a.catalog}: {len(tasks)} tasks vs {len(train)} training rows; max Jaccard {res[0][0]:.2f}; "
          f"mean of per-task max {sum(r[0] for r in res) / len(res):.2f}")
    for s, n, m in res[:a.top]:
        print(f"  {s:.2f}  {n}  ~  {m}")


if __name__ == "__main__":
    main()
