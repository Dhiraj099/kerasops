#!/usr/bin/env python3
"""Fresh real-world test (SELECTION_PROTOCOL_ADDENDUM_7.md): ops whose backend-agnostic fallback Keras's
maintainers merged AFTER our pin, and that are not among our 53 eval ops.

The set is derived mechanically, not hand-picked: every public op in keras/src/ops/*.py that has no `_<op>`
helper at our pin (5c5480d, Dec 7) and has one at the fixed master commit (MASTER), minus our 53.

- Prompts are built exactly like the 53 eval tasks (build_tasks.public_parts + build_prompt), from the PIN
  source, where no fallback existed yet. So the model sees what it would have seen on Dec 7.
- The maintainers' merged helper (at MASTER) is kept as `reference_completion_code`, for the harness control
  only. It is never shown to a model.
- Tests are pinned per op (`test_ids`) at MASTER: the grader's usual name rule (`::test_<op>` / `test_<op>_*`)
  plus every test in the op's own test class (class name, lowercased, minus "numpy" and "test", equals the op
  name without underscores, e.g. KronTest, NumPyTestRot90). The class rule is needed because master tests
  kron only through `KronTest(BinaryOpTest)`.

usage: python scripts/build_fresh_tasks.py <keras_clone> <master_ids.txt>
writes data/tasks_fresh.jsonl
"""
import ast
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_tasks import public_parts  # noqa: E402
from dataset_schema_and_dpo import OpExample, build_prompt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PIN = "5c5480d819bbc0d9c300b1593c6e22b9f9b3337e"
MASTER = "a228dc2409c775269bb60ce0f91132c915f03c75"  # keras master, fetched 2026-12-16 ~04:00 IST
EXPECTED = ["isin", "isneginf", "isposinf", "isreal", "kron", "percentile", "rot90", "searchsorted", "select"]


def git(repo, *args):
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, check=True).stdout


def scan(repo, rev):
    helpers, public = {}, {}
    for f in git(repo, "ls-tree", "--name-only", rev, "keras/src/ops/").split():
        if not f.endswith(".py") or f.endswith("_test.py"):
            continue
        src = git(repo, "show", f"{rev}:{f}")
        for n in ast.parse(src).body:
            if isinstance(n, ast.FunctionDef):
                if n.name.startswith("_") and not n.name.startswith("__"):
                    helpers[n.name[1:]] = (f, ast.get_source_segment(src, n))
                else:
                    public.setdefault(n.name, f)
    return helpers, public


def own_class(cls, op):
    k = cls.lower()
    for w in ("numpy", "test"):
        k = k.replace(w, "")
    return k == op.replace("_", "")


def main(repo, ids_path):
    ours = {json.loads(l)["op"] for l in open(ROOT / "data/tasks_eval_v2.jsonl")}
    held = {json.loads(l).get("op") for f in ("tasks_heldout.jsonl", "tasks_heldout_v2.jsonl")
            for l in open(ROOT / "data" / f)}
    hp, _ = scan(repo, PIN)
    hm, pm = scan(repo, MASTER)
    fresh = sorted(op for op in hm if op not in hp and op in pm and op not in ours)
    assert fresh == EXPECTED, fresh
    assert not set(fresh) & held, set(fresh) & held
    ids = [l.strip() for l in open(ids_path) if "::" in l]
    with tempfile.TemporaryDirectory() as td:   # the pin's source, for prompts
        for f in ("keras/src/ops/numpy.py", "keras/src/backend/numpy/ops/numpy.py"):
            p = Path(td) / f
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(git(repo, "show", f"{PIN}:{f}"))
        rows = []
        for op in fresh:
            module = Path(hm[op][0]).stem
            assert module == "numpy", (op, module)
            sig, doc, ref = public_parts(td, module, op)
            assert ref, f"no numpy reference for {op}"
            ex = OpExample(op, module, sig, doc, "", "", "eval_fresh", "eval_fresh", ref)
            name = [i for i in ids if re.search(rf"::test_{re.escape(op)}(_|$|\[)", i)]
            cls = [i for i in ids if own_class(i.split("::")[1], op)]
            sel = sorted(set(name) | set(cls))
            assert sel, f"no tests for {op}"
            log = git(repo, "log", "--format=%h %cs %s", f"{PIN}..{MASTER}", "--", "keras/src/ops/numpy.py")
            pr = next((l for l in log.splitlines() if re.search(rf"\b{re.escape(op)}\b", l)), "")
            rows.append({"task_id": f"fresh:{op}", "op": op, "module": module, "split": "eval_fresh",
                         "prompt": build_prompt(ex), "remove_names": [],
                         "reference_completion_code": hm[op][1], "merged_commit": pr,
                         "signature": sig, "docstring": doc, "reference_impl": ref,
                         "test_ids": sel, "keras_master": MASTER, "prompt_source": PIN})
    out = ROOT / "data/tasks_fresh.jsonl"
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for r in rows:
        print(f"{r['op']:13s} tests={len(r['test_ids']):3d}  {r['merged_commit']}")
    print(f"wrote {out}: {len(rows)} tasks")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
