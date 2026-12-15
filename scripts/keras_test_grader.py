"""Grade backend-agnostic `_<op>()` candidates with Keras's OWN test suite.

Two modes:

  sweep   Run the existing tests of the given ops on an unmodified Keras checkout
          with the backend-agnostic path forced on (finds bugs / test gaps in
          merged fallbacks, and calibrates the grader: merged gold should pass).

  grade   For each model completion: extract code (op_gate_checks), Gate-1 lint,
          splice the candidate helper into a Keras worktree, run the op's tests
          on each backend with the agnostic path forced on, restore the file.

Pass@1 for a sample = it parses, defines `_<op>`, the module imports, and every
selected test passes on every requested backend.

Usage:
  python keras_test_grader.py sweep --repo R --ids IDS --ops-from gold_all.jsonl \
      --backends jax,numpy --out sweep.json
  python keras_test_grader.py grade --repo WT --ids IDS --tasks tasks.jsonl \
      --completions completions.jsonl --backends numpy,jax,mlx,openvino --out results.jsonl
"""
import argparse
import ast
import collections
import json
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from op_gate_checks import extract_code_and_spec, run_gate1_lint  # noqa: E402

PY = os.environ.get("KOPS_PYTHON", sys.executable)


# ---------------------------------------------------------------- test selection
def load_ids(path):
    return [l.strip() for l in open(path) if "::" in l]


def select_ids(ids, op, module=None):
    pat = re.compile(rf"::test_{re.escape(op)}(_|$)")
    out = [i for i in ids if pat.search(i)]
    if module:
        out = [i for i in out if f"/{module}_test.py::" in i] or out
    return out


# ---------------------------------------------------------------- pytest runner
def run_pytest(repo, ids, backend, timeout=900):
    """Runs the given node ids; returns {node_id: (status, message)} or raises."""
    with tempfile.TemporaryDirectory() as td:
        junit = Path(td) / "j.xml"
        argfile = Path(td) / "ids.txt"
        argfile.write_text("\n".join(ids))
        env = dict(os.environ, KERAS_BACKEND=backend, KERAS_USE_BACKEND_AGNOSTIC_OPS="1",
                   PYTHONPATH=f"{repo}:{SCRIPTS}", JAX_PLATFORMS="cpu")
        cmd = [PY, "-m", "pytest", "-o", "addopts=", "-p", "no:cacheprovider",
               "-p", "force_agnostic_plugin", "-q", "-x" if False else "-q",
               f"--junitxml={junit}", f"@{argfile}"]
        try:
            proc = subprocess.run(cmd, cwd=repo, env=env, capture_output=True,
                                  text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"__run__": ("timeout", f"pytest exceeded {timeout}s")}
        if not junit.exists():
            tail = (proc.stdout + proc.stderr)[-1500:]
            return {"__run__": ("import_error", tail)}
        results = {}
        for tc in ET.parse(junit).iter("testcase"):
            cls = tc.get("classname", "")
            name = tc.get("name", "")
            file_part = cls.rsplit(".", 1)[0].replace(".", "/") + ".py"
            nid = f"{file_part}::{cls.rsplit('.', 1)[-1]}::{name}"
            status, msg = "passed", ""
            for tag in ("failure", "error", "skipped"):
                el = tc.find(tag)
                if el is not None:
                    status = {"failure": "failed", "error": "error", "skipped": "skipped"}[tag]
                    msg = (el.get("message") or el.text or "")[:400]
                    break
            results[nid] = (status, msg)
        if not results and proc.returncode not in (0, 5):
            results["__run__"] = ("import_error", (proc.stdout + proc.stderr)[-1500:])
        return results


def summarize(res):
    c = collections.Counter(s for s, _ in res.values())
    fails = [(k, m) for k, (s, m) in res.items() if s in ("failed", "error", "timeout", "import_error")]
    return {"passed": c["passed"], "failed": c["failed"] + c["error"], "skipped": c["skipped"],
            "run_error": "__run__" in res, "failures": fails[:6]}


# ---------------------------------------------------------------- splicing
def _top_level_spans(tree, names):
    spans = []
    for n in tree.body:
        nm = None
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            nm = n.name
        elif isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            nm = n.targets[0].id
        if nm in names:
            start = min([n.lineno] + [d.lineno for d in getattr(n, "decorator_list", [])])
            spans.append((start, n.end_lineno, nm))
    return spans


# Names the prompt promises are in scope (rule 6). numpy.py imports all of them; math.py,
# image.py, nn.py and linalg.py import only some (image.py has no `config`). The grader
# adds the missing ones so the promise holds in every module (plumbing a contributor adds).
SCOPE_IMPORTS = {
    "builtins": "import builtins",
    "python_math": "import math as python_math",
    "config": "from keras.src.backend import config",
    "dtypes": "from keras.src.backend.common import dtypes",
    "result_type": "from keras.src.backend.common import result_type",
    "standardize_dtype": "from keras.src.backend.common import standardize_dtype",
    "canonicalize_axes": "from keras.src.backend.common.backend_utils import canonicalize_axes",
    "canonicalize_axis": "from keras.src.backend.common.backend_utils import canonicalize_axis",
}


def _module_level_names(src):
    names = set()
    for n in ast.parse(src).body:
        if isinstance(n, ast.Import):
            names |= {a.asname or a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            names |= {a.asname or a.name for a in n.names}
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, ast.Assign):
            names |= {t.id for t in n.targets if isinstance(t, ast.Name)}
    return names


def splice(module_src, op, module, candidate_code, remove_names=()):
    """Return (new_source, notes). Raises SyntaxError if result does not parse."""
    notes = []
    tree = ast.parse(module_src)
    lines = module_src.splitlines(keepends=True)
    for start, end, nm in sorted(_top_level_spans(tree, set(remove_names) | {f"_{op}"}), reverse=True):
        del lines[start - 1:end]
    src = "".join(lines)
    # route the public op and its Operation class through the helper
    src, n_sub = re.subn(rf"backend\.(?:ops\.)?{module}\.{re.escape(op)}\(", f"_{op}(", src)
    # Operation classes that store the native op as `call_fn = backend.ops.<m>.<op>` (no call).
    # Late-bound lambda: the class body runs at import, before the appended helper exists.
    src, n_cls = re.subn(rf"(\bcall_fn\s*=\s*)backend\.(?:ops\.)?{module}\.{re.escape(op)}\b(?!\s*\()",
                         rf"\1lambda *args, **kwargs: _{op}(*args, **kwargs)", src)
    notes.append(f"rerouted_calls={n_sub}")
    # Classes that bind the helper itself at import (`call_fn = _exp2`); the helper is
    # removed and re-appended at module end, so bind late here too.
    src, n_cls2 = re.subn(rf"(\bcall_fn\s*=\s*)_{re.escape(op)}\b(?!\s*\()",
                          rf"\1lambda *args, **kwargs: _{op}(*args, **kwargs)", src)
    n_cls += n_cls2
    if n_cls:
        notes.append(f"rerouted_call_fn={n_cls}")
    leftover = re.findall(rf"backend\.(?:ops\.)?{module}\.{re.escape(op)}\b", src)
    if leftover:
        notes.append(f"UNROUTED_REFERENCES={len(leftover)}")
    existing = {nm for _, _, nm in _top_level_spans(ast.parse(src), _all_top_names(candidate_code))}
    if existing:
        notes.append(f"redefines_existing={sorted(existing)}")
    present = _module_level_names(src)
    shim = [line for name, line in SCOPE_IMPORTS.items() if name not in present]
    if shim:
        notes.append(f"scope_shim={[n for n in SCOPE_IMPORTS if n not in present]}")
    src = (src.rstrip() + "\n\n\n# ---- scope shim + candidate (spliced by keras_test_grader) ----\n"
           + "".join(line + "\n" for line in shim) + candidate_code.strip() + "\n")
    ast.parse(src)
    return src, notes


def _all_top_names(code):
    try:
        t = ast.parse(code)
    except SyntaxError:
        return set()
    names = set()
    for n in t.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, ast.Assign):
            names |= {x.id for x in n.targets if isinstance(x, ast.Name)}
    return names


# ---------------------------------------------------------------- modes
def cmd_sweep(a):
    ids = load_ids(a.ids)
    ops = [json.loads(l) for l in open(a.ops_from)]
    # A task row may pin its own test ids (fresh ops, SELECTION_PROTOCOL_ADDENDUM_7.md); older rows do not.
    by_op = {r["op"]: (r.get("test_ids") or select_ids(ids, r["op"], r["module"])) for r in ops}
    all_ids = sorted({i for v in by_op.values() for i in v})
    report = {"backends": {}, "ops_without_tests": [o for o, v in by_op.items() if not v]}
    for b in a.backends.split(","):
        res = run_pytest(a.repo, all_ids, b, timeout=a.timeout)
        per = {}
        for op, sel in by_op.items():
            sub = {k: v for k, v in res.items() if k in sel}
            if "__run__" in res:
                sub["__run__"] = res["__run__"]
            per[op] = summarize(sub)
        report["backends"][b] = per
        bad = {o: s for o, s in per.items() if s["failed"] or s["run_error"]}
        print(f"[{b}] {len(all_ids)} tests over {len(by_op)} ops -> "
              f"{len(by_op) - len(bad)} ops clean, {len(bad)} with failures: {sorted(bad)}")
    Path(a.out).write_text(json.dumps(report, indent=1))


def cmd_grade(a):
    ids = load_ids(a.ids)
    tasks = {t["task_id"]: t for t in map(json.loads, open(a.tasks))}
    comps = [json.loads(l) for l in open(a.completions)]
    backends = a.backends.split(",")
    done = set()
    if getattr(a, "resume", False) and Path(a.out).exists():
        done = {(r["task_id"], r.get("sample_id", 0)) for r in map(json.loads, open(a.out))}
        print(f"resume: {len(done)} already graded in {a.out}")
    out = open(a.out, "a" if done else "w")
    skipped = [c["task_id"] for c in comps if c["task_id"] not in tasks]
    if skipped:
        print(f"skipping {len(skipped)} completions not in {a.tasks} (e.g. held-out tasks; grade those with heldout_eval.py)")
    comps = [c for c in comps if c["task_id"] in tasks and (c["task_id"], c.get("sample_id", 0)) not in done]
    for c in comps:
        t = tasks[c["task_id"]]
        op, module = t["op"], t["module"]
        rec = {"task_id": t["task_id"], "op": op, "split": t.get("split"), "sample_id": c.get("sample_id", 0)}
        code, spec = extract_code_and_spec(c["raw_output"])
        rec["has_spec"] = spec is not None
        g1 = run_gate1_lint(code, op)
        rec["gate1"] = {"passed": g1.passed, "category": g1.category, "details": g1.details[:3]}
        mod_path = Path(a.repo) / f"keras/src/ops/{module}.py"
        orig = mod_path.read_text()
        try:
            new_src, notes = splice(orig, op, module, code, t.get("remove_names", []))
            rec["splice_notes"] = notes
        except SyntaxError as e:
            rec.update(passed=False, category="syntax_error", error=str(e)[:200])
            out.write(json.dumps(rec) + "\n"); out.flush()
            print(f"{op:16s} sample={rec['sample_id']} SYNTAX_ERROR"); continue
        if f"_{op}" not in _all_top_names(code):
            rec.update(passed=False, category="missing_helper")
            out.write(json.dumps(rec) + "\n"); out.flush()
            print(f"{op:16s} sample={rec['sample_id']} MISSING_HELPER"); continue
        sel = t.get("test_ids") or select_ids(ids, op, module)
        rec["n_tests"] = len(sel)
        rec["backends"] = {}
        try:
            mod_path.write_text(new_src)
            for b in backends:
                rec["backends"][b] = summarize(run_pytest(a.repo, sel, b, timeout=a.timeout))
                st = rec["backends"][b]
                if getattr(a, "fail_fast", False) and (st["failed"] or st["run_error"] or not st["passed"]):
                    # The op already cannot pass (a pass needs every backend); skip the rest.
                    rec["skipped_backends"] = backends[backends.index(b) + 1:]
                    break
        finally:
            mod_path.write_text(orig)
        ok_tests = all(not s["failed"] and not s["run_error"] and s["passed"] > 0
                       for s in rec["backends"].values())
        rec["passed_tests"] = ok_tests
        rec["passed"] = ok_tests and g1.passed
        if rec["passed"]:
            rec["category"] = "ok"
        elif not ok_tests:
            rec["category"] = ("import_error" if any(s["run_error"] for s in rec["backends"].values())
                               else "test_failure")
        else:
            rec["category"] = g1.category
        out.write(json.dumps(rec) + "\n"); out.flush()
        print(f"{op:16s} sample={rec['sample_id']} tests={len(sel):3d} -> {rec['category']} "
              + " ".join(f"{b}:{s['passed']}/{s['passed'] + s['failed']}" for b, s in rec["backends"].items()))
    out.close()
    res = [json.loads(l) for l in open(a.out)]
    summ = {"n": len(res), "pass@1": sum(r["passed"] for r in res) / max(1, len(res)),
            "tests_pass_rate": sum(r.get("passed_tests", False) for r in res) / max(1, len(res)),
            "categories": collections.Counter(r["category"] for r in res),
            "by_split": {s: sum(r["passed"] for r in res if r["split"] == s) / max(1, sum(r["split"] == s for r in res))
                         for s in {r["split"] for r in res}}}
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep")
    s.add_argument("--repo", required=True); s.add_argument("--ids", required=True)
    s.add_argument("--ops-from", required=True); s.add_argument("--backends", default="jax,numpy")
    s.add_argument("--out", required=True); s.add_argument("--timeout", type=int, default=1800)
    g = sub.add_parser("grade")
    g.add_argument("--repo", required=True); g.add_argument("--ids", required=True)
    g.add_argument("--tasks", required=True); g.add_argument("--completions", required=True)
    g.add_argument("--backends", default="numpy,jax,mlx,openvino")
    g.add_argument("--out", required=True); g.add_argument("--timeout", type=int, default=900)
    g.add_argument("--resume", action="store_true", help="keep results already in --out and grade the rest")
    g.add_argument("--fail-fast", action="store_true",
                   help="stop testing an op after its first failing backend (pass/fail unchanged; "
                        "per-backend detail only for the backends run)")
    a = p.parse_args()
    {"sweep": cmd_sweep, "grade": cmd_grade}[a.cmd](a)


if __name__ == "__main__":
    main()
