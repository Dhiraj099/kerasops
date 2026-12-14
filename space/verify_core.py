"""Core verification logic of the KerasOps Verifier Space.

Importable without gradio (app.py is only the UI). It reuses the project's grader
modules unchanged (op_gate_checks.py, keras_test_grader.py, force_agnostic_plugin.py,
copied next to this file), so a verdict here matches `keras_test_grader.py grade`:

  1. extract the code from a model answer (last ```python block, <spec> stripped)
  2. Gate 1 contract lint (`run_gate1_lint`)
  2b. native-passthrough check (`native_passthrough`, copied from scripts/op_verifier.py):
     the fallback path must not call the native op it replaces
  3. splice the candidate `_<op>()` helper into keras/src/ops/<module>.py of a Keras
     checkout pinned to KERAS_COMMIT (fresh copy of the pristine file per run,
     restored afterwards, under a lock)
  4. run the op's own Keras tests (ids from data/collected_ids.txt) per backend with
     the backend-agnostic path forced on (force_agnostic_plugin), time-limited.

passed_strict = Gate 1 passes AND every selected test passes on every backend
                (= `passed` of keras_test_grader.py grade).
passed        = passed_strict AND the fallback does not call the native op (genuine).
A strict pass that calls the native op is reported as "passes tests, not genuine".

CLI:
  python verify_core.py verify --op hypot --file answer.md [--backends numpy,jax]
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

SPACE_DIR = Path(__file__).resolve().parent
DATA_DIR = SPACE_DIR / "data"
if str(SPACE_DIR) not in sys.path:
    sys.path.insert(0, str(SPACE_DIR))

import keras_test_grader as ktg  # noqa: E402  (copied, unmodified)
from op_gate_checks import extract_code_and_spec, run_gate1_lint  # noqa: E402

# ----------------------------------------------------------------- configuration
KERAS_REPO_URL = os.environ.get("KOPS_KERAS_URL", "https://github.com/keras-team/keras.git")
KERAS_COMMIT = "5c5480d819bbc0d9c300b1593c6e22b9f9b3337e"
KERAS_DIR = Path(os.environ.get(
    "KOPS_KERAS_DIR", Path(tempfile.gettempdir()) / f"kops_keras_{KERAS_COMMIT[:12]}"))
BACKENDS = ("numpy", "jax")
MODULES = ("numpy", "math", "image", "linalg", "nn")
TEST_TIMEOUT = int(os.environ.get("KOPS_TEST_TIMEOUT", "240"))
MAX_ANSWER_CHARS = 30_000
LOCK_FILE = Path(tempfile.gettempdir()) / (
    "kops_verifier_" + hashlib.sha1(str(KERAS_DIR).encode()).hexdigest()[:10] + ".lock")
CUSTOM = "custom"

TASKS_FILE = DATA_DIR / "tasks_eval_v2.jsonl"
IDS_FILE = DATA_DIR / "collected_ids.txt"
BASE_COMPLETIONS = [DATA_DIR / "completions_base.jsonl", DATA_DIR / "completions_base_new.jsonl"]
BASE_RESULTS = [DATA_DIR / "results_base_v2.jsonl", DATA_DIR / "results_base_new.jsonl"]
R3_COMPLETIONS = [DATA_DIR / "completions_r3.jsonl"]  # the 53 Keras-op rows of runs/completions_r3.jsonl
R3_RESULTS = [DATA_DIR / "results_r3_ops_strict.jsonl"]
PASSTHROUGH_AUDIT = DATA_DIR / "passthrough_audit.json"
# Check 3: the project's test-blind verifier (op_verifier.py + verifier_specs.py, synced unchanged from the
# dataset repo's scripts/, frozen at commit f58fd00). It never reads Keras's tests; it compares the helper's
# values (Gate 2) and dtypes (Gate 4) with each backend's native op, plus gradients (Gate 3) and JIT (Gate 5)
# on jax. The project runs it on 4 backends; this Space runs it on numpy and jax (CPU).
VERIFIER_BACKENDS = ("numpy", "jax")
VERIFIER_TIMEOUT = int(os.environ.get("KOPS_VERIFIER_TIMEOUT", "240"))
VERIFIER_RETRO = {"base": DATA_DIR / "verifier_retro_base4b.jsonl", "r3": DATA_DIR / "verifier_retro_r3.jsonl"}
# Examples-tab sources: key -> (label, model name in passthrough_audit.json, completions, results)
SOURCES = {
    "base": ("Base Qwen3.5-4B", "Base 4B", BASE_COMPLETIONS, BASE_RESULTS),
    "r3": ("Run 3 (selected adapter)", "Run 3", R3_COMPLETIONS, R3_RESULTS),
}
PASSTHROUGH_MSG = ("Fallback calls the native op it replaces ({calls}): this would pass Keras's tests on "
                   "every backend that has the native op but implements nothing for a backend without "
                   "it — not a genuine fallback.")


def _scrub_secrets_from_env():
    """User code runs in pytest subprocesses that inherit os.environ; drop secrets."""
    pat = re.compile(r"TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|CREDENTIAL|PRIVATE_KEY", re.I)
    for k in [k for k in os.environ if pat.search(k)]:
        os.environ.pop(k, None)


_scrub_secrets_from_env()


# ----------------------------------------------------------------- data
def _read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


TASKS = _read_jsonl(TASKS_FILE)
TASKS_BY_OP = {t["op"]: t for t in TASKS}
TASKS_BY_ID = {t["task_id"]: t for t in TASKS}
TEST_IDS = ktg.load_ids(IDS_FILE)


def op_label(t):
    return f"{t['op']}  ·  {t['module']}  ·  {t.get('split', '?')}"


def op_choices(include_custom=True):
    """(label, value) pairs for a dropdown; value is the op name or 'custom'."""
    ch = [(op_label(t), t["op"]) for t in TASKS]
    if include_custom:
        ch.append(("custom (type the op name / module below)", CUSTOM))
    return ch


def tests_for(op, module):
    return ktg.select_ids(TEST_IDS, op, module)


def infer_module(op):
    """Module whose *_test.py has the most `test_<op>` ids at the pinned commit."""
    best, n_best = None, 0
    for m in MODULES:
        n = sum(f"/{m}_test.py::" in i for i in ktg.select_ids(TEST_IDS, op))
        if n > n_best:
            best, n_best = m, n
    return best


def infer_op_from_code(code):
    """The top-level `_name` def containing the agnostic guard, else the last `_name` def."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("_")
            and not n.name.startswith("__")]
    for n in defs:
        if "_use_backend_agnostic_ops" in ast.dump(n):
            return n.name[1:]
    return defs[-1].name[1:] if defs else None


# ----------------------------------------------------------------- check 1b: native passthrough
# Copied from scripts/op_verifier.py (keep in sync; stdlib only). Keras's tests force the
# agnostic path on, but every test backend also has the native op, so a fallback that calls
# `backend.ops.<module>.<op>(...)` itself passes them while implementing nothing.
def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def native_passthrough(code, op):
    """Names of calls to the native op itself outside the `_use_backend_agnostic_ops` guard."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    hits = []
    for fn in ast.walk(tree):
        if not (isinstance(fn, ast.FunctionDef) and fn.name == f"_{op}"):
            continue
        for stmt in fn.body:
            nodes = [stmt]
            if isinstance(stmt, ast.If) and "_use_backend_agnostic_ops" in ast.unparse(stmt.test):
                nodes = list(stmt.orelse)  # the guarded native dispatch is the allowed use
            for n in nodes:
                for c in ast.walk(n):
                    if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == op:
                        name = _dotted(c.func)
                        if name.startswith("backend."):
                            hits.append(name)
    return hits


def passthrough_message(calls):
    return PASSTHROUGH_MSG.format(calls=", ".join(f"`{c}`" for c in calls))


# ----------------------------------------------------------------- safety pre-check
# Not part of the grading contract (that is Gate 1). A best-effort filter because a
# public Space executes pasted code inside pytest; the container is the real sandbox.
_ALLOWED_IMPORT_ROOTS = {"keras", "math", "functools", "itertools", "operator", "numbers",
                         "typing", "collections", "warnings", "builtins", "dataclasses",
                         # rejected by Gate 1 anyway, but harmless to import:
                         "numpy", "np", "jax", "scipy"}
_BLOCKED_NAMES = {"exec", "eval", "compile", "open", "__import__", "globals", "locals", "vars",
                  "breakpoint", "input", "exit", "quit", "setattr", "delattr", "memoryview",
                  "os", "sys", "subprocess", "socket", "shutil", "importlib", "ctypes", "pathlib",
                  "pickle", "marshal", "system", "popen", "spawn", "fork", "environ", "urllib",
                  "requests", "http", "signal", "threading", "multiprocessing", "io_utils",
                  "file_utils"}


def safety_check(code):
    """Returns a list of problems (empty = OK)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []  # Gate 1 reports syntax errors
    probs = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            probs += [f"import of `{a.name}`" for a in n.names
                      if a.name.split(".")[0] not in _ALLOWED_IMPORT_ROOTS]
        elif isinstance(n, ast.ImportFrom):
            if (n.module or "").split(".")[0] not in _ALLOWED_IMPORT_ROOTS or n.level:
                probs.append(f"import from `{n.module}`")
            probs += [f"import of `{a.name}`" for a in n.names if a.name in _BLOCKED_NAMES]
        elif isinstance(n, ast.Name) and (n.id in _BLOCKED_NAMES or n.id.startswith("__")):
            probs.append(f"name `{n.id}`")
        elif isinstance(n, ast.Attribute) and (n.attr in _BLOCKED_NAMES or n.attr.startswith("__")):
            probs.append(f"attribute `.{n.attr}`")
        elif (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "getattr"
              and not (len(n.args) >= 2 and isinstance(n.args[1], ast.Constant)
                       and isinstance(n.args[1].value, str) and not n.args[1].value.startswith("_"))):
            probs.append("`getattr` with a non-literal or private attribute name")
    return sorted(set(probs))


# ----------------------------------------------------------------- Keras checkout
_SETUP_LOCK = threading.Lock()
_RUN_LOCK = threading.Lock()
_STATE = {"ready": False, "error": None, "busy": False, "message": "Keras checkout not prepared yet."}
_PRISTINE = {}


def _git(*args, cwd=None, timeout=900, strip=True):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    out = subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True,
                         timeout=timeout, check=True).stdout
    return out.strip() if strip else out


def _head(repo):
    try:
        return _git("rev-parse", "HEAD", cwd=repo, timeout=60)
    except Exception:
        return None


def _clone_pinned(dest):
    tmp = dest.with_name(dest.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    try:
        _git("clone", "--filter=blob:none", "--no-checkout", "--quiet", KERAS_REPO_URL, str(tmp))
        _git("-c", "advice.detachedHead=false", "checkout", "--quiet", "--detach", KERAS_COMMIT, cwd=tmp)
    except subprocess.CalledProcessError as e:  # very old git / server without filter support
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        _STATE["message"] = f"Blobless clone failed ({e.stderr.strip()[-200:]}); trying shallow fetch."
        _git("init", "--quiet", cwd=tmp)
        _git("remote", "add", "origin", KERAS_REPO_URL, cwd=tmp)
        _git("fetch", "--quiet", "--depth", "1", "origin", KERAS_COMMIT, cwd=tmp)
        _git("-c", "advice.detachedHead=false", "checkout", "--quiet", "--detach", "FETCH_HEAD", cwd=tmp)
    tmp.rename(dest)


def _pristine(module):
    if module not in _PRISTINE:
        _PRISTINE[module] = _git("show", f"{KERAS_COMMIT}:keras/src/ops/{module}.py",
                                 cwd=KERAS_DIR, timeout=120, strip=False)
    return _PRISTINE[module]


def _drop_pyc(module):
    for p in (KERAS_DIR / "keras/src/ops/__pycache__").glob(f"{module}.*.pyc"):
        with contextlib.suppress(OSError):
            p.unlink()


def _restore(module):
    path = KERAS_DIR / f"keras/src/ops/{module}.py"
    src = _pristine(module)
    if path.read_text(encoding="utf-8") != src:
        path.write_text(src, encoding="utf-8")
    _drop_pyc(module)


def ensure_keras():
    """Clone Keras at KERAS_COMMIT (once) and reset the op modules. Returns the repo path."""
    with _SETUP_LOCK:
        if _STATE["ready"]:
            return KERAS_DIR
        t0 = time.time()
        _STATE["busy"] = True
        try:
            if not (KERAS_DIR / "keras/src/ops/numpy.py").exists():
                if KERAS_DIR.exists() and any(KERAS_DIR.iterdir()):
                    raise RuntimeError(f"{KERAS_DIR} exists but is not a Keras checkout.")
                if KERAS_DIR.exists():
                    KERAS_DIR.rmdir()
                _STATE["message"] = f"Cloning Keras @ {KERAS_COMMIT[:9]} (blobless)..."
                _clone_pinned(KERAS_DIR)
            head = _head(KERAS_DIR)
            if head != KERAS_COMMIT:
                raise RuntimeError(f"{KERAS_DIR} is at {head}, expected pinned {KERAS_COMMIT}; "
                                   "point KOPS_KERAS_DIR elsewhere.")
            with _RUN_LOCK, _file_lock():
                for m in MODULES:
                    _restore(m)  # undo leftovers of a crashed run
            _STATE.update(ready=True, error=None,
                          message=f"Keras checkout ready @ {KERAS_COMMIT[:9]} ({time.time() - t0:.0f}s setup).")
        except Exception as e:  # noqa: BLE001
            _STATE.update(error=f"{type(e).__name__}: {getattr(e, 'stderr', '') or e}",
                          message="Keras checkout failed; see error.")
            raise
        finally:
            _STATE["busy"] = False
    return KERAS_DIR


def ensure_keras_background():
    def _run():
        with contextlib.suppress(Exception):
            ensure_keras()
    threading.Thread(target=_run, daemon=True, name="keras-setup").start()


def setup_status():
    return dict(_STATE, keras_dir=str(KERAS_DIR), commit=KERAS_COMMIT)


@contextlib.contextmanager
def _file_lock():
    """Cross-process guard on the checkout (threads are serialized by _RUN_LOCK)."""
    with open(LOCK_FILE, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


# ----------------------------------------------------------------- verification
def resolve_op(op, module, code):
    """Returns (op, module, task_or_None, note)."""
    op = (op or "").strip().lstrip("_")
    module = None if (module or "").strip() in ("", "auto") else module.strip()
    if op and op != CUSTOM and op in TASKS_BY_OP:
        t = TASKS_BY_OP[op]
        return t["op"], t["module"], t, None
    note = None
    if not op or op == CUSTOM:
        op = infer_op_from_code(code)
        note = f"op inferred from code: `{op}`" if op else None
    if not op:
        return None, None, None, "Could not find a top-level `def _<op>(...)` in the code."
    if op in TASKS_BY_OP and not module:
        t = TASKS_BY_OP[op]
        return op, t["module"], t, note
    if not module:
        module = infer_module(op)
        if module:
            note = (note + "; " if note else "") + f"module inferred from tests: `{module}`"
    return op, module, TASKS_BY_OP.get(op), note


def has_verifier_spec(op):
    """True if the frozen verifier has a spec for this op (the 53 eval Keras ops)."""
    try:
        import verifier_specs
        return op in verifier_specs.SPECS
    except Exception:  # noqa: BLE001
        return False


def run_verifier(op, module, code, remove_names=()):
    """Run the frozen verifier's Gates 2-5 on VERIFIER_BACKENDS against the pristine pinned checkout.

    Returns {"accepted": bool|None, "backends": {b: {...}}, "error": str|None}. Caller holds the run locks,
    so no spliced module is on disk while it runs (op_verifier.assert_clean checks this)."""
    import op_verifier as ov
    job = {"attempt": "space", "op": op, "module": module, "code": code, "remove_names": list(remove_names or [])}
    try:
        per = ov.run_workers([job], KERAS_DIR, VERIFIER_BACKENDS, sys.executable, VERIFIER_TIMEOUT).get("space", {})
    except (Exception, SystemExit) as e:  # noqa: BLE001  (assert_clean raises SystemExit)
        return {"accepted": None, "backends": {}, "error": f"{type(e).__name__}: {str(e)[:400]}"}
    ok = len(per) == len(VERIFIER_BACKENDS) and all(x["passed"] for x in per.values())
    return {"accepted": ok, "backends": per, "error": None}


def _finalize(res, t0):
    res["timing"]["total_s"] = round(time.time() - t0, 2)
    res["done"] = True
    return res


def verify_iter(answer, op=None, module=None, backends=BACKENDS, timeout=TEST_TIMEOUT,
                run_tests_if_lint_fails=True, run_tests_if_passthrough=True):
    """Generator: yields the (growing) result dict after each stage; the last one is final.

    Mirrors keras_test_grader.cmd_grade: tests run even if Gate 1 fails (unless the
    code does not parse / has no `_<op>`), and a strict pass needs Gate 1 AND all tests.
    Check 1b (native passthrough) runs after Gate 1; a flagged helper is never a plain
    PASS (`passed` False, category `native_passthrough` if it passes the tests).
    """
    t0 = time.time()
    answer = answer or ""
    res = {"op": None, "module": None, "keras_commit": KERAS_COMMIT, "backends_requested": list(backends),
           "stage": "lint", "done": False, "passed": False, "passed_strict": False, "genuine": False,
           "category": None, "notes": [], "backends": {}, "timing": {}}
    if not answer.strip():
        res.update(category="empty_input", stage="done")
        res["notes"].append("Paste a helper or a full model answer first.")
        yield _finalize(res, t0)
        return
    if len(answer) > MAX_ANSWER_CHARS:
        res.update(category="input_too_long", stage="done")
        res["notes"].append(f"Input longer than {MAX_ANSWER_CHARS} characters.")
        yield _finalize(res, t0)
        return

    code, spec = extract_code_and_spec(answer)
    res["has_spec"] = spec is not None
    op, module, task, note = resolve_op(op, module, code)
    if note:
        res["notes"].append(note)
    res.update(op=op, module=module, split=(task or {}).get("split", "custom"))
    if not op:
        res.update(category="missing_helper", stage="done")
        yield _finalize(res, t0)
        return

    # Gate 1
    t = time.time()
    g1 = run_gate1_lint(code, op)
    res["gate1"] = {"passed": g1.passed, "category": g1.category, "details": g1.details}
    res["timing"]["gate1_s"] = round(time.time() - t, 3)
    passthrough = sorted(set(native_passthrough(code, op)))
    res["native_passthrough"] = passthrough
    unsafe = safety_check(code)
    if unsafe:
        res["safety"] = unsafe
    if module not in MODULES:
        res.update(category="unknown_module", stage="done")
        res["notes"].append(f"Module must be one of {MODULES}; got {module!r}.")
        yield _finalize(res, t0)
        return
    sel = tests_for(op, module)
    res["n_tests"] = len(sel)
    res["stage"] = "tests"
    yield res

    # Splice (pure string op on the pristine module source)
    if g1.category == "syntax_error":
        res.update(category="syntax_error", stage="done")
        yield _finalize(res, t0)
        return
    if unsafe:
        res.update(category="blocked_unsafe_code", stage="done")
        res["notes"].append("Not executed: the Space only runs helpers that use backend.ops / "
                            "Keras / math names (see 'safety').")
        yield _finalize(res, t0)
        return
    if not g1.passed and not run_tests_if_lint_fails:
        res.update(category=g1.category, stage="done")
        res["notes"].append("Keras tests skipped because Gate 1 failed.")
        yield _finalize(res, t0)
        return
    if passthrough and not run_tests_if_passthrough:
        res.update(category="native_passthrough", stage="done")
        res["notes"].append("Keras tests skipped because the fallback calls the native op (check 1b).")
        yield _finalize(res, t0)
        return
    if not sel:
        res.update(category="no_tests", stage="done")
        res["notes"].append(f"No `test_{op}` ids in `{module}_test.py` at the pinned commit; "
                            "nothing to run.")
        yield _finalize(res, t0)
        return

    t = time.time()
    try:
        ensure_keras()
    except Exception as e:  # noqa: BLE001
        res.update(category="setup_error", stage="done", error=str(e)[:500])
        yield _finalize(res, t0)
        return
    res["timing"]["setup_s"] = round(time.time() - t, 2)
    try:
        new_src, notes = ktg.splice(_pristine(module), op, module, code,
                                    (task or {}).get("remove_names", []))
        res["splice_notes"] = notes
    except SyntaxError as e:
        res.update(category="syntax_error", stage="done", error=str(e)[:200])
        yield _finalize(res, t0)
        return
    if f"_{op}" not in ktg._all_top_names(code):
        res.update(category="missing_helper", stage="done")
        yield _finalize(res, t0)
        return

    mod_path = KERAS_DIR / f"keras/src/ops/{module}.py"
    for b in backends:
        res["stage"] = f"running:{b}"
        yield res
        t = time.time()
        with _RUN_LOCK, _file_lock():  # one spliced module at a time
            try:
                mod_path.write_text(new_src, encoding="utf-8")
                _drop_pyc(module)
                raw = ktg.run_pytest(str(KERAS_DIR), sel, b, timeout=timeout)
            finally:
                _restore(module)
        s = ktg.summarize(raw)
        s["seconds"] = round(time.time() - t, 1)
        if "__run__" in raw and raw["__run__"][0] == "timeout":
            s["timed_out"] = True
        res["backends"][b] = s
        res["timing"][f"{b}_s"] = s["seconds"]
        yield res

    ok_tests = bool(res["backends"]) and all(
        not s["failed"] and not s["run_error"] and s["passed"] > 0 for s in res["backends"].values())

    # Check 3: the test-blind verifier (only for ops it has a spec for, and only if Gate 1 passed)
    if not has_verifier_spec(op):
        res["verifier"] = {"available": False, "reason": "no verifier spec for this op (specs cover the 53 eval ops)"}
    elif not g1.passed:
        res["verifier"] = {"available": False, "reason": "skipped: Gate 1 failed"}
    else:
        res["stage"] = "verifier"
        yield res
        t = time.time()
        with _RUN_LOCK, _file_lock():  # nothing spliced on disk while the verifier imports Keras
            v = run_verifier(op, module, code, (task or {}).get("remove_names", []))
        res["verifier"] = dict(v, available=True)
        res["timing"]["verifier_s"] = round(time.time() - t, 1)

    res["passed_tests"] = ok_tests
    res["passed_strict"] = ok_tests and g1.passed
    res["genuine"] = res["passed_strict"] and not passthrough
    vr = res["verifier"]
    res["verifier_ok"] = (not vr["available"]) or vr.get("accepted") is True
    res["passed"] = res["genuine"] and res["verifier_ok"]
    if res["passed"]:
        res["category"] = "ok"
    elif res["genuine"]:
        res["category"] = "verifier_rejects" if vr.get("accepted") is False else "verifier_error"
    elif not ok_tests:
        res["category"] = ("import_error" if any(s["run_error"] for s in res["backends"].values())
                           else "test_failure")
    elif not g1.passed:
        res["category"] = g1.category
    else:
        res["category"] = "native_passthrough"
    res["stage"] = "done"
    yield _finalize(res, t0)


def verify(answer, op=None, module=None, backends=BACKENDS, timeout=TEST_TIMEOUT,
           run_tests_if_lint_fails=True, run_tests_if_passthrough=True):
    """Blocking version of verify_iter; returns the final result dict."""
    res = None
    for res in verify_iter(answer, op, module, backends, timeout, run_tests_if_lint_fails,
                           run_tests_if_passthrough):
        pass
    return res


def verdict_label(res):
    """'PASS', 'Passes tests, not genuine' or 'FAIL (<category>)' for a final result."""
    if res.get("passed"):
        return "PASS"
    if res.get("passed_strict") and res.get("native_passthrough"):
        return "Passes tests, not genuine"
    if res.get("category") == "verifier_rejects":
        return "Passes Keras's tests, but the verifier rejects it"
    return f"FAIL ({res.get('category')})"


# ----------------------------------------------------------------- rendering (Markdown)
def _fence(text, limit=900):
    text = (text or "").strip()
    if len(text) > limit:
        text = text[:limit] + " ..."
    return "```text\n" + text.replace("```", "'''") + "\n```"


def _short_id(nid):
    return nid.split("::", 1)[-1] if "::" in nid else nid


def render_report(res, max_failures=4):
    if res is None:
        return ""
    lines = []
    stage = res.get("stage", "")
    if res.get("done"):
        lines.append(f"## {verdict_label(res)}")
        if res.get("passed_strict") and res.get("native_passthrough"):
            lines.append("Gate 1 and every selected Keras test pass, but check 1b flags the fallback: "
                         "**not a genuine fallback** (category `native_passthrough`).")
        if res.get("category") == "verifier_rejects":
            lines.append("Gate 1, check 1b and every selected Keras test pass, but the test-blind verifier finds "
                         "values or dtypes that differ from the native op (check 3). **Keras's tests missed it.**")
    else:
        what = stage.split(":", 1)[1] + " tests" if stage.startswith("running:") else stage
        lines.append(f"## Running... ({what})")
    if res.get("op"):
        lines.append(f"**Op** `_{res['op']}` in `keras/src/ops/{res.get('module')}.py` · "
                     f"split `{res.get('split')}` · Keras `{res['keras_commit'][:9]}` · "
                     f"agnostic path forced on")
    for n in res.get("notes", []):
        lines.append(f"> {n}")

    g1 = res.get("gate1")
    if g1:
        lines.append(f"\n### Gate 1 (contract lint): {'pass' if g1['passed'] else 'FAIL'}"
                     + ("" if g1["passed"] else f" — `{g1['category']}`"))
        lines += [f"- {d}" for d in g1["details"]]
        if res.get("has_spec") is not None:
            lines.append(f"- `<spec>` block: {'present' if res['has_spec'] else 'absent'}")
    if res.get("native_passthrough") is not None:
        calls = res["native_passthrough"]
        lines.append(f"\n### Check 1b (native passthrough): {'FLAGGED' if calls else 'pass'}")
        if calls:
            lines.append(f"- **{passthrough_message(calls)}**")
        else:
            lines.append(f"- the fallback path does not call `backend.ops.*.{res['op']}` itself")
    if res.get("safety"):
        lines.append("\n### Not executed (Space safety filter)")
        lines += [f"- {p}" for p in res["safety"]]
    if res.get("error"):
        lines.append("\n**Error**\n" + _fence(res["error"]))

    if res.get("n_tests") is not None and (res.get("backends") or stage.startswith("running")):
        lines.append(f"\n### Keras tests ({res['n_tests']} selected `test_{res['op']}*` ids)")
        if res.get("splice_notes"):
            lines.append(f"splice: `{', '.join(res['splice_notes'])}`")
        lines.append("\n| backend | passed | failed | skipped | time |\n|---|---|---|---|---|")
        for b in res.get("backends_requested", []):
            s = res["backends"].get(b)
            if s is None:
                lines.append(f"| {b} | ... | | | |")
                continue
            flag = " (run error)" if s["run_error"] else ""
            flag = " (TIMEOUT)" if s.get("timed_out") else flag
            lines.append(f"| {b}{flag} | {s['passed']} | {s['failed']} | {s['skipped']} | {s['seconds']} s |")
        for b, s in res["backends"].items():
            if s["failures"]:
                lines.append(f"\n**First failures on {b}:**")
                for nid, msg in s["failures"][:max_failures]:
                    lines.append(f"- `{_short_id(nid)}`\n" + _fence(msg, 600))
    vr = res.get("verifier")
    if vr is not None or stage == "verifier":
        head = "running..." if vr is None else (
            "not run" if not vr.get("available") else
            {True: "accepted", False: "REJECTED", None: "error"}[vr.get("accepted")])
        lines.append(f"\n### Check 3 (test-blind verifier, {' + '.join(VERIFIER_BACKENDS)}): {head}")
        lines.append("- Compares the helper with each backend's native op on its own inputs (values, dtypes; "
                     "gradients and JIT on jax). It never reads Keras's tests.")
        if vr is not None and not vr.get("available"):
            lines.append(f"- {vr.get('reason')}")
        if vr is not None and vr.get("accepted") and res.get("native_passthrough"):
            lines.append("- Its values match because it calls the native op. Check 3 only compares values and dtypes; "
                         "check 1b is the check that catches a passthrough (in the project's verifier it is part of "
                         "Gate 1).")
        if vr is not None and vr.get("error"):
            lines.append("- error:\n" + _fence(vr["error"], 500))
        for b, x in (vr or {}).get("backends", {}).items():
            if not x["passed"]:
                lines.append(f"- **{b}:** " + ", ".join(f"`{g}`" for g in x["failed_gates"]))
                lines += ["  - " + d.replace("`", "'")[:220] for d in x["details"][:3]]
    if res.get("done") and res.get("timing"):
        lines.append("\n<sub>timing: " + ", ".join(f"{k}={v}" for k, v in res["timing"].items()) + "</sub>")
    return "\n".join(lines)


def render_recorded_verifier(v):
    """One Markdown line for a recorded verifier verdict (data/verifier_retro_*.jsonl; 4 backends)."""
    if not v:
        return ""
    if v.get("verified"):
        return "\n- Test-blind verifier (recorded, 4 backends): **accepted**"
    det = ""
    for b, x in (v.get("backends") or {}).items():
        if not x.get("passed"):
            det = f" on {b}: " + ", ".join(f"`{g}`" for g in x.get("failed_gates", []))
            if x.get("details"):
                det += f" ({x['details'][0].replace('`', chr(39))[:160]})"
            break
    if not det and v.get("gate1") and not v["gate1"].get("passed"):
        det = f": Gate 1 `{v['gate1'].get('category')}`"
    return f"\n- Test-blind verifier (recorded, 4 backends): **rejected**{det}"


def render_recorded_grade(rec, passthrough=None):
    """Markdown for a grade recorded by keras_test_grader.py (Examples tab).

    `passthrough`: native-op calls in the fallback, from data/passthrough_audit.json
    (None = not audited). A recorded pass with such calls is "passes tests, not genuine".
    """
    if not rec:
        return "_No recorded grade for this answer._"
    ok = rec.get("passed")
    if ok and passthrough:
        head = "passes tests, **not genuine** (`native_passthrough`)"
    elif ok:
        head = "PASS" + (", genuine" if passthrough is not None else "")
    else:
        head = f"FAIL (`{rec.get('category')}`)"
    lines = [f"### Recorded grade: {head}"]
    g1 = rec.get("gate1") or {}
    if g1:
        lines.append(f"- Gate 1: {'pass' if g1.get('passed') else 'FAIL `' + str(g1.get('category')) + '`'}"
                     + "".join(f"\n  - {d}" for d in g1.get("details", [])[:3]))
    if passthrough is not None:
        lines.append("- Check 1b (native passthrough): "
                     + (f"FLAGGED. {passthrough_message(passthrough)}" if passthrough
                        else "pass (the fallback does its own computation)"))
    if rec.get("error"):
        lines.append(f"- error: `{rec['error'][:200]}`")
    bks = rec.get("backends") or {}
    if bks:
        lines.append(f"- Keras tests ({rec.get('n_tests', '?')} ids), recorded on: "
                     + ", ".join(f"**{b}** {s['passed']}/{s['passed'] + s['failed']}"
                                 + (" (run error)" if s.get("run_error") else "") for b, s in bks.items()))
        if rec.get("skipped_backends"):
            lines.append("- not run (the grader stops an op at its first failing backend): "
                         + ", ".join(rec["skipped_backends"]))
        if "tf_reference_test_passed" in rec:
            lines.append("- TF-referenced image test (strict grade, run with TensorFlow): "
                         + ("pass" if rec["tf_reference_test_passed"] else "FAIL"))
        for b, s in bks.items():
            if s.get("failures"):
                nid, msg = s["failures"][0]
                lines.append(f"\nFirst failure on {b}: `{_short_id(nid)}`\n" + _fence(msg, 500))
                break
    return "\n".join(lines)


# ----------------------------------------------------------------- examples
def _load_audit():
    """{audit model name: (passing_but_passthrough set, {task_id: [native calls]})}."""
    if not PASSTHROUGH_AUDIT.exists():
        return {}
    audit = json.loads(PASSTHROUGH_AUDIT.read_text(encoding="utf-8"))
    return {name: (set(m.get("passing_but_passthrough", [])), m.get("all_passthrough", {}))
            for name, m in audit.items()}


def load_examples():
    """{source: {op: [example, ...]}} for each key of SOURCES ('base', 'r3').

    Each example carries the recorded grade, `passthrough` (native-op calls in the
    fallback per data/passthrough_audit.json, None if that model is not in the audit)
    and `genuine` (recorded pass and not in the audit's passing_but_passthrough).
    """
    audit = _load_audit()
    out = {}
    for key, (label, audit_name, comp_files, res_files) in SOURCES.items():
        out[key] = {}
        grades = {(r["task_id"], str(r.get("sample_id", 0))): r for p in res_files for r in _read_jsonl(p)}
        flagged_pass, calls = audit.get(audit_name, (None, None))
        vrec = {(r["task_id"], str(r.get("sample_id", 0))): r for r in _read_jsonl(VERIFIER_RETRO[key])} \
            if VERIFIER_RETRO.get(key) and VERIFIER_RETRO[key].exists() else {}
        for p in comp_files:
            for c in _read_jsonl(p):
                t = TASKS_BY_ID.get(c["task_id"])
                if not t:
                    continue
                g = grades.get((c["task_id"], str(c.get("sample_id", 0))))
                passed = bool((g or {}).get("passed"))
                out[key].setdefault(t["op"], []).append({
                    "task_id": c["task_id"], "sample_id": str(c.get("sample_id", 0)), "op": t["op"],
                    "raw_output": c["raw_output"], "model": c.get("model", "?"), "source": label,
                    "grade": g,
                    "passthrough": None if calls is None else calls.get(c["task_id"], []),
                    "genuine": None if flagged_pass is None else passed and c["task_id"] not in flagged_pass,
                    "verifier": vrec.get((c["task_id"], str(c.get("sample_id", 0))))})
    return out


def example_counts(examples, key):
    """(strict passes, genuine passes, ops) over the first sample of each op."""
    exs = [L[0] for L in examples.get(key, {}).values() if L]
    strict = sum(bool((e.get("grade") or {}).get("passed")) for e in exs)
    genuine = sum(bool(e.get("genuine")) for e in exs)
    return strict, genuine, len(exs)


def examples_table(examples):
    """Rows for the overview table: op, module, split, then one grade cell per source."""
    def cell(ex_list):
        if not ex_list:
            return "—"
        e = ex_list[0]
        g = e.get("grade") or {}
        if not g:
            return "ungraded"
        bks = g.get("backends") or {}
        tests = " ".join(f"{b}:{s['passed']}/{s['passed'] + s['failed']}" for b, s in bks.items()
                         if b in ("numpy", "jax"))
        if g.get("passed"):
            if e.get("genuine") is False:
                return "pass tests · NOT genuine (calls native op)"
            return "PASS" + (" · genuine" if e.get("genuine") else "")
        return f"fail · {g.get('category')}" + (f" · {tests}" if tests else "")
    def vcell(ex_list):
        v = (ex_list or [{}])[0].get("verifier")
        if not v:
            return "—"
        return "accepted" if v.get("verified") else f"rejected · {v.get('category')}"
    return [[t["op"], t["module"], t.get("split", "")]
            + [cell(examples.get(k, {}).get(t["op"])) for k in SOURCES]
            + [vcell(examples.get("r3", {}).get(t["op"]))] for t in TASKS]


# ----------------------------------------------------------------- CLI
def _cmd_verify(a):
    answer = Path(a.file).read_text(encoding="utf-8") if a.file else sys.stdin.read()
    res = verify(answer, a.op, a.module, a.backends.split(","), a.timeout,
                 run_tests_if_passthrough=not a.skip_tests_if_passthrough)
    print(render_report(res))
    return 0 if res["passed"] else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--op", default=None)
    v.add_argument("--module", default=None)
    v.add_argument("--file", default=None, help="answer file (default: stdin)")
    v.add_argument("--backends", default=",".join(BACKENDS))
    v.add_argument("--timeout", type=int, default=TEST_TIMEOUT)
    v.add_argument("--skip-tests-if-passthrough", action="store_true",
                   help="do not run Keras's tests when check 1b flags a native passthrough")
    a = p.parse_args()
    return {"verify": _cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
