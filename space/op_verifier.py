"""verified@8 verifier for real Keras ops (SELECTION_PROTOCOL_ADDENDUM_2.md, section 5).

The verifier never runs or reads Keras's unit tests. For each candidate `_<op>` helper it:
  Gate 1  lints the code (op_gate_checks.run_gate1_lint), rejects a fallback path that just calls
          the native op it is meant to replace, and checks the helper splices into the module;
  then, on each backend (numpy, jax, mlx, openvino), splices the helper into an in-memory copy of
  keras/src/ops/<module>.py (same splice as keras_test_grader.py), forces the backend-agnostic
  path on, and compares the public op against the backend's own native op (agnostic path off)
  on the inputs in verifier_specs.py:
  Gate 2  forward values and shapes, plus the native dispatch with the agnostic path off,
  Gate 4  output dtypes (dtype cases, plus every forward case),
  Gate 5  jax only: jax.jit of the candidate matches the native op (cases where the native jits),
  Gate 3  jax only: no non-finite gradient where the native op's gradient is finite.
If a backend has no native op (NotImplementedError), the NumPy backend's native result for the
same input is the reference. If the native op exists but rejects an input, the candidate may
reject it too; if it returns a value, the value must match the NumPy backend's result.

  python op_verifier.py verify --tasks ../data/tasks_eval_v2.jsonl --completions C.jsonl \
      --repo ../verify_wt --out ../runs/verifier_<tag>.jsonl
  python op_verifier.py selfcheck --tasks ../data/tasks_eval_v2.jsonl --repo ../verify_wt --out ../runs/verifier_selfcheck.json
  python op_verifier.py select --verifier ../runs/verifier_<tag>.jsonl --completions C.jsonl \
      --out ../runs/completions_<tag>_selected.jsonl
"""
import argparse
import ast
import collections
import json
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
BACKENDS = ("numpy", "jax", "mlx", "openvino")
GATE_ORDER = ("gate2_forward", "gate4_dtype", "gate5_jit", "gate3_autodiff")


# =========================================================================== Gate 1 (parent)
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


def gate1(task, raw, repo):
    from keras_test_grader import _all_top_names, splice
    from op_gate_checks import extract_code_and_spec, run_gate1_lint
    op, module = task["op"], task["module"]
    code, _ = extract_code_and_spec(raw)
    g = run_gate1_lint(code, op)
    details = list(g.details[:3])
    ok, cat = g.passed, g.category
    if ok and f"_{op}" not in _all_top_names(code):
        ok, cat, details = False, "missing_helper", [f"no top-level `_{op}`"]
    if ok:
        hits = native_passthrough(code, op)
        if hits:
            ok, cat, details = False, "native_passthrough", [f"fallback path calls the native op: {sorted(set(hits))}"]
    if ok:
        src = (Path(repo) / f"keras/src/ops/{module}.py").read_text()
        try:
            splice(src, op, module, code, _remove_names(task))
        except SyntaxError as e:
            ok, cat, details = False, "splice_syntax_error", [str(e)[:200]]
    return ok, cat, details, code


def _remove_names(task):
    rn = task.get("remove_names") or []
    if isinstance(rn, str):
        rn = json.loads(rn.replace("'", '"')) if rn.strip() else []
    return rn


# =========================================================================== worker (one backend)
def worker(a):
    import signal
    import types
    import warnings

    import numpy as np
    warnings.filterwarnings("ignore")
    from keras.src import backend
    from keras.src.backend import config
    from keras.src.backend.common import standardize_dtype
    import importlib
    from keras_test_grader import splice
    from verifier_specs import get_spec

    bname = backend.backend()
    jobs = json.load(open(a.jobs))
    numpy_ref = pickle.load(open(a.ref, "rb")) if a.ref and Path(a.ref).exists() else {}
    ops = sorted({(j["op"], j["module"]) for j in jobs})

    def conv(v):
        if isinstance(v, np.ndarray):
            return backend.ops.convert_to_tensor(v) if v.dtype != object else v
        if isinstance(v, list) and v and all(isinstance(e, np.ndarray) for e in v):
            return [backend.ops.convert_to_tensor(e) for e in v]
        return v

    def to_bf16(v):
        if isinstance(v, np.ndarray) and v.dtype == np.float32:
            return backend.ops.cast(backend.ops.convert_to_tensor(v), "bfloat16")
        if isinstance(v, list):
            return [to_bf16(e) for e in v]
        return conv(v)

    def call(fn, args, kwargs, agnostic, bf16=False):
        f = to_bf16 if bf16 else conv
        config._set_use_backend_agnostic_ops(agnostic)
        try:
            return fn(*[f(x) for x in args], **{k: f(v) for k, v in kwargs.items()})
        finally:
            config._set_use_backend_agnostic_ops(False)

    def to_np(out):
        if isinstance(out, (tuple, list)):
            return [to_np(o) for o in out]
        try:
            return np.asarray(backend.ops.convert_to_numpy(out))
        except Exception:
            return np.asarray(out)

    def dtype_of(out):
        if isinstance(out, (tuple, list)):
            return [dtype_of(o) for o in out]
        dt = getattr(out, "dtype", None)
        return standardize_dtype(dt) if dt is not None else type(out).__name__

    def compare(exp, act, spec):
        if isinstance(exp, list) or isinstance(act, list):
            if not (isinstance(exp, list) and isinstance(act, list)) or len(exp) != len(act):
                return f"structure differs: {type(exp).__name__}[{len(exp) if isinstance(exp, list) else '-'}] vs " \
                       f"{type(act).__name__}[{len(act) if isinstance(act, list) else '-'}]"
            for k, (e, c) in enumerate(zip(exp, act)):
                m = compare(e, c, spec)
                if m:
                    return f"output {k}: {m}"
            return None
        if exp.shape != act.shape:
            return f"shape {act.shape} vs native {exp.shape}"
        if spec["compare"] == "shape_dtype" or exp.size == 0:
            return None
        if exp.dtype.kind in "iub" and act.dtype.kind in "iub":
            return None if np.array_equal(exp.astype(np.int64), act.astype(np.int64)) else \
                f"values differ at {int(np.sum(exp.astype(np.int64) != act.astype(np.int64)))} positions"
        e, c = exp.astype(np.float64), act.astype(np.float64)
        if np.allclose(c, e, rtol=spec["rtol"], atol=spec["atol"], equal_nan=True):
            return None
        with np.errstate(all="ignore"):
            d = np.abs(c - e)
        bad = ~np.isclose(c, e, rtol=spec["rtol"], atol=spec["atol"], equal_nan=True)
        return f"values differ at {int(bad.sum())} positions (max abs diff {np.nanmax(np.where(bad, d, 0)):.3e})"

    # ---- references: the original module's public op with the agnostic path off = native op
    refs = {}
    for op, module in ops:
        kmod = importlib.import_module(f"keras.src.ops.{module}")
        spec = get_spec(op)
        r = {"f": {}, "d": {}}
        for kind, cases in (("f", spec["cases"]), ("d", spec["dtype_cases"])):
            for label, args, kwargs in cases:
                with np.errstate(all="ignore"):
                    try:
                        out = call(getattr(kmod, op), args, kwargs, agnostic=False)
                        r[kind][label] = ("native", to_np(out), dtype_of(out))
                    except Exception as e:  # native op missing/unsupported for this input
                        if os.environ.get("OPV_DEBUG"):
                            import traceback
                            traceback.print_exc()
                        # NotImplementedError = the backend has no native op at all: the candidate must
                        # work and match the NumPy backend. Any other error = this backend's native op
                        # rejects this input: the candidate may raise too, but a value must match NumPy.
                        fb = numpy_ref.get(op, {}).get(kind, {}).get(label)
                        src = "numpy_ref" if isinstance(e, NotImplementedError) else "numpy_ref_lenient"
                        r[kind][label] = ((src,) + fb[1:]) if fb and fb[0] == "native" else ("none", repr(e)[:200], None)
            if bname == "jax" and kind == "d":
                for label, args, kwargs in cases:
                    if label in ("float32", "float32+float32"):
                        try:
                            out = call(getattr(kmod, op), args, kwargs, agnostic=False, bf16=True)
                            r["d"]["bfloat16"] = ("native", to_np(out), dtype_of(out))
                        except Exception as e:
                            r["d"]["bfloat16"] = ("none", repr(e)[:200], None)
        refs[op] = r
    if a.save_ref:
        with open(a.save_ref, "wb") as fh:
            pickle.dump(refs, fh)

    # ---- candidates
    module_src = {}

    class Timeout(Exception):
        pass

    def on_alarm(*_):
        raise Timeout()
    signal.signal(signal.SIGALRM, on_alarm)

    results = []
    for job in jobs:
        op, module = job["op"], job["module"]
        spec = get_spec(op)
        ref = refs[op]
        kmod = importlib.import_module(f"keras.src.ops.{module}")
        gates = {g: [] for g in GATE_ORDER}
        dt_mm = []  # [label, candidate dtype, reference dtype]; judged in the parent (see finalize)
        no_ref = []  # forward cases with no reference (native and NumPy reference both raised)
        notes = collections.Counter()
        try:
            signal.alarm(a.timeout)
            if job.get("selfcheck"):
                cand_fn = getattr(kmod, op)
                agn = False
            else:
                if module not in module_src:
                    module_src[module] = (Path(a.repo) / f"keras/src/ops/{module}.py").read_text()
                new_src, _ = splice(module_src[module], op, module, job["code"], job.get("remove_names", []))
                m = types.ModuleType(f"keras.src.ops.{module}")
                m.__package__ = "keras.src.ops"
                exec(compile(new_src, f"<candidate {op}>", "exec"), m.__dict__)
                cand_fn = getattr(m, op)
                agn = True
            # Gate 2 forward + forward dtypes (Gate 4)
            for label, args, kwargs in spec["cases"]:
                src, exp, exp_dt = ref["f"][label]
                if src == "none":
                    notes["no_reference"] += 1
                    if len(no_ref) < 3:
                        no_ref.append(f"{label}: {exp}")
                    continue
                notes[f"ref_{src}"] += 1
                with np.errstate(all="ignore"):
                    try:
                        out = call(cand_fn, args, kwargs, agnostic=agn)
                        act, act_dt = to_np(out), dtype_of(out)
                    except Timeout:
                        raise
                    except Exception as e:
                        if src == "numpy_ref_lenient":
                            notes["raised_like_native"] += 1
                            continue
                        gates["gate2_forward"].append(f"[{bname}] {label}: raised {type(e).__name__}: {str(e)[:160]}")
                        continue
                msg = compare(exp, act, spec)
                if msg:
                    gates["gate2_forward"].append(f"[{bname}] {label}: {msg}")
                if act_dt != exp_dt:
                    dt_mm.append([f"f:{label}", act_dt, exp_dt])
            # Gate 2, dispatch: with the agnostic path OFF the candidate must still return the native
            # result (a broken native dispatch is invisible to tests that force the agnostic path)
            if agn:
                for label, args, kwargs in spec["cases"][:1]:
                    src, exp, _ = ref["f"][label]
                    if src != "native":
                        continue
                    with np.errstate(all="ignore"):
                        try:
                            msg = compare(exp, to_np(call(cand_fn, args, kwargs, agnostic=False)), spec)
                        except Timeout:
                            raise
                        except Exception as e:
                            msg = f"raised {type(e).__name__}: {str(e)[:160]}"
                    if msg:
                        gates["gate2_forward"].append(f"[{bname}] native dispatch (agnostic off) {label}: {msg}")
            # Gate 4 dtype cases
            dcases = list(spec["dtype_cases"])
            if bname == "jax" and "bfloat16" in ref["d"]:
                base = next(c for c in dcases if c[0] in ("float32", "float32+float32"))
                dcases.append(("bfloat16",) + base[1:])
            for label, args, kwargs in dcases:
                src, _, exp_dt = ref["d"][label]
                if src == "none":
                    notes["no_reference"] += 1
                    continue
                with np.errstate(all="ignore"):
                    try:
                        out = call(cand_fn, args, kwargs, agnostic=agn, bf16=(label == "bfloat16"))
                        act_dt = dtype_of(out)
                    except Timeout:
                        raise
                    except Exception as e:
                        if src == "numpy_ref_lenient":
                            notes["raised_like_native"] += 1
                            continue
                        gates["gate4_dtype"].append(f"[{bname}] {label}: raised {type(e).__name__}: {str(e)[:160]}")
                        continue
                if act_dt != exp_dt:
                    dt_mm.append([f"d:{label}", act_dt, exp_dt])
            if bname == "jax":
                import jax
                import jax.numpy as jnp
                nat_fn = getattr(kmod, op)

                def bind(fn, args, kwargs, pos, flag):
                    def g(*dyn):
                        full = list(args)
                        for i, v in zip(pos, dyn):
                            full[i] = v
                        config._set_use_backend_agnostic_ops(flag)
                        try:
                            return fn(*[conv(x) if not hasattr(x, "aval") else x for x in full],
                                      **{k: conv(v) for k, v in kwargs.items()})
                        finally:
                            config._set_use_backend_agnostic_ops(False)
                    return g

                # Gate 5: jit (first two cases whose native op jits)
                if spec["jit"]:
                    n_jit = 0
                    for label, args, kwargs in spec["cases"]:
                        if n_jit >= 2:
                            break
                        pos = [i for i, x in enumerate(args) if isinstance(x, np.ndarray)]
                        if not pos:
                            continue
                        dyn = [jnp.asarray(args[i]) for i in pos]
                        try:
                            with np.errstate(all="ignore"):
                                exp = to_np(jax.jit(bind(nat_fn, args, kwargs, pos, False))(*dyn))
                        except Exception:
                            continue  # the native op does not jit for this input
                        n_jit += 1
                        try:
                            with np.errstate(all="ignore"):
                                act = to_np(jax.jit(bind(cand_fn, args, kwargs, pos, agn))(*dyn))
                            msg = compare(exp, act, spec)
                            if msg:
                                gates["gate5_jit"].append(f"[jax] jit {label}: {msg}")
                        except Timeout:
                            raise
                        except Exception as e:
                            gates["gate5_jit"].append(f"[jax] jit {label}: {type(e).__name__}: {str(e)[:160]}")
                # Gate 3: autodiff
                for label, args, kwargs in spec["grad_cases"]:
                    pos = list(spec.get("grad_argnums") or [i for i, x in enumerate(args)
                                                            if isinstance(x, np.ndarray) and x.dtype.kind == "f"])
                    if not pos:
                        continue
                    dyn = [jnp.asarray(args[i]) for i in pos]
                    argn = tuple(range(len(pos)))
                    try:
                        with np.errstate(all="ignore"):
                            ng = jax.grad(lambda *d: jnp.sum(bind(nat_fn, args, kwargs, pos, False)(*d)), argnums=argn)(*dyn)
                    except Exception:
                        notes["grad_no_native"] += 1
                        continue
                    try:
                        with np.errstate(all="ignore"):
                            cg = jax.grad(lambda *d: jnp.sum(bind(cand_fn, args, kwargs, pos, agn)(*d)), argnums=argn)(*dyn)
                    except Timeout:
                        raise
                    except Exception as e:
                        gates["gate3_autodiff"].append(f"[jax] grad {label}: {type(e).__name__}: {str(e)[:160]}")
                        continue
                    for k, (c, n) in enumerate(zip(cg, ng)):
                        bad = ~np.isfinite(np.asarray(c)) & np.isfinite(np.asarray(n))
                        if np.any(bad):
                            gates["gate3_autodiff"].append(
                                f"[jax] grad {label} arg {pos[k]}: non-finite at {int(bad.sum())} points where the native gradient is finite")
            signal.alarm(0)
        except Timeout:
            gates["gate2_forward"].append(f"[{bname}] timeout after {a.timeout}s")
        except Exception as e:
            signal.alarm(0)
            gates["gate2_forward"].append(f"[{bname}] module/splice error: {type(e).__name__}: {str(e)[:200]}")
        native_dt = {f"{k}:{lab}": v[2] for k in ("f", "d") for lab, v in ref[k].items() if v[0] == "native"}
        if no_ref:
            notes["no_reference_examples"] = no_ref
        results.append({"attempt": job["attempt"], "backend": bname, "gates": gates, "dtype_mismatches": dt_mm,
                        "native_dtypes": native_dt, "notes": dict(notes)})
    Path(a.out).write_text(json.dumps(results))


def assert_clean(repo):
    """The verifier imports Keras from `repo`, so nothing else may write to it during a run:
    keras_test_grader.py splices candidates into its worktree's files while it runs pytest, and a
    shared checkout makes the 'native' reference import someone else's spliced helper. Use a
    dedicated checkout (e.g. ../verify_wt) and check it is clean before and after."""
    st = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                        capture_output=True, text=True)
    if st.returncode != 0 or st.stdout.strip():
        raise SystemExit(f"Keras checkout {repo} is not a clean git checkout:\n{st.stdout[:500]}{st.stderr[:300]}")


def run_workers(jobs, repo, backends, python, timeout):
    """numpy first (it also saves the NumPy reference), then the other backends in parallel."""
    assert_clean(repo)
    td = Path(tempfile.mkdtemp(prefix="opverif_"))
    (td / "jobs.json").write_text(json.dumps(jobs))
    ref = td / "numpy_ref.pkl"

    def launch(b, extra):
        env = dict(os.environ, KERAS_BACKEND=b, JAX_PLATFORMS="cpu", PYTHONPATH=f"{repo}:{HERE}")
        out = td / f"res_{b}.json"
        cmd = [python, str(Path(__file__).resolve()), "worker", "--jobs", str(td / "jobs.json"),
               "--repo", str(repo), "--out", str(out), "--timeout", str(timeout)] + extra
        log = open(td / f"log_{b}.txt", "w")
        return b, out, subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)

    res = {}
    order = [b for b in backends if b == "numpy"] + [b for b in backends if b != "numpy"]
    first = [launch("numpy", ["--save-ref", str(ref)])] if "numpy" in order else []
    for b, out, p in first:
        p.wait()
    rest = [launch(b, ["--ref", str(ref)]) for b in order if b != "numpy"]
    for b, out, p in rest:
        p.wait()
    assert_clean(repo)
    for b, out, p in first + rest:
        if not out.exists():
            raise RuntimeError(f"[{b}] worker failed; log:\n{(td / f'log_{b}.txt').read_text()[-3000:]}")
        for r in json.loads(out.read_text()):
            res.setdefault(r["attempt"], {})[b] = r
    return finalize(res)


def finalize(res):
    """Gate 4 checks Keras's dtype contract. Where the native ops of the backends disagree on an
    output dtype for the same input (e.g. histogram counts: int64 on numpy, int32 on openvino),
    there is no single contract, so that input's dtype is not checked on any backend."""
    out = {}
    for att, per in res.items():
        seen = collections.defaultdict(set)
        for r in per.values():
            for lab, dt in r["native_dtypes"].items():
                seen[lab].add(json.dumps(dt))
        unsettled = {lab for lab, v in seen.items() if len(v) > 1}
        out[att] = {}
        for b, r in per.items():
            gates = {g: list(v) for g, v in r["gates"].items()}
            for lab, act, exp in r["dtype_mismatches"]:
                if lab in unsettled:
                    r["notes"]["dtype_unsettled_skipped"] = r["notes"].get("dtype_unsettled_skipped", 0) + 1
                else:
                    gates["gate4_dtype"].append(f"[{b}] {lab.split(':', 1)[1]}: dtype {act}, reference {exp}")
            failed = [g for g in GATE_ORDER if gates[g]]
            out[att][b] = {"passed": not failed, "failed_gates": failed,
                           "details": [d for g in failed for d in gates[g][:3]], "notes": r["notes"]}
    return out


# =========================================================================== commands
def cmd_verify(a):
    tasks = {t["task_id"]: t for t in map(json.loads, open(a.tasks))}
    comps = [c for c in map(json.loads, open(a.completions)) if c["task_id"] in tasks]
    backends = a.backends.split(",")
    recs, jobs = [], []
    for c in comps:
        t = tasks[c["task_id"]]
        att = f"{c['task_id']}#{c.get('sample_id', 0)}"
        ok, cat, det, code = gate1(t, c["raw_output"], a.repo)
        recs.append({"task_id": t["task_id"], "op": t["op"], "split": t.get("split"), "sample_id": c.get("sample_id", 0),
                     "attempt": att, "gate1": {"passed": ok, "category": cat, "details": det}})
        if ok:
            jobs.append({"attempt": att, "op": t["op"], "module": t["module"], "code": code,
                         "remove_names": _remove_names(t)})
    print(f"gate 1: {len(jobs)}/{len(recs)} candidates pass lint/splice; running {backends}")
    res = run_workers(jobs, a.repo, backends, a.python, a.timeout) if jobs else {}
    n = 0
    with open(a.out, "w") as f:
        for r in recs:
            per = res.get(r["attempt"], {})
            r["backends"] = per
            r["verified"] = r["gate1"]["passed"] and len(per) == len(backends) and all(x["passed"] for x in per.values())
            if r["verified"]:
                r["category"] = "ok"
            elif not r["gate1"]["passed"]:
                r["category"] = r["gate1"]["category"]
            else:
                first = next((x for b in backends for x in [per.get(b)] if x and not x["passed"]), None)
                r["category"] = first["failed_gates"][0] if first else "missing_backend"
            n += r["verified"]
            f.write(json.dumps(r) + "\n")
    print(f"verified: {n}/{len(recs)} | {dict(collections.Counter(r['category'] for r in recs))}")


def cmd_selfcheck(a):
    """Harness check: the native op as the candidate must pass every gate on every backend, and every
    spec case must have a reference. Reports cases whose native op raises (fallback or no reference)."""
    tasks = [json.loads(l) for l in open(a.tasks)]
    jobs = [{"attempt": f"{t['task_id']}#native", "op": t["op"], "module": t["module"], "selfcheck": True}
            for t in tasks if not a.ops or t["op"] in a.ops.split(",")]
    res = run_workers(jobs, a.repo, a.backends.split(","), a.python, a.timeout)
    report = {}
    for j in jobs:
        per = res.get(j["attempt"], {})
        report[j["op"]] = {b: {"passed": x["passed"], "details": x["details"][:2], "notes": x["notes"]} for b, x in per.items()}
    Path(a.out).write_text(json.dumps(report, indent=1))
    bad = {op: {b: v for b, v in r.items() if not v["passed"] or v["notes"].get("no_reference")
                or v["notes"].get("ref_numpy_ref") or v["notes"].get("ref_numpy_ref_lenient")}
           for op, r in report.items()}
    bad = {k: v for k, v in bad.items() if v}
    print(f"selfcheck: {len(report) - len(bad)}/{len(report)} ops clean on all backends")
    for op, v in sorted(bad.items()):
        print(f"  {op}: " + "; ".join(f"{b}: pass={x['passed']} notes={x['notes']} {x['details'][:1]}" for b, x in v.items()))


def cmd_select(a):
    """First verified candidate per task, in slot order 0..k-1; abstain if none."""
    ver = collections.defaultdict(dict)
    for r in map(json.loads, open(a.verifier)):
        ver[r["task_id"]][int(r["sample_id"])] = r["verified"]
    comps = {(c["task_id"], int(c.get("sample_id", 0))): c for c in map(json.loads, open(a.completions))}
    sel, summary = [], {"tasks": len(ver), "accepted": 0, "abstained": [], "accepted_slot": {}}
    for tid in sorted(ver):
        slots = [s for s in sorted(ver[tid]) if s < a.k and ver[tid][s]]
        if slots:
            s = slots[0]
            sel.append(dict(comps[(tid, s)], selected_slot=s))
            summary["accepted"] += 1
            summary["accepted_slot"][tid] = s
        else:
            summary["abstained"].append(tid)
    with open(a.out, "w") as f:
        for c in sel:
            f.write(json.dumps(c) + "\n")
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    print(f"selected {summary['accepted']}/{summary['tasks']} (abstain {len(summary['abstained'])}); "
          f"slots used: {dict(collections.Counter(summary['accepted_slot'].values()))}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    py = os.environ.get("KOPS_PYTHON", sys.executable)
    v = sub.add_parser("verify")
    v.add_argument("--tasks", required=True); v.add_argument("--completions", required=True)
    v.add_argument("--repo", required=True); v.add_argument("--out", required=True)
    v.add_argument("--backends", default=",".join(BACKENDS)); v.add_argument("--python", default=py)
    v.add_argument("--timeout", type=int, default=180)
    s = sub.add_parser("selfcheck")
    s.add_argument("--tasks", required=True); s.add_argument("--repo", required=True); s.add_argument("--out", required=True)
    s.add_argument("--backends", default=",".join(BACKENDS)); s.add_argument("--python", default=py)
    s.add_argument("--timeout", type=int, default=180); s.add_argument("--ops", default="")
    c = sub.add_parser("select")
    c.add_argument("--verifier", required=True); c.add_argument("--completions", required=True)
    c.add_argument("--out", required=True); c.add_argument("--k", type=int, default=8)
    w = sub.add_parser("worker")
    w.add_argument("--jobs", required=True); w.add_argument("--repo", required=True); w.add_argument("--out", required=True)
    w.add_argument("--ref", default=None); w.add_argument("--save-ref", default=None)
    w.add_argument("--timeout", type=int, default=180)
    a = p.parse_args()
    {"verify": cmd_verify, "selfcheck": cmd_selfcheck, "select": cmd_select, "worker": worker}[a.cmd](a)


if __name__ == "__main__":
    main()
