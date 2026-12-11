"""Self-test of the KerasOps Verifier core (no UI, no gradio needed).

  python selftest.py                      # clones Keras @ pin into KOPS_KERAS_DIR if needed
  KOPS_KERAS_DIR=/path/to/keras_worktree_at_pin python selftest.py

Cases:
  (a) merged Keras `_hypot` (tasks_eval_v2 reference)   -> PASS on numpy + jax
  (b) broken `_hypot` (forgets to square x2)            -> FAIL (test_failure)
  (c) house-style `_sinc` (not merged at the pin)       -> PASS on numpy + jax
  (d) `_sinc` without the dispatch guard                 -> Gate 1 FAIL (missing_guard)
  (e) helper that imports os                             -> blocked, never executed
  (f) run 2a's `cross` answer (fallback calls backend.ops.numpy.cross)
                                                         -> passes tests, NOT genuine (native_passthrough)
  (g) same, with "run tests if passthrough" off          -> flagged, tests skipped
  (h) run 3's `sinc` answer (data/completions_r3.jsonl)   -> PASS, genuine, verifier accepts
  (i) run 3's `arccosh` answer (log2 instead of ln)       -> passes Keras's tests, genuine, but check 3
                                                             (the test-blind verifier) rejects it
"""
import json
import sys
import time

import verify_core as vc

HYPOT_REF = vc.TASKS_BY_OP["hypot"]["reference_completion_code"]

HYPOT_BROKEN = '''def _hypot(x1, x2):
    if not config._use_backend_agnostic_ops() and hasattr(
        backend.ops.numpy, "hypot"
    ):
        return backend.ops.numpy.hypot(x1, x2)
    x1 = backend.ops.convert_to_tensor(x1)
    x2 = backend.ops.convert_to_tensor(x2)
    dtype = dtypes.promote_to_float_dtype(
        dtypes.result_type(x1.dtype, x2.dtype)
    )
    x1 = backend.ops.cast(x1, dtype)
    x2 = backend.ops.cast(x2, dtype)
    return backend.ops.numpy.sqrt(
        backend.ops.numpy.add(backend.ops.numpy.square(x1), x2)
    )
'''

SINC_BODY = '''    x = backend.ops.convert_to_tensor(x)
    x = backend.ops.cast(x, dtypes.promote_to_float_dtype(x.dtype))
    is_zero = backend.ops.numpy.equal(x, 0)
    # double where: the divide never sees 0, so the gradient at x == 0 is finite
    safe_pi_x = backend.ops.numpy.multiply(
        backend.ops.numpy.where(is_zero, 1, x), python_math.pi
    )
    return backend.ops.numpy.where(
        is_zero,
        backend.ops.numpy.ones_like(x),
        backend.ops.numpy.divide(backend.ops.numpy.sin(safe_pi_x), safe_pi_x),
    )
'''

SINC_GOOD = ('''<spec>
- dtype: promote_to_float_dtype (ints/bool -> floatx, keeps float16/bfloat16/float64)
- JIT/symbolic: elementwise only, no shape logic
- autodiff: double `where` on x == 0
</spec>
```python
def _sinc(x):
    if not config._use_backend_agnostic_ops() and hasattr(
        backend.ops.numpy, "sinc"
    ):
        return backend.ops.numpy.sinc(x)
''' + SINC_BODY + "```\n")

SINC_NO_GUARD = "def _sinc(x):\n" + SINC_BODY

UNSAFE = '''def _sinc(x):
    if not config._use_backend_agnostic_ops():
        return backend.ops.numpy.sinc(x)
    import os
    os.system("echo pwned")
    return x
'''

# Run 2a's greedy answer for queue:cross, verbatim from runs/completions_r2a.jsonl (not shipped
# with the Space). It passed Keras's tests on all 4 backends but its fallback calls the native op.
R2A_CROSS = """<spec>
- Dispatch: delegates to `backend.ops.numpy.cross` unless the backend-agnostic path is enabled.
- Dtype: `dtypes.result_type(x1, x2)` when `axis` is None; otherwise preserved.
- Shapes: moves `axisa` and `axisb` to -1, pads 2D vectors to 3D with a zero z-component, computes `cross(x1, x2)`, and moves the result axis to `axisc` when both inputs are 2D.
</spec>

```python
def _cross(x1, x2, axisa=-1, axisb=-1, axisc=-1, axis=None):
    if not config._use_backend_agnostic_ops() and hasattr(
        backend.ops.numpy, "cross"
    ):
        return backend.ops.numpy.cross(x1, x2, axisa=axisa, axisb=axisb, axisc=axisc, axis=axis)
    x1 = backend.ops.convert_to_tensor(x1)
    x2 = backend.ops.convert_to_tensor(x2)
    dtype = dtypes.result_type(x1.dtype, x2.dtype) if axis is None else x1.dtype
    x1 = backend.ops.cast(x1, dtype)
    x2 = backend.ops.cast(x2, dtype)
    if axis is not None:
        axisa = axis
        axisb = axis
        axisc = axis
    x1 = backend.ops.numpy.moveaxis(x1, axisa, -1)
    x2 = backend.ops.numpy.moveaxis(x2, axisb, -1)
    x1_dim = backend.ops.shape(x1)[-1]
    x2_dim = backend.ops.shape(x2)[-1]
    if x1_dim not in (2, 3) or x2_dim not in (2, 3):
        raise ValueError(
            "Both input arrays must be (arrays of) 2 or 3-dimensional "
            f"vectors, but they are {x1_dim} and {x2_dim} dimensional "
            "instead."
        )

    def _pad_2d_vector_to_3d(x):
        if backend.ops.shape(x)[-1] == 2:
            return backend.ops.numpy.pad(
                x, [(0, 0)] * (len(x.shape) - 1) + [(0, 1)]
            )
        return x

    x1 = _pad_2d_vector_to_3d(x1)
    x2 = _pad_2d_vector_to_3d(x2)

    c = backend.ops.numpy.cross(x1, x2)

    if x1_dim == 2 and x2_dim == 2:
        return c[..., 2]
    return backend.ops.numpy.moveaxis(c, -1, axisc)
```
"""


def _r2a_cross_matches_repo():
    """If the project repo is next to the Space, check R2A_CROSS against runs/completions_r2a.jsonl."""
    f = vc.SPACE_DIR.parent / "runs" / "completions_r2a.jsonl"
    if not f.exists():
        return None
    rows = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    return any(c["task_id"] == "queue:cross" and c["raw_output"] == R2A_CROSS for c in rows)


def _r3_answer(task_id):
    rows = vc._read_jsonl(vc.DATA_DIR / "completions_r3.jsonl")
    return next(c["raw_output"] for c in rows if c["task_id"] == task_id)


R3_SINC = _r3_answer("queue:sinc")
R3_ARCCOSH = _r3_answer("queue:arccosh")

import presets  # noqa: E402

CASES = [
    # name, answer, op, expect_passed, expect_category, expect_gate1_passed,
    # expect_passed_strict, expect_native_passthrough, verify kwargs
    ("a merged _hypot", HYPOT_REF, "hypot", True, "ok", True, True, [], {}),
    ("b broken _hypot", HYPOT_BROKEN, "hypot", False, "test_failure", True, False, [], {}),
    ("c house-style _sinc", SINC_GOOD, "sinc", True, "ok", True, True, [], {}),
    ("d _sinc without guard", SINC_NO_GUARD, "sinc", False, "missing_guard", False, False, [], {}),
    ("e unsafe helper", UNSAFE, "sinc", False, "blocked_unsafe_code", True, False, [], {}),
    ("f run 2a _cross", R2A_CROSS, "cross", False, "native_passthrough", True, True,
     ["backend.ops.numpy.cross"], {}),
    ("g run 2a _cross, no tests", R2A_CROSS, "cross", False, "native_passthrough", True, False,
     ["backend.ops.numpy.cross"], {"run_tests_if_passthrough": False}),
    ("h run 3 _sinc", R3_SINC, "sinc", True, "ok", True, True, [], {}),
    ("i run 3 _arccosh", R3_ARCCOSH, "arccosh", False, "verifier_rejects", True, True, [], {}),
    ("j preset broken _hypot", presets.HYPOT_BROKEN, "hypot", False, "test_failure", True, False, [], {}),
]
# expected check-3 outcome: True accepted, False rejected, "n/a" not available (no spec / Gate 1 failed),
# None = not reached (the run stopped earlier)
EXPECT_VERIFIER = {"a": True, "b": False, "c": True, "d": "n/a", "e": None, "f": True, "g": None, "h": True,
                   "i": False, "j": False}
EXPECT_GENUINE = {"i": True}


def main():
    t = time.time()
    vc.ensure_keras()
    print(f"setup: {vc.setup_status()['message']} dir={vc.KERAS_DIR} ({time.time() - t:.1f}s)\n")
    ok_all = True
    rows = []
    same = _r2a_cross_matches_repo()
    rows.append(f"[{'BAD' if same is False else 'OK '}] R2A_CROSS vs runs/completions_r2a.jsonl: "
                + {True: "identical", False: "DIFFERENT", None: "repo file not present, skipped"}[same])
    ok_all &= same is not False
    print(rows[-1])
    for name, answer, op, exp_pass, exp_cat, exp_g1, exp_strict, exp_pt, kw in CASES:
        res = vc.verify(answer, op, **kw)
        g1 = res.get("gate1", {}).get("passed")
        key = name.split()[0]
        vr = res.get("verifier")
        got_v = None if vr is None else ("n/a" if not vr.get("available") else vr.get("accepted"))
        ok = (res["passed"] == exp_pass and res["category"] == exp_cat and g1 == exp_g1
              and res["passed_strict"] == exp_strict and res["genuine"] == EXPECT_GENUINE.get(key, exp_pass)
              and res.get("native_passthrough", []) == exp_pt and got_v == EXPECT_VERIFIER[key])
        if exp_strict:  # must have actually run tests on both backends
            ok = ok and all(res["backends"].get(b, {}).get("passed", 0) > 0 for b in vc.BACKENDS)
        if exp_pt:  # the report must say clearly why it is not a genuine fallback
            report = vc.render_report(res)
            ok = ok and vc.passthrough_message(exp_pt) in report and not report.startswith("## PASS")
            if exp_strict:
                ok = ok and report.startswith("## Passes tests, not genuine")
            else:
                ok = ok and not res["backends"]
        ok_all &= ok
        bk = " ".join(f"{b}={s['passed']}/{s['passed'] + s['failed']}({s['seconds']}s)"
                      for b, s in res["backends"].items())
        rows.append(f"[{'OK ' if ok else 'BAD'}] {name:26s} -> {vc.verdict_label(res):26s} verifier={got_v!s:5s} "
                    f"passed={res['passed']!s:5s} strict={res['passed_strict']!s:5s} "
                    f"cat={res['category']:20s} gate1={g1} {bk} total={res['timing']['total_s']}s")
        print(rows[-1])
        if not ok or "-v" in sys.argv:
            print(vc.render_report(res))
            print()
    # the module file must be pristine again after all runs
    for m in vc.MODULES:
        cur = (vc.KERAS_DIR / f"keras/src/ops/{m}.py").read_text(encoding="utf-8")
        if cur != vc._pristine(m):
            ok_all = False
            print(f"[BAD] keras/src/ops/{m}.py was not restored")
    print("\nSUMMARY")
    print("\n".join(rows))
    print("ALL OK" if ok_all else "SOME CASES FAILED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
