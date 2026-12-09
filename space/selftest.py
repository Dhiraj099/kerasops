"""Self-test of the KerasOps Verifier core (no UI, no gradio needed).

  python selftest.py                      # clones Keras @ pin into KOPS_KERAS_DIR if needed
  KOPS_KERAS_DIR=/path/to/keras_worktree_at_pin python selftest.py

Cases:
  (a) merged Keras `_hypot` (tasks_eval_v2 reference)   -> PASS on numpy + jax
  (b) broken `_hypot` (forgets to square x2)            -> FAIL (test_failure)
  (c) house-style `_sinc` (not merged at the pin)       -> PASS on numpy + jax
  (d) `_sinc` without the dispatch guard                 -> Gate 1 FAIL (missing_guard)
  (e) helper that imports os                             -> blocked, never executed
"""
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

CASES = [
    # name, answer, op, expect_passed, expect_category, expect_gate1_passed
    ("a merged _hypot", HYPOT_REF, "hypot", True, "ok", True),
    ("b broken _hypot", HYPOT_BROKEN, "hypot", False, "test_failure", True),
    ("c house-style _sinc", SINC_GOOD, "sinc", True, "ok", True),
    ("d _sinc without guard", SINC_NO_GUARD, "sinc", False, "missing_guard", False),
    ("e unsafe helper", UNSAFE, "sinc", False, "blocked_unsafe_code", True),
]


def main():
    t = time.time()
    vc.ensure_keras()
    print(f"setup: {vc.setup_status()['message']} dir={vc.KERAS_DIR} ({time.time() - t:.1f}s)\n")
    ok_all = True
    rows = []
    for name, answer, op, exp_pass, exp_cat, exp_g1 in CASES:
        res = vc.verify(answer, op)
        g1 = res.get("gate1", {}).get("passed")
        ok = res["passed"] == exp_pass and res["category"] == exp_cat and g1 == exp_g1
        if exp_pass:  # must have actually run tests on both backends
            ok = ok and all(res["backends"].get(b, {}).get("passed", 0) > 0 for b in vc.BACKENDS)
        ok_all &= ok
        bk = " ".join(f"{b}={s['passed']}/{s['passed'] + s['failed']}({s['seconds']}s)"
                      for b, s in res["backends"].items())
        rows.append(f"[{'OK ' if ok else 'BAD'}] {name:24s} -> passed={res['passed']!s:5s} "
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
