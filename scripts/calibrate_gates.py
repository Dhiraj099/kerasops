"""Run op_gate_checks Gates 2-5 on merged Keras helpers (should all pass)."""
import json, sys, numpy as np
sys.path.insert(0, "/home/claude/kops/scripts")
from op_gate_checks import verify_op_callable
from keras.src.ops import numpy as knp_mod, nn as knn_mod
from keras.src import backend

def sq(x, b=4): return (x + np.sqrt(x * x + b)) / 2
def dnn(x, y):
    with np.errstate(all="ignore"): return np.where(y == 0, 0, x / np.where(y == 0, 1, y))
CASES = [  # op, module, ref, arity, differentiable, float_output, special_floats
    ("cbrt", knp_mod, np.cbrt, 1, True, True, True),
    ("deg2rad", knp_mod, np.deg2rad, 1, True, True, True),
    ("rad2deg", knp_mod, np.rad2deg, 1, True, True, True),
    ("fabs", knp_mod, np.fabs, 1, True, True, True),
    ("exp2", knp_mod, np.exp2, 1, True, True, True),
    ("i0", knp_mod, np.i0, 1, True, True, False),
    ("squareplus", knn_mod, sq, 1, True, True, True),
    ("hypot", knp_mod, np.hypot, 2, True, True, True),
    ("fmax", knp_mod, np.fmax, 2, True, True, True),
    ("fmin", knp_mod, np.fmin, 2, True, True, True),
    ("fmod", knp_mod, np.fmod, 2, True, True, True),
    ("copysign", knp_mod, np.copysign, 2, True, True, True),
    ("divide_no_nan", knp_mod, dnn, 2, True, True, True),
    ("gcd", knp_mod, np.gcd, 2, False, False, False),
]
out = {}
for op, mod, ref, ar, diff, fo, sp in CASES:
    fn = getattr(mod, "_" + op)
    if op == "gcd":
        rng = np.random.default_rng(0)
        x = rng.integers(-20, 20, (4, 3)); y = rng.integers(-20, 20, (4, 3))
        got = backend.ops.convert_to_numpy(fn(backend.ops.convert_to_tensor(x), backend.ops.convert_to_tensor(y)))
        out[op] = {"passed": bool(np.array_equal(got, np.gcd(x, y))), "failed_gates": [], "note": "int-only manual check"}
        continue
    with np.errstate(all="ignore"):
        nat = getattr(backend.ops.nn if mod is knn_mod else backend.ops.numpy, op, None)
        rep = verify_op_callable(op, fn, ref, arity=ar, differentiable=diff, float_output=fo, test_special_floats=sp, native_fn=nat)
    d = rep.to_dict()
    out[op] = {"passed": d["passed"], "failed_gates": d["failed_gates"],
               "details": [x for g in d["gates"] if not g["passed"] for x in g["details"]][:3]}
print(json.dumps({"backend": backend.backend(), "results": out}))
