#!/usr/bin/env python3
"""Draft upstream patches (for Dhiraj to review and file himself) that add model-written backend-agnostic
fallbacks to Keras master, in the same layout as the maintainers' merged ones (e.g. #24609, `_exp2`).

The `_<op>` body is the model's answer as generated (run 3, or run 4-AD for arccosh). The only change to it is
noted per op in PATCH_NOTES (import style of the target file). Everything around it is plumbing:
- routing the public op and its Operation class through the helper;
- parametrizing the op's existing correctness and dtype tests with BACKEND_AGNOSTIC_OPS, as the maintainers do;
- `ruff format`.

usage: python scripts/make_upstream_patches.py <keras_worktree_at_master>   (writes upstream/patches/*.patch)
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from op_gate_checks import extract_code_and_spec  # noqa: E402

MASTER = "a228dc2409c775269bb60ce0f91132c915f03c75"
PATCH_NOTES = {
    "rsqrt": "run 3 (runs/completions_r3.jsonl, queue:rsqrt). `dtypes.promote_to_float_dtype` -> "
             "`promote_to_float_dtype`, which math.py already imports (math.py has no `dtypes` import).",
    "arccosh": "run 4-AD (runs/completions_r4ad.jsonl, queue:arccosh); body unchanged. The correctness test's "
               "input is moved into arccosh's domain (x >= 1): the current input [[1, 0.5, -0.7], [0.9, 0.2, -1]] "
               "gives only NaN and arccosh(1) = 0, so a log2-based arccosh (run 3's answer) passes it.",
}


def model_code(completions, task_id):
    for line in open(ROOT / completions):
        r = json.loads(line)
        if r["task_id"] == task_id:
            return extract_code_and_spec(r["raw_output"])[0].strip()
    raise KeyError(task_id)


def sub1(src, old, new):
    assert src.count(old) == 1, (old[:80], src.count(old))
    return src.replace(old, new)


def parametrize_test(src, header, following, dtype_product=None):
    """Add BACKEND_AGNOSTIC_OPS to one test, in the maintainers' style (see #24609).

    `header` ends with the test's `def` line; `header + following` must occur exactly once."""
    sig = header.split("\n")[-1]
    m = re.match(r"(\s*)def (test_\w+)\(self(.*)\):", sig)
    indent, name, rest = m.group(1), m.group(2), m.group(3)
    new_sig = f"{indent}def {name}(self, backend_agnostic_ops{rest}):"
    body = (f"\n{indent}    config._set_use_backend_agnostic_ops(backend_agnostic_ops)"
            f"\n{indent}    self.addCleanup(config._set_use_backend_agnostic_ops, False)")
    if dtype_product:   # already parametrized over dtypes: add BACKEND_AGNOSTIC_OPS to the product
        deco_old, deco_new = dtype_product
        new_header = header.replace(deco_old, deco_new).replace(sig, new_sig)
    else:
        new_header = header.replace(sig, f"{indent}@parameterized.named_parameters("
                                         f"named_product(BACKEND_AGNOSTIC_OPS))\n{new_sig}")
    return sub1(src, header + following, new_header + body + following)


def rsqrt(wt):
    code = model_code("runs/completions_r3.jsonl", "queue:rsqrt").replace(
        "dtypes.promote_to_float_dtype", "promote_to_float_dtype")
    f = wt / "keras/src/ops/math.py"
    s = f.read_text()
    s = sub1(s, "class Rsqrt(ElementwiseUnaryOperation):\n    call_fn = backend.ops.math.rsqrt\n",
             code + "\n\n\nclass Rsqrt(ElementwiseUnaryOperation):\n    call_fn = _rsqrt\n")
    s = sub1(s, "        return Rsqrt().symbolic_call(x)\n    return backend.ops.math.rsqrt(x)\n",
             "        return Rsqrt().symbolic_call(x)\n    return _rsqrt(x)\n")
    f.write_text(s)
    t = wt / "keras/src/ops/math_test.py"
    s = t.read_text()
    s = parametrize_test(s, "    def test_rsqrt(self):",
                         "\n        x = np.array([[1, 4, 9], [16, 25, 36]], dtype=\"float32\")")
    s = parametrize_test(
        s, "    @parameterized.named_parameters(\n        named_product(dtype=FLOAT_DTYPES + INT_DTYPES)\n    )\n"
           "    def test_rsqrt(self, dtype):", "\n        x = knp.ones((1,), dtype=dtype)",
        dtype_product=("named_product(dtype=FLOAT_DTYPES + INT_DTYPES)",
                       "named_product(BACKEND_AGNOSTIC_OPS, dtype=FLOAT_DTYPES + INT_DTYPES)"))
    t.write_text(s)
    return ["keras/src/ops/math.py", "keras/src/ops/math_test.py"]


def arccosh(wt):
    code = model_code("runs/completions_r4ad.jsonl", "queue:arccosh")
    f = wt / "keras/src/ops/numpy.py"
    s = f.read_text()
    s = sub1(s, "class Arccosh(Operation):\n    def call(self, x):\n        return backend.ops.numpy.arccosh(x)\n",
             "class Arccosh(Operation):\n    def call(self, x):\n        return _arccosh(x)\n")
    s = sub1(s, "        return Arccosh().symbolic_call(x)\n    return backend.ops.numpy.arccosh(x)\n",
             "        return Arccosh().symbolic_call(x)\n    return _arccosh(x)\n\n\n" + code + "\n")
    f.write_text(s)
    t = wt / "keras/src/ops/numpy_test.py"
    s = t.read_text()
    old = ("    def test_arccosh(self):\n        x = np.array([[1, 0.5, -0.7], [0.9, 0.2, -1]])\n"
           "        self.assertAllClose(knp.arccosh(x), np.arccosh(x))\n")
    new = ("    def test_arccosh(self):\n        x = np.array([[1, 1.5, 2], [3, 10, 100]])\n"
           "        self.assertAllClose(knp.arccosh(x), np.arccosh(x))\n")
    s = sub1(s, old, new)
    s = parametrize_test(s, "    def test_arccosh(self):", "\n        x = np.array([[1, 1.5, 2], [3, 10, 100]])")
    s = parametrize_test(
        s, "    @parameterized.named_parameters(named_product(dtype=ALL_DTYPES))\n    def test_arccosh(self, dtype):",
        "\n        import jax.numpy as jnp\n\n        x = knp.ones((1,), dtype=dtype)",
        dtype_product=("named_product(dtype=ALL_DTYPES)", "named_product(BACKEND_AGNOSTIC_OPS, dtype=ALL_DTYPES)"))
    # The maintainers put the flag lines after the local jax import (see #24609).
    s = sub1(s, "    def test_arccosh(self, backend_agnostic_ops, dtype):\n"
                "        config._set_use_backend_agnostic_ops(backend_agnostic_ops)\n"
                "        self.addCleanup(config._set_use_backend_agnostic_ops, False)\n"
                "        import jax.numpy as jnp\n\n        x = knp.ones((1,), dtype=dtype)",
             "    def test_arccosh(self, backend_agnostic_ops, dtype):\n"
             "        import jax.numpy as jnp\n\n"
             "        config._set_use_backend_agnostic_ops(backend_agnostic_ops)\n"
             "        self.addCleanup(config._set_use_backend_agnostic_ops, False)\n"
             "        x = knp.ones((1,), dtype=dtype)")
    t.write_text(s)
    return ["keras/src/ops/numpy.py", "keras/src/ops/numpy_test.py"]


def main(wt):
    wt = Path(wt).resolve()
    outdir = ROOT / "upstream/patches"
    outdir.mkdir(parents=True, exist_ok=True)
    # rsqrt: superseded by patches/rsqrt.patch (same answer, code unedited); kept here only as a function.
    for op, fn in (("arccosh", arccosh),):
        subprocess.run(["git", "-C", wt, "reset", "-q", "--hard"], check=True)   # never carry edits across ops
        subprocess.run(["git", "-C", wt, "checkout", "-q", "-f", "-B", f"kerasops-{op}", MASTER], check=True)
        files = fn(wt)
        subprocess.run(["ruff", "format", *files], cwd=wt, check=True)
        subprocess.run(["ruff", "check", "--fix", *files], cwd=wt, check=False)
        diff = subprocess.run(["git", "-C", wt, "diff"], capture_output=True, text=True, check=True).stdout
        (outdir / f"{op}.patch").write_text(diff)
        subprocess.run(["git", "-C", wt, "commit", "-q", "-am", f"Add backend-agnostic implementation for `{op}`"],
                       check=True)
        print(f"{op}: {len(diff.splitlines())} diff lines -> upstream/patches/{op}.patch | {PATCH_NOTES[op]}")


if __name__ == "__main__":
    main(sys.argv[1])
