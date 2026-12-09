#!/usr/bin/env python3
"""
5-Gate Verification Library for Keras 3 Backend-Agnostic Ops.

Checks candidate `_<op>()` implementations across 5 gates:
  Gate 1: Contract Lint (private `_<op>`, `_use_backend_agnostic_ops` guard,
          no backend imports, no public `keras.ops`, no `.shape`, no JIT-hostile ops)
  Gate 2: Multi-Backend Forward Parity (normal + zeros + constant + NaN/Inf edge cases)
  Gate 3: Autodiff Zero-NaN Boundary Check (catches missing double-where guards)
  Gate 4: Keras Dtype Promotion Parity (int64 -> floatx, fp16/bf16 preservation)
  Gate 5: JAX jit_compile=True & Tracing Parity
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np


DISALLOWED_MODS = {
    "jax", "torch", "tensorflow", "tf", "mlx",
    "openvino", "paddle", "numpy", "np", "scipy",
}
DYNAMIC_SHAPE_OPS = {"nonzero", "unique", "extract", "flatnonzero"}
CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
SPEC_BLOCK_RE = re.compile(r"<spec>(.*?)</spec>", re.DOTALL | re.IGNORECASE)


@dataclass
class GateResult:
    gate: str
    passed: bool
    category: str = "ok"
    details: List[str] = field(default_factory=list)


@dataclass
class VerificationReport:
    op_name: str
    passed: bool
    failed_gates: List[str]
    failure_category: str
    gates: List[GateResult]
    has_spec_block: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op_name": self.op_name,
            "passed": self.passed,
            "failed_gates": self.failed_gates,
            "failure_category": self.failure_category,
            "has_spec_block": self.has_spec_block,
            "gates": [asdict(g) for g in self.gates],
        }


def extract_code_and_spec(raw_text: str) -> Tuple[str, Optional[str]]:
    spec_match = SPEC_BLOCK_RE.search(raw_text)
    spec_text = spec_match.group(1).strip() if spec_match else None
    code_blocks = CODE_BLOCK_RE.findall(raw_text)
    code = code_blocks[-1].strip() if code_blocks else SPEC_BLOCK_RE.sub("", raw_text).strip()
    return code, spec_text


def run_gate1_lint(code: str, op_name: str, require_guard: bool = True) -> GateResult:
    errors: List[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return GateResult("gate1_lint", False, "syntax_error", [f"Line {exc.lineno}: {exc.msg}"])

    expected_fn = f"_{op_name}"
    fn_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    if expected_fn not in fn_names:
        errors.append(f"Missing `def {expected_fn}(...)` (found: {sorted(fn_names)}).")

    has_guard = False
    uses_public_keras_ops = False
    uses_dot_shape = False
    bad_imports: List[str] = []
    jit_bad: List[str] = []

    # Calibrated against the 53 merged Keras helpers (Claude, 2026-12-08):
    # `len(x.shape)` (rank) and `.shape` inside f-strings/error messages are
    # used by merged code and allowed by .gemini/styleguide.md; `x.shape[i]` /
    # `tuple(x.shape)` appear in merged code too (argpartition, cov,
    # nanquantile), so they are only warnings, not failures.
    allowed_shape_nodes = set()
    warned_shape_nodes = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            for sub in ast.walk(node):
                allowed_shape_nodes.add(id(sub))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "len" and node.args
                and isinstance(node.args[0], ast.Attribute) and node.args[0].attr == "shape"):
            allowed_shape_nodes.add(id(node.args[0]))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "tuple" and node.args
                and isinstance(node.args[0], ast.Attribute) and node.args[0].attr == "shape"):
            warned_shape_nodes.add(id(node.args[0]))
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "shape":
            warned_shape_nodes.add(id(node.value))
    shape_warnings: List[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in DISALLOWED_MODS:
                    bad_imports.append(alias.name)
                if alias.name.startswith("keras.ops"):
                    uses_public_keras_ops = True
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in DISALLOWED_MODS:
                bad_imports.append(node.module or "")
            if node.module and node.module.startswith("keras.ops"):
                uses_public_keras_ops = True
            # Claude 2026-12-08: `from keras import ops` / `from keras.src import ops` was not caught
            if node.module in ("keras", "keras.src") and any(al.name == "ops" for al in node.names):
                uses_public_keras_ops = True
        if isinstance(node, ast.Attribute):
            if node.attr == "shape":
                ok_shape = (
                    (isinstance(node.value, ast.Attribute) and node.value.attr == "ops")
                    or (isinstance(node.value, ast.Name) and node.value.id in {"ops", "backend"})
                )
                if id(node) in warned_shape_nodes:
                    shape_warnings.append(
                        "Warning: static `.shape[...]`/`tuple(.shape)` use; fine for static dims, "
                        "prefer `backend.ops.shape(x)` if the dim can be dynamic."
                    )
                elif not ok_shape and id(node) not in allowed_shape_nodes:
                    uses_dot_shape = True
            if node.attr == "ops" and isinstance(node.value, ast.Name) and node.value.id == "keras":
                uses_public_keras_ops = True
            # Claude 2026-12-08: bare `ops.<fn>(...)` (public API) was not caught
            if isinstance(node.value, ast.Name) and node.value.id == "ops":
                uses_public_keras_ops = True
            if node.attr == "_use_backend_agnostic_ops":
                has_guard = True
            if node.attr in DYNAMIC_SHAPE_OPS:
                jit_bad.append(node.attr)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "_use_backend_agnostic_ops":
                has_guard = True

    if bad_imports:
        errors.append(f"Disallowed imports: {sorted(set(bad_imports))}. Use `backend.ops.*` only.")
    if uses_public_keras_ops:
        errors.append("Calls public `keras.ops`; use `backend.ops.*` or sibling `_<dep>()` helpers.")
    if uses_dot_shape:
        errors.append("Uses `.shape` directly; use `backend.ops.shape(x)` for symbolic safety.")
    if require_guard and not has_guard:
        errors.append("Missing `config._use_backend_agnostic_ops()` dispatch guard.")
    if jit_bad:
        errors.append(f"Uses JAX-JIT-hostile dynamic-shape op(s): {sorted(set(jit_bad))}.")

    if errors:
        if bad_imports or uses_public_keras_ops:
            cat = "contract_violation_api"
        elif uses_dot_shape or jit_bad:
            cat = "symbolic_or_jit_violation"
        elif require_guard and not has_guard:
            cat = "missing_guard"
        else:
            cat = "contract_violation"
        return GateResult("gate1_lint", False, cat, errors)

    return GateResult("gate1_lint", True, "ok", ["All Gate-1 contract checks passed."] + sorted(set(shape_warnings)))


def _make_inputs(rng: np.random.Generator, arity: int, shape: Tuple[int, ...], dtype: Any, mode: str) -> List[np.ndarray]:
    outs: List[np.ndarray] = []
    for _ in range(arity):
        if mode == "random":
            arr = rng.integers(-5, 6, size=shape).astype(dtype) if np.issubdtype(dtype, np.integer) else rng.uniform(-3.0, 3.0, size=shape).astype(dtype)
        elif mode == "zeros":
            arr = np.zeros(shape, dtype=dtype)
        elif mode == "constant":
            arr = np.full(shape, 2.5 if not np.issubdtype(dtype, np.integer) else 2, dtype=dtype)
        else:
            arr = np.array([0.0, -0.0, 1.0, -1.0, 10.0, -10.0, np.nan, np.inf, -np.inf], dtype=dtype)
        outs.append(arr)
    return outs


def verify_op_callable(
    op_name: str,
    candidate_fn: Callable[..., Any],
    ref_fn: Callable[..., Any],
    source_code: Optional[str] = None,
    arity: int = 1,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    differentiable: bool = True,
    float_output: bool = True,
    test_special_floats: bool = True,
    require_guard: bool = True,
    native_fn: Optional[Callable[..., Any]] = None,
) -> VerificationReport:
    """Runs Gates 1-5 on an imported candidate callable under the active Keras 3 backend.

    native_fn (Claude, 2026-12-08): the backend-native implementation of the same op
    (e.g. backend.ops.numpy.fmax), when one exists. If given, Gate 4 checks the
    candidate output dtype equals the native output dtype (Keras dtype rules are
    op-specific: fmax/fmin/fmod keep ints), and Gate 3 only flags NaN gradients
    where the native gradient is finite (cbrt/fmod are legitimately undefined at 0).
    Calibrated on merged helpers: without native_fn, Gates 3/4 reject 5 of 14."""
    from keras.src import backend
    from keras.src.backend import config
    from keras.src.backend.common import standardize_dtype  # fixed: not on keras.src.backend in master

    gates: List[GateResult] = []
    has_spec = False
    if source_code is not None:
        code, spec_text = extract_code_and_spec(source_code)
        has_spec = spec_text is not None
        g1 = run_gate1_lint(code, op_name=op_name, require_guard=require_guard)
        gates.append(g1)
        if not g1.passed:
            return VerificationReport(op_name, False, [g1.gate], g1.category, gates, has_spec)

    config._set_use_backend_agnostic_ops(True)
    bname = backend.backend()
    rng = np.random.default_rng(42)

    # Gate 2: Forward Parity
    g2_err: List[str] = []
    cases = [((4, 3), np.float32, "random"), ((2, 3, 2), np.float32, "random"), ((4,), np.float32, "zeros"), ((4,), np.float32, "constant")]
    if test_special_floats:
        cases.append(((9,), np.float32, "edge_special"))
    for shape, dt, mode in cases:
        np_ins = _make_inputs(rng, arity, shape, dt, mode)
        try:
            exp = np.asarray(ref_fn(*np_ins))
            act = np.asarray(backend.ops.convert_to_numpy(candidate_fn(*[backend.ops.convert_to_tensor(a) for a in np_ins])))
            if exp.shape != act.shape:
                g2_err.append(f"[{bname}] Shape mismatch ({mode}): {exp.shape} vs {act.shape}")
            elif not np.allclose(act, exp, rtol=rtol, atol=atol, equal_nan=True):
                g2_err.append(f"[{bname}] Value mismatch ({mode}, {shape}): max_diff={float(np.nanmax(np.abs(act - exp))):.3e}")
        except Exception as exc:
            g2_err.append(f"[{bname}] Runtime error ({mode}, {shape}): {exc}")
    gates.append(GateResult("gate2_forward", len(g2_err) == 0, "ok" if not g2_err else "forward_mismatch", g2_err or [f"[{bname}] Forward passed."]))

    # Gate 4: Keras Dtype Promotion
    g4_err: List[str] = []
    floatx = config.floatx()  # fixed: keras.src.backend has no floatx()
    dts = ["float16", "float32", "int32", "int64"] + (["bfloat16"] if bname in ("jax", "torch") else [])
    for dt_name in dts:
        try:
            if dt_name == "bfloat16":
                raw = rng.uniform(-2.0, 2.0, size=(3, 3)).astype(np.float32)
                k_ins = [backend.ops.cast(backend.ops.convert_to_tensor(raw), "bfloat16") for _ in range(arity)]
                out_dt = standardize_dtype(candidate_fn(*k_ins).dtype)
                exp_bf = standardize_dtype(native_fn(*k_ins).dtype) if native_fn is not None else "bfloat16"
                if out_dt != exp_bf:
                    g4_err.append(f"[{bname}] bfloat16 not preserved: {out_dt}")
            else:
                k_ins = [backend.ops.convert_to_tensor(a) for a in _make_inputs(rng, arity, (3, 3), getattr(np, dt_name), "random")]
                out_dt = standardize_dtype(candidate_fn(*k_ins).dtype)
                if native_fn is not None:
                    nat_dt = standardize_dtype(native_fn(*k_ins).dtype)
                    if out_dt != nat_dt:
                        g4_err.append(f"[{bname}] {dt_name} -> {out_dt}, native op gives {nat_dt}")
                elif dt_name == "float16" and out_dt != "float16":
                    g4_err.append(f"[{bname}] float16 upcast bug: {out_dt}")
                elif dt_name == "int64" and float_output and out_dt != floatx:
                    g4_err.append(f"[{bname}] int64 -> {out_dt}, expected floatx={floatx}")
        except Exception as exc:
            g4_err.append(f"[{bname}] Dtype {dt_name} error: {exc}")
    gates.append(GateResult("gate4_dtype", len(g4_err) == 0, "ok" if not g4_err else "dtype_promotion_error", g4_err or [f"[{bname}] Dtype checks passed."]))

    # Gate 3 (Autodiff zero-NaN) & Gate 5 (JAX JIT)
    if bname == "jax":
        import jax
        import jax.numpy as jnp

        g5_err: List[str] = []
        try:
            j_ins = [jnp.array(a) for a in _make_inputs(rng, arity, (4, 3), np.float32, "random")]
            j_out = np.asarray(jax.jit(candidate_fn)(*j_ins))
            e_out = np.asarray(ref_fn(*[np.asarray(x) for x in j_ins]))
            if not np.allclose(j_out, e_out, rtol=rtol, atol=atol, equal_nan=True):
                g5_err.append("[jax] jax.jit diverged from reference.")
        except Exception as exc:
            g5_err.append(f"[jax] jax.jit failed: {exc}")
        gates.append(GateResult("gate5_jit", len(g5_err) == 0, "ok" if not g5_err else "jit_compile_error", g5_err or ["[jax] JIT passed."]))

        if differentiable:
            g3_err: List[str] = []
            try:
                grad_fn = jax.grad(lambda *xs: jnp.sum(candidate_fn(*xs)), argnums=tuple(range(arity)))
                nat_grad_fn = (jax.grad(lambda *xs: jnp.sum(native_fn(*xs)), argnums=tuple(range(arity)))
                               if native_fn is not None else None)
                for label, mode in [("zeros_boundary", "zeros"), ("random", "random")]:
                    ins = [jnp.array(a) for a in _make_inputs(rng, arity, (4,), np.float32, mode)]
                    grads = grad_fn(*ins)
                    nat_grads = nat_grad_fn(*ins) if nat_grad_fn is not None else [None] * arity
                    for idx, (g, ng) in enumerate(zip(grads, nat_grads)):
                        if ng is not None:
                            # with a reference: any non-finite (NaN or inf) gradient where the reference's is finite
                            bad = ~np.isfinite(np.asarray(g)) & np.isfinite(np.asarray(ng))
                        else:
                            bad = np.isnan(np.asarray(g))
                        if np.any(bad):
                            g3_err.append(f"[jax] non-finite grad at {label} (arg {idx}) where the reference is finite or no reference given — missing double-where guard.")
            except Exception as exc:
                g3_err.append(f"[jax] Autodiff failed: {exc}")
            gates.append(GateResult("gate3_autodiff", len(g3_err) == 0, "ok" if not g3_err else "autodiff_nan_or_error", g3_err or ["[jax] Autodiff passed."]))

    failed = [g for g in gates if not g.passed]
    return VerificationReport(op_name, len(failed) == 0, [g.gate for g in failed], failed[0].category if failed else "ok", gates, has_spec)


def _run_self_test() -> int:
    good = (
        "<spec>\n- Dtype: int64 -> floatx; preserve fp16/bf16.\n- Autodiff: double-where on x == 0.\n</spec>\n"
        "```python\ndef _sinc(x):\n"
        '    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sinc"):\n'
        "        return backend.ops.numpy.sinc(x)\n"
        "    x = backend.ops.cast(backend.ops.convert_to_tensor(x), dtypes.result_type(x.dtype, float))\n"
        "    pi_x = backend.ops.numpy.multiply(x, 3.141592653589793)\n"
        "    is_zero = backend.ops.numpy.equal(x, 0)\n"
        "    safe = backend.ops.numpy.where(is_zero, 1.0, pi_x)\n"
        "    return backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(x), backend.ops.numpy.divide(backend.ops.numpy.sin(safe), safe))\n```"
    )
    bad_api = "```python\nimport keras.ops as ops\ndef _sinc(x):\n    return ops.sin(x)\n```"
    bad_shape = '```python\ndef _trace(x):\n    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "trace"):\n        return backend.ops.numpy.trace(x)\n    return backend.ops.numpy.ones(x.shape)\n```'

    c1, s1 = extract_code_and_spec(good)
    assert run_gate1_lint(c1, "sinc").passed and s1 is not None
    assert run_gate1_lint(extract_code_and_spec(bad_api)[0], "sinc").category == "contract_violation_api"
    assert run_gate1_lint(extract_code_and_spec(bad_shape)[0], "trace").category == "symbolic_or_jit_violation"
    print("[PASS] op_gate_checks.py self-test succeeded (3/3 contract assertions passed).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="5-Gate Verification Library for Keras 3 backend-agnostic ops.")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--lint-file", type=Path)
    parser.add_argument("--op-name", type=str)
    parser.add_argument("--no-require-guard", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return _run_self_test()
    if not args.lint_file or not args.op_name:
        parser.error("--lint-file and --op-name required unless --self-test.")
    code, spec = extract_code_and_spec(args.lint_file.read_text(encoding="utf-8"))
    res = run_gate1_lint(code, args.op_name, require_guard=not args.no_require_guard)
    print(json.dumps({"op_name": args.op_name, "has_spec": spec is not None, **asdict(res)}, indent=2))
    return 0 if res.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())