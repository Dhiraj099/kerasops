"""Curated synthetic Keras 3 backend-agnostic op catalog — Run-3 / v4 Batch (70 tasks).

Targets held-out v1 error-analysis groups (never inspecting Keras-op failures):
  - Family A: Boundary-singularity tasks with double-`where` guards on the exact singular
    sub-expression (40 tasks):
      * A1: fractional powers x**p with 0 < p < 1 on nonneg/unit (8 tasks)
      * A2: sqrt(c * x) and scaled-root forms on nonneg/unit (8 tasks)
      * A3: square roots of positive-definite quadratic forms hitting 0 at origin (8 tasks)
      * A4: ratios with a reduction (sum or mean) as the denominator (8 tasks)
      * A5: guards on a combined quantity (a - b, a*b - 1, 2*a + 3*b, etc.) (8 tasks)
  - Family B: Unit-rescale tasks where the docstring states raw units/formulas and the
    reference + code apply the exact documented unit-conversion constants (30 tasks).
"""

TASKS = [
    # =========================================================================
    # FAMILY A1: Fractional powers x**p with 0 < p < 1 (8 tasks)
    # =========================================================================
    dict(
        name="gamma_curve_p35", module="numpy", signature="x", arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Shifted fractional power curve `log1p(x**0.35)` for `x > 0`, returning `0.0` at `x == 0` with finite gradients.\n\n"
                  "Arguments:\n    x: Non-negative input tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(x > 0.0, np.log1p(np.power(np.where(x > 0.0, x, 1.0), 0.35)), 0.0)",
        spec="- Dtype: `dtypes.promote_to_float_dtype(x.dtype)`.\n- Singular derivative at `x == 0`: uses double-`where` guard.",
        code='''def _gamma_curve_p35(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "gamma_curve_p35"):
        return backend.ops.numpy.gamma_curve_p35(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    is_valid = backend.ops.numpy.greater(x, 0.0)
    clamped_input = backend.ops.numpy.where(is_valid, x, backend.ops.numpy.ones_like(x))
    out = backend.ops.numpy.log1p(backend.ops.numpy.power(clamped_input, 0.35))
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),
    dict(
        name="concave_damped_p25", module="numpy", signature="x", arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Damped quarter-root curve `x**0.25 / (1 + 0.5 * x)` for `x > 0`, returning `0.0` at `x == 0`.\n\n"
                  "Arguments:\n    x: Non-negative input tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(x > 0.0, np.power(np.where(x > 0.0, x, 1.0), 0.25) / (1.0 + 0.5 * x), 0.0)",
        spec="- Dtype: `dtypes.promote_to_float_dtype(x.dtype)`.\n- Singular derivative at `x == 0`: uses double-`where` guard.",
        code='''def _concave_damped_p25(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "concave_damped_p25"):
        return backend.ops.numpy.concave_damped_p25(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    is_valid = backend.ops.numpy.greater(x, 0.0)
    clamped_input = backend.ops.numpy.where(is_valid, x, backend.ops.numpy.ones_like(x))
    out = backend.ops.numpy.divide(backend.ops.numpy.power(clamped_input, 0.25), backend.ops.numpy.add(1.0, backend.ops.numpy.multiply(0.5, clamped_input)))
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),
    dict(
        name="sublinear_gain_p60", module="numpy", signature="x", arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Saturating sublinear gain `tanh(1.5 * x**0.6)` for `x > 0`, returning `0.0` at `x == 0`.\n\n"
                  "Arguments:\n    x: Non-negative input tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(x > 0.0, np.tanh(1.5 * np.power(np.where(x > 0.0, x, 1.0), 0.6)), 0.0)",
        spec="- Dtype: `dtypes.promote_to_float_dtype(x.dtype)`.\n- Singular derivative at `x == 0`: uses double-`where` guard.",
        code='''def _sublinear_gain_p60(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sublinear_gain_p60"):
        return backend.ops.numpy.sublinear_gain_p60(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    is_valid = backend.ops.numpy.greater(x, 0.0)
    clamped_input = backend.ops.numpy.where(is_valid, x, backend.ops.numpy.ones_like(x))
    out = backend.ops.numpy.tanh(backend.ops.numpy.multiply(1.5, backend.ops.numpy.power(clamped_input, 0.6)))
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),
    dict(
        name="root_compress_p45", module="numpy", signature="x", arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Bounded fractional compression `x**0.45 / (1 + x**0.45)` for `x > 0`, returning `0.0` at `x == 0`.\n\n"
                  "Arguments:\n    x: Non-negative input tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(x > 0.0, np.power(np.where(x > 0.0, x, 1.0), 0.45) / (1.0 + np.power(np.where(x > 0.0, x, 1.0), 0.45)), 0.0)",
        spec="- Dtype: `dtypes.promote_to_float_dtype(x.dtype)`.\n- Singular derivative at `x == 0`: uses double-`where` guard.",
        code='''def _root_compress_p45(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "root_compress_p45"):
        return backend.ops.numpy.root_compress_p45(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    is_valid = backend.ops.numpy.greater(x, 0.0)
    clamped_input = backend.ops.numpy.where(is_valid, x, backend.ops.numpy.ones_like(x))
    p = backend.ops.numpy.power(clamped_input, 0.45)
    out = backend.ops.numpy.divide(p, backend.ops.numpy.add(1.0, p))
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),
    dict(
        name="scaled_frac_linear_p70", module="numpy", signature="x", arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Mixed power-linear response `2.5 * x**0.7 + 0.5 * x` for `x > 0`, returning `0.0` at `x == 0`.\n\n"
                  "Arguments:\n    x: Non-negative input tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(x > 0.0, 2.5 * np.power(np.where(x > 0.0, x, 1.0), 0.7) + 0.5 * x, 0.0)",
        spec="- Dtype: `dtypes.promote_to_float_dtype(x.dtype)`.\n- Singular derivative at `x == 0`: uses double-`where` guard.",
        code='''def _scaled_frac_linear_p70(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "scaled_frac_linear_p70"):
        return backend.ops.numpy.scaled_frac_linear_p70(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    is_valid = backend.ops.numpy.greater(x, 0.0)
    clamped_input = backend.ops.numpy.where(is_valid, x, backend.ops.numpy.ones_like(x))
    out = backend.ops.numpy.add(backend.ops.numpy.multiply(2.5, backend.ops.numpy.power(clamped_input, 0.7)), backend.ops.numpy.multiply(0.5, clamped_input))
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),
    dict(
        name="unit_concave_warp_p30", module="numpy", signature="u", arity=1, domain="unit",
        differentiable=True, float_output=True,
        docstring="Unit-interval concave warp `u**0.3 * (1 - u)` for `u > 0`, returning `0.0` at `u == 0`.\n\n"
                  "Arguments:\n    u: Input tensor in [0, 1).\n\nReturns:\n    Output tensor.",
        ref="np.where(x > 0.0, np.power(np.where(x > 0.0, x, 1.0), 0.3) * (1.0 - x), 0.0)",
        spec="- Dtype: `dtypes.promote_to_float_dtype(u.dtype)`.\n- Singular derivative at `u == 0`: uses double-`where` guard.",
        code='''def _unit_concave_warp_p30(u):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "unit_concave_warp_p30"):
        return backend.ops.numpy.unit_concave_warp_p30(u)
    u = backend.ops.convert_to_tensor(u)
    dtype = dtypes.promote_to_float_dtype(u.dtype)
    u = backend.ops.cast(u, dtype)
    is_valid = backend.ops.numpy.greater(u, 0.0)
    clamped_u = backend.ops.numpy.where(is_valid, u, backend.ops.numpy.ones_like(u))
    out = backend.ops.numpy.multiply(backend.ops.numpy.power(clamped_u, 0.3), backend.ops.numpy.subtract(1.0, clamped_u))
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),
    dict(
        name="dual_frac_blend_p80", module="numpy", signature="a, b", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Average of 0.8-powers `0.5 * (a**0.8 + b**0.8)`, guarding both `a == 0` and `b == 0`.\n\n"
                  "Arguments:\n    a: First non-negative tensor.\n    b: Second non-negative tensor.\n\nReturns:\n    Output tensor.",
        ref="0.5 * (np.where(x > 0.0, np.power(np.where(x > 0.0, x, 1.0), 0.8), 0.0) + np.where(y > 0.0, np.power(np.where(y > 0.0, y, 1.0), 0.8), 0.0))",
        spec="- Dtype: `dtypes.result_type(a, b)` promoted to float.\n- Guards `a == 0` and `b == 0` independently with double-`where`.",
        code='''def _dual_frac_blend_p80(a, b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "dual_frac_blend_p80"):
        return backend.ops.numpy.dual_frac_blend_p80(a, b)
    a = backend.ops.convert_to_tensor(a)
    b = backend.ops.convert_to_tensor(b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(a.dtype, b.dtype))
    a = backend.ops.cast(a, dtype)
    b = backend.ops.cast(b, dtype)
    pa = backend.ops.numpy.greater(a, 0.0)
    pb = backend.ops.numpy.greater(b, 0.0)
    va = backend.ops.numpy.where(pa, backend.ops.numpy.power(backend.ops.numpy.where(pa, a, backend.ops.numpy.ones_like(a)), 0.8), backend.ops.numpy.zeros_like(a))
    vb = backend.ops.numpy.where(pb, backend.ops.numpy.power(backend.ops.numpy.where(pb, b, backend.ops.numpy.ones_like(b)), 0.8), backend.ops.numpy.zeros_like(b))
    return backend.ops.numpy.multiply(0.5, backend.ops.numpy.add(va, vb))''',
    ),
    dict(
        name="frac_power_ratio_p55", module="numpy", signature="a, b", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Fractional power scaled by denominator `a**0.55 / (1 + b)` for `a > 0`, returning `0.0` at `a == 0`.\n\n"
                  "Arguments:\n    a: Non-negative numerator tensor.\n    b: Non-negative denominator offset tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(x > 0.0, np.power(np.where(x > 0.0, x, 1.0), 0.55) / (1.0 + y), 0.0)",
        spec="- Dtype: `dtypes.result_type(a, b)` promoted to float.\n- Singular derivative at `a == 0`: uses double-`where` guard.",
        code='''def _frac_power_ratio_p55(a, b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "frac_power_ratio_p55"):
        return backend.ops.numpy.frac_power_ratio_p55(a, b)
    a = backend.ops.convert_to_tensor(a)
    b = backend.ops.convert_to_tensor(b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(a.dtype, b.dtype))
    a = backend.ops.cast(a, dtype)
    b = backend.ops.cast(b, dtype)
    is_valid = backend.ops.numpy.greater(a, 0.0)
    clamped_lhs = backend.ops.numpy.where(is_valid, a, backend.ops.numpy.ones_like(a))
    out = backend.ops.numpy.divide(backend.ops.numpy.power(clamped_lhs, 0.55), backend.ops.numpy.add(1.0, b))
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),

    # =========================================================================
    # FAMILY A2: sqrt(c * x) and scaled-root forms (8 tasks)
    # =========================================================================
    dict(
        name="sqrt_scaled_32x", module="numpy", signature="x", arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Rational scaled root `sqrt(3.2 * x) / (1 + x)` for `x > 0`, returning `0.0` at `x == 0` with finite gradients.\n\n"
                  "Arguments:\n    x: Non-negative input tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(x > 0.0, np.sqrt(3.2 * np.where(x > 0.0, x, 1.0)) / (1.0 + x), 0.0)",
        spec="- Dtype: `dtypes.promote_to_float_dtype(x.dtype)`.\n- Singular derivative at `x == 0`: uses double-`where` guard.",
        code='''def _sqrt_scaled_32x(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sqrt_scaled_32x"):
        return backend.ops.numpy.sqrt_scaled_32x(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    is_valid = backend.ops.numpy.greater(x, 0.0)
    clamped_input = backend.ops.numpy.where(is_valid, x, backend.ops.numpy.ones_like(x))
    out = backend.ops.numpy.divide(backend.ops.numpy.sqrt(backend.ops.numpy.multiply(3.2, clamped_input)), backend.ops.numpy.add(1.0, clamped_input))
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),
    dict(
        name="sqrt_scaled_linear_mix", module="numpy", signature="x", arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Root-plus-linear blend `sqrt(5.0 * x) + 0.25 * x` for `x > 0`, returning `0.0` at `x == 0`.\n\n"
                  "Arguments:\n    x: Non-negative input tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(x > 0.0, np.sqrt(5.0 * np.where(x > 0.0, x, 1.0)) + 0.25 * x, 0.0)",
        spec="- Dtype: `dtypes.promote_to_float_dtype(x.dtype)`.\n- Singular derivative at `x == 0`: uses double-`where` guard.",
        code='''def _sqrt_scaled_linear_mix(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sqrt_scaled_linear_mix"):
        return backend.ops.numpy.sqrt_scaled_linear_mix(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    is_valid = backend.ops.numpy.greater(x, 0.0)
    clamped_input = backend.ops.numpy.where(is_valid, x, backend.ops.numpy.ones_like(x))
    out = backend.ops.numpy.add(backend.ops.numpy.sqrt(backend.ops.numpy.multiply(5.0, clamped_input)), backend.ops.numpy.multiply(0.25, clamped_input))
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),
    dict(
        name="sqrt_damped_exp", module="numpy", signature="x", arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Exponentially damped root `sqrt(2.5 * x) * exp(-0.4 * x)` for `x > 0`, returning `0.0` at `x == 0`.\n\n"
                  "Arguments:\n    x: Non-negative input tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(x > 0.0, np.sqrt(2.5 * np.where(x > 0.0, x, 1.0)) * np.exp(-0.4 * x), 0.0)",
        spec="- Dtype: `dtypes.promote_to_float_dtype(x.dtype)`.\n- Singular derivative at `x == 0`: uses double-`where` guard.",
        code='''def _sqrt_damped_exp(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sqrt_damped_exp"):
        return backend.ops.numpy.sqrt_damped_exp(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    is_valid = backend.ops.numpy.greater(x, 0.0)
    clamped_input = backend.ops.numpy.where(is_valid, x, backend.ops.numpy.ones_like(x))
    out = backend.ops.numpy.multiply(backend.ops.numpy.sqrt(backend.ops.numpy.multiply(2.5, clamped_input)), backend.ops.numpy.exp(backend.ops.numpy.multiply(-0.4, clamped_input)))
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),
    dict(
        name="sqrt_product_scaled", module="numpy", signature="a, b", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Scaled geometric product `sqrt(6.0 * a * b)` for `a * b > 0`, returning `0.0` when `a * b == 0`.\n\n"
                  "Arguments:\n    a: First non-negative tensor.\n    b: Second non-negative tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where((x * y) > 0.0, np.sqrt(6.0 * np.where((x * y) > 0.0, x * y, 1.0)), 0.0)",
        spec="- Dtype: `dtypes.result_type(a, b)` promoted to float.\n- Singular derivative when `a * b == 0`: guards the product `a * b` with double-`where`.",
        code='''def _sqrt_product_scaled(a, b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sqrt_product_scaled"):
        return backend.ops.numpy.sqrt_product_scaled(a, b)
    a = backend.ops.convert_to_tensor(a)
    b = backend.ops.convert_to_tensor(b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(a.dtype, b.dtype))
    a = backend.ops.cast(a, dtype)
    b = backend.ops.cast(b, dtype)
    prod = backend.ops.numpy.multiply(a, b)
    is_valid = backend.ops.numpy.greater(prod, 0.0)
    clamped_prod = backend.ops.numpy.where(is_valid, prod, backend.ops.numpy.ones_like(prod))
    out = backend.ops.numpy.sqrt(backend.ops.numpy.multiply(6.0, clamped_prod))
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),
    dict(
        name="sqrt_log1p_scaled", module="numpy", signature="x", arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Log-compressed root `log1p(sqrt(4.5 * x))` for `x > 0`, returning `0.0` at `x == 0`.\n\n"
                  "Arguments:\n    x: Non-negative input tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(x > 0.0, np.log1p(np.sqrt(4.5 * np.where(x > 0.0, x, 1.0))), 0.0)",
        spec="- Dtype: `dtypes.promote_to_float_dtype(x.dtype)`.\n- Singular derivative at `x == 0`: uses double-`where` guard.",
        code='''def _sqrt_log1p_scaled(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sqrt_log1p_scaled"):
        return backend.ops.numpy.sqrt_log1p_scaled(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    is_valid = backend.ops.numpy.greater(x, 0.0)
    clamped_input = backend.ops.numpy.where(is_valid, x, backend.ops.numpy.ones_like(x))
    out = backend.ops.numpy.log1p(backend.ops.numpy.sqrt(backend.ops.numpy.multiply(4.5, clamped_input)))
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),
    dict(
        name="sqrt_tanh_envelope", module="numpy", signature="x", arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Hyperbolic-tangent root envelope `tanh(sqrt(1.8 * x))` for `x > 0`, returning `0.0` at `x == 0`.\n\n"
                  "Arguments:\n    x: Non-negative input tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(x > 0.0, np.tanh(np.sqrt(1.8 * np.where(x > 0.0, x, 1.0))), 0.0)",
        spec="- Dtype: `dtypes.promote_to_float_dtype(x.dtype)`.\n- Singular derivative at `x == 0`: uses double-`where` guard.",
        code='''def _sqrt_tanh_envelope(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sqrt_tanh_envelope"):
        return backend.ops.numpy.sqrt_tanh_envelope(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    is_valid = backend.ops.numpy.greater(x, 0.0)
    clamped_input = backend.ops.numpy.where(is_valid, x, backend.ops.numpy.ones_like(x))
    out = backend.ops.numpy.tanh(backend.ops.numpy.sqrt(backend.ops.numpy.multiply(1.8, clamped_input)))
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),
    dict(
        name="sqrt_weighted_sum_pos", module="numpy", signature="a, b", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Square root of weighted non-negative sum `sqrt(2.0 * a + 3.0 * b)`, returning `0.0` at `(0, 0)`.\n\n"
                  "Arguments:\n    a: First non-negative tensor.\n    b: Second non-negative tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where((2.0 * x + 3.0 * y) > 0.0, np.sqrt(np.where((2.0 * x + 3.0 * y) > 0.0, 2.0 * x + 3.0 * y, 1.0)), 0.0)",
        spec="- Dtype: `dtypes.result_type(a, b)` promoted to float.\n- Singular at `(0, 0)`: guards `2*a + 3*b` with double-`where`.",
        code='''def _sqrt_weighted_sum_pos(a, b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sqrt_weighted_sum_pos"):
        return backend.ops.numpy.sqrt_weighted_sum_pos(a, b)
    a = backend.ops.convert_to_tensor(a)
    b = backend.ops.convert_to_tensor(b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(a.dtype, b.dtype))
    a = backend.ops.cast(a, dtype)
    b = backend.ops.cast(b, dtype)
    s = backend.ops.numpy.add(backend.ops.numpy.multiply(2.0, a), backend.ops.numpy.multiply(3.0, b))
    is_valid = backend.ops.numpy.greater(s, 0.0)
    clamped_sum = backend.ops.numpy.where(is_valid, s, backend.ops.numpy.ones_like(s))
    return backend.ops.numpy.where(is_valid, backend.ops.numpy.sqrt(clamped_sum), backend.ops.numpy.zeros_like(clamped_sum))''',
    ),
    dict(
        name="sqrt_unit_taper", module="numpy", signature="u", arity=1, domain="unit",
        differentiable=True, float_output=True,
        docstring="Tapered root on unit domain `sqrt(7.5 * u) * (1 - 0.5 * u)` for `u > 0`, returning `0.0` at `u == 0`.\n\n"
                  "Arguments:\n    u: Input tensor in [0, 1).\n\nReturns:\n    Output tensor.",
        ref="np.where(x > 0.0, np.sqrt(7.5 * np.where(x > 0.0, x, 1.0)) * (1.0 - 0.5 * x), 0.0)",
        spec="- Dtype: `dtypes.promote_to_float_dtype(u.dtype)`.\n- Singular derivative at `u == 0`: uses double-`where` guard.",
        code='''def _sqrt_unit_taper(u):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sqrt_unit_taper"):
        return backend.ops.numpy.sqrt_unit_taper(u)
    u = backend.ops.convert_to_tensor(u)
    dtype = dtypes.promote_to_float_dtype(u.dtype)
    u = backend.ops.cast(u, dtype)
    is_valid = backend.ops.numpy.greater(u, 0.0)
    clamped_u = backend.ops.numpy.where(is_valid, u, backend.ops.numpy.ones_like(u))
    out = backend.ops.numpy.multiply(backend.ops.numpy.sqrt(backend.ops.numpy.multiply(7.5, clamped_u)), backend.ops.numpy.subtract(1.0, backend.ops.numpy.multiply(0.5, clamped_u)))
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),

    # =========================================================================
    # FAMILY A3: Square roots of quadratic forms hitting 0 at origin (8 tasks)
    # =========================================================================
    dict(
        name="aniso_elliptic_radius", module="numpy", signature="a, b", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Anisotropic elliptic norm `sqrt(4 * a^2 + 9 * b^2)`, returning `0.0` at `(0, 0)` with finite gradients.\n\n"
                  "Arguments:\n    a: First coordinate tensor.\n    b: Second coordinate tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where((4.0 * np.square(x) + 9.0 * np.square(y)) > 0.0, np.sqrt(np.where((4.0 * np.square(x) + 9.0 * np.square(y)) > 0.0, 4.0 * np.square(x) + 9.0 * np.square(y), 1.0)), 0.0)",
        spec="- Dtype: `dtypes.result_type(a, b)` promoted to float.\n- Singular at `(0, 0)`: guards `4*a^2 + 9*b^2` with double-`where`.",
        code='''def _aniso_elliptic_radius(a, b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "aniso_elliptic_radius"):
        return backend.ops.numpy.aniso_elliptic_radius(a, b)
    a = backend.ops.convert_to_tensor(a)
    b = backend.ops.convert_to_tensor(b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(a.dtype, b.dtype))
    a = backend.ops.cast(a, dtype)
    b = backend.ops.cast(b, dtype)
    q = backend.ops.numpy.add(backend.ops.numpy.multiply(4.0, backend.ops.numpy.square(a)), backend.ops.numpy.multiply(9.0, backend.ops.numpy.square(b)))
    is_valid = backend.ops.numpy.greater(q, 0.0)
    clamped_quad = backend.ops.numpy.where(is_valid, q, backend.ops.numpy.ones_like(q))
    return backend.ops.numpy.where(is_valid, backend.ops.numpy.sqrt(clamped_quad), backend.ops.numpy.zeros_like(clamped_quad))''',
    ),
    dict(
        name="mahalanobis_2d_pos_cross", module="numpy", signature="a, b", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Positive-definite quadratic norm `sqrt(2*a^2 + 2*a*b + 5*b^2)`, returning `0.0` at `(0, 0)`.\n\n"
                  "Arguments:\n    a: First coordinate tensor.\n    b: Second coordinate tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where((2.0 * np.square(x) + 2.0 * x * y + 5.0 * np.square(y)) > 0.0, np.sqrt(np.where((2.0 * np.square(x) + 2.0 * x * y + 5.0 * np.square(y)) > 0.0, 2.0 * np.square(x) + 2.0 * x * y + 5.0 * np.square(y), 1.0)), 0.0)",
        spec="- Dtype: `dtypes.result_type(a, b)` promoted to float.\n- Singular at `(0, 0)`: guards the quadratic form with double-`where`.",
        code='''def _mahalanobis_2d_pos_cross(a, b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mahalanobis_2d_pos_cross"):
        return backend.ops.numpy.mahalanobis_2d_pos_cross(a, b)
    a = backend.ops.convert_to_tensor(a)
    b = backend.ops.convert_to_tensor(b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(a.dtype, b.dtype))
    a = backend.ops.cast(a, dtype)
    b = backend.ops.cast(b, dtype)
    q = backend.ops.numpy.add(backend.ops.numpy.add(backend.ops.numpy.multiply(2.0, backend.ops.numpy.square(a)), backend.ops.numpy.multiply(2.0, backend.ops.numpy.multiply(a, b))), backend.ops.numpy.multiply(5.0, backend.ops.numpy.square(b)))
    is_valid = backend.ops.numpy.greater(q, 0.0)
    clamped_quad = backend.ops.numpy.where(is_valid, q, backend.ops.numpy.ones_like(q))
    return backend.ops.numpy.where(is_valid, backend.ops.numpy.sqrt(clamped_quad), backend.ops.numpy.zeros_like(clamped_quad))''',
    ),
    dict(
        name="mahalanobis_2d_neg_cross", module="numpy", signature="u, v", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Correlated quadratic norm `sqrt(3*u^2 - 2*u*v + 3*v^2)`, returning `0.0` at `(0, 0)`.\n\n"
                  "Arguments:\n    u: First coordinate tensor.\n    v: Second coordinate tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where((3.0 * np.square(x) - 2.0 * x * y + 3.0 * np.square(y)) > 0.0, np.sqrt(np.where((3.0 * np.square(x) - 2.0 * x * y + 3.0 * np.square(y)) > 0.0, 3.0 * np.square(x) - 2.0 * x * y + 3.0 * np.square(y), 1.0)), 0.0)",
        spec="- Dtype: `dtypes.result_type(u, v)` promoted to float.\n- Singular at `(0, 0)`: guards the quadratic form with double-`where`.",
        code='''def _mahalanobis_2d_neg_cross(u, v):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mahalanobis_2d_neg_cross"):
        return backend.ops.numpy.mahalanobis_2d_neg_cross(u, v)
    u = backend.ops.convert_to_tensor(u)
    v = backend.ops.convert_to_tensor(v)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(u.dtype, v.dtype))
    u = backend.ops.cast(u, dtype)
    v = backend.ops.cast(v, dtype)
    quad_form = backend.ops.numpy.add(backend.ops.numpy.subtract(backend.ops.numpy.multiply(3.0, backend.ops.numpy.square(u)), backend.ops.numpy.multiply(2.0, backend.ops.numpy.multiply(u, v))), backend.ops.numpy.multiply(3.0, backend.ops.numpy.square(v)))
    is_valid = backend.ops.numpy.greater(quad_form, 0.0)
    clamped_quad = backend.ops.numpy.where(is_valid, quad_form, backend.ops.numpy.ones_like(quad_form))
    return backend.ops.numpy.where(is_valid, backend.ops.numpy.sqrt(clamped_quad), backend.ops.numpy.zeros_like(clamped_quad))''',
    ),
    dict(
        name="bounded_aniso_metric", module="numpy", signature="a, b", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Bounded anisotropic metric `sqrt(0.5*a^2 + 2.5*b^2) / (1 + |a| + |b|)`, returning `0.0` at `(0, 0)`.\n\n"
                  "Arguments:\n    a: First coordinate tensor.\n    b: Second coordinate tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where((0.5 * np.square(x) + 2.5 * np.square(y)) > 0.0, np.sqrt(np.where((0.5 * np.square(x) + 2.5 * np.square(y)) > 0.0, 0.5 * np.square(x) + 2.5 * np.square(y), 1.0)) / (1.0 + np.abs(x) + np.abs(y)), 0.0)",
        spec="- Dtype: `dtypes.result_type(a, b)` promoted to float.\n- Singular at `(0, 0)`: guards `0.5*a^2 + 2.5*b^2` with double-`where`.",
        code='''def _bounded_aniso_metric(a, b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "bounded_aniso_metric"):
        return backend.ops.numpy.bounded_aniso_metric(a, b)
    a = backend.ops.convert_to_tensor(a)
    b = backend.ops.convert_to_tensor(b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(a.dtype, b.dtype))
    a = backend.ops.cast(a, dtype)
    b = backend.ops.cast(b, dtype)
    q = backend.ops.numpy.add(backend.ops.numpy.multiply(0.5, backend.ops.numpy.square(a)), backend.ops.numpy.multiply(2.5, backend.ops.numpy.square(b)))
    is_valid = backend.ops.numpy.greater(q, 0.0)
    clamped_quad = backend.ops.numpy.where(is_valid, q, backend.ops.numpy.ones_like(q))
    den = backend.ops.numpy.add(1.0, backend.ops.numpy.add(backend.ops.numpy.abs(a), backend.ops.numpy.abs(b)))
    out = backend.ops.numpy.divide(backend.ops.numpy.sqrt(clamped_quad), den)
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),
    dict(
        name="quartic_root_elliptic", module="numpy", signature="a, b", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Quarter-power quadratic form `(a^2 + 4 * b^2)**0.25`, returning `0.0` at `(0, 0)`.\n\n"
                  "Arguments:\n    a: First coordinate tensor.\n    b: Second coordinate tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where((np.square(x) + 4.0 * np.square(y)) > 0.0, np.power(np.where((np.square(x) + 4.0 * np.square(y)) > 0.0, np.square(x) + 4.0 * np.square(y), 1.0), 0.25), 0.0)",
        spec="- Dtype: `dtypes.result_type(a, b)` promoted to float.\n- Singular at `(0, 0)`: guards `a^2 + 4*b^2` with double-`where`.",
        code='''def _quartic_root_elliptic(a, b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "quartic_root_elliptic"):
        return backend.ops.numpy.quartic_root_elliptic(a, b)
    a = backend.ops.convert_to_tensor(a)
    b = backend.ops.convert_to_tensor(b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(a.dtype, b.dtype))
    a = backend.ops.cast(a, dtype)
    b = backend.ops.cast(b, dtype)
    q = backend.ops.numpy.add(backend.ops.numpy.square(a), backend.ops.numpy.multiply(4.0, backend.ops.numpy.square(b)))
    is_valid = backend.ops.numpy.greater(q, 0.0)
    clamped_quad = backend.ops.numpy.where(is_valid, q, backend.ops.numpy.ones_like(q))
    return backend.ops.numpy.where(is_valid, backend.ops.numpy.power(clamped_quad, 0.25), backend.ops.numpy.zeros_like(clamped_quad))''',
    ),
    dict(
        name="rotated_axis_norm", module="numpy", signature="u, v", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Rotated quadratic norm `sqrt((u - v)^2 + 0.5 * (u + v)^2)`, returning `0.0` at `(0, 0)`.\n\n"
                  "Arguments:\n    u: First coordinate tensor.\n    v: Second coordinate tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where((np.square(x - y) + 0.5 * np.square(x + y)) > 0.0, np.sqrt(np.where((np.square(x - y) + 0.5 * np.square(x + y)) > 0.0, np.square(x - y) + 0.5 * np.square(x + y), 1.0)), 0.0)",
        spec="- Dtype: `dtypes.result_type(u, v)` promoted to float.\n- Singular at `(0, 0)`: guards the quadratic sum with double-`where`.",
        code='''def _rotated_axis_norm(u, v):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "rotated_axis_norm"):
        return backend.ops.numpy.rotated_axis_norm(u, v)
    u = backend.ops.convert_to_tensor(u)
    v = backend.ops.convert_to_tensor(v)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(u.dtype, v.dtype))
    u = backend.ops.cast(u, dtype)
    v = backend.ops.cast(v, dtype)
    quad_sum = backend.ops.numpy.add(backend.ops.numpy.square(backend.ops.numpy.subtract(u, v)), backend.ops.numpy.multiply(0.5, backend.ops.numpy.square(backend.ops.numpy.add(u, v))))
    is_valid = backend.ops.numpy.greater(quad_sum, 0.0)
    clamped_quad = backend.ops.numpy.where(is_valid, quad_sum, backend.ops.numpy.ones_like(quad_sum))
    return backend.ops.numpy.where(is_valid, backend.ops.numpy.sqrt(clamped_quad), backend.ops.numpy.zeros_like(clamped_quad))''',
    ),
    dict(
        name="elliptic_sine_wave", module="numpy", signature="a, b", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Radial elliptic sine wave `sin(sqrt(a^2 + 2 * b^2))`, guarding the origin `(0, 0)`.\n\n"
                  "Arguments:\n    a: First coordinate tensor.\n    b: Second coordinate tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where((np.square(x) + 2.0 * np.square(y)) > 0.0, np.sin(np.sqrt(np.where((np.square(x) + 2.0 * np.square(y)) > 0.0, np.square(x) + 2.0 * np.square(y), 1.0))), 0.0)",
        spec="- Dtype: `dtypes.result_type(a, b)` promoted to float.\n- Singular gradient of `sqrt` at `(0, 0)`: uses double-`where` guard.",
        code='''def _elliptic_sine_wave(a, b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "elliptic_sine_wave"):
        return backend.ops.numpy.elliptic_sine_wave(a, b)
    a = backend.ops.convert_to_tensor(a)
    b = backend.ops.convert_to_tensor(b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(a.dtype, b.dtype))
    a = backend.ops.cast(a, dtype)
    b = backend.ops.cast(b, dtype)
    q = backend.ops.numpy.add(backend.ops.numpy.square(a), backend.ops.numpy.multiply(2.0, backend.ops.numpy.square(b)))
    is_valid = backend.ops.numpy.greater(q, 0.0)
    clamped_quad = backend.ops.numpy.where(is_valid, q, backend.ops.numpy.ones_like(q))
    out = backend.ops.numpy.sin(backend.ops.numpy.sqrt(clamped_quad))
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),
    dict(
        name="aniso_laplace_kernel", module="numpy", signature="a, b", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Anisotropic exponential kernel `exp(-0.5 * sqrt(3 * a^2 + b^2))`, returning `1.0` at `(0, 0)`.\n\n"
                  "Arguments:\n    a: First coordinate tensor.\n    b: Second coordinate tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where((3.0 * np.square(x) + np.square(y)) > 0.0, np.exp(-0.5 * np.sqrt(np.where((3.0 * np.square(x) + np.square(y)) > 0.0, 3.0 * np.square(x) + np.square(y), 1.0))), 1.0)",
        spec="- Dtype: `dtypes.result_type(a, b)` promoted to float.\n- Singular gradient at `(0, 0)`: guards `3*a^2 + b^2` with double-`where` returning 1.0.",
        code='''def _aniso_laplace_kernel(a, b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "aniso_laplace_kernel"):
        return backend.ops.numpy.aniso_laplace_kernel(a, b)
    a = backend.ops.convert_to_tensor(a)
    b = backend.ops.convert_to_tensor(b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(a.dtype, b.dtype))
    a = backend.ops.cast(a, dtype)
    b = backend.ops.cast(b, dtype)
    q = backend.ops.numpy.add(backend.ops.numpy.multiply(3.0, backend.ops.numpy.square(a)), backend.ops.numpy.square(b))
    is_valid = backend.ops.numpy.greater(q, 0.0)
    clamped_quad = backend.ops.numpy.where(is_valid, q, backend.ops.numpy.ones_like(q))
    out = backend.ops.numpy.exp(backend.ops.numpy.multiply(-0.5, backend.ops.numpy.sqrt(clamped_quad)))
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.ones_like(out))''',
    ),

    # =========================================================================
    # FAMILY A4: Ratios with a reduction (sum or mean) as denominator (8 tasks)
    # =========================================================================
    dict(
        name="cube_abs_over_sum_sq", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Elementwise `|x|^3 / sum(x^2, axis=-1, keepdims=True)`, returning `0.0` where `sum(x^2) == 0`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(np.sum(np.square(x), axis=-1, keepdims=True) > 0.0, np.power(np.abs(x), 3.0) / np.where(np.sum(np.square(x), axis=-1, keepdims=True) > 0.0, np.sum(np.square(x), axis=-1, keepdims=True), 1.0), 0.0)",
        spec="- Dtype: `dtypes.promote_to_float_dtype(x.dtype)`.\n- Guards reduction denominator `sum(x^2, axis=-1, keepdims=True) > 0` with double-`where`.",
        code='''def _cube_abs_over_sum_sq(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "cube_abs_over_sum_sq"):
        return backend.ops.numpy.cube_abs_over_sum_sq(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    ax = backend.ops.numpy.abs(x)
    den = backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=-1, keepdims=True)
    is_valid = backend.ops.numpy.greater(den, 0.0)
    clamped_denom = backend.ops.numpy.where(is_valid, den, backend.ops.numpy.ones_like(den))
    num = backend.ops.numpy.multiply(ax, backend.ops.numpy.square(ax))
    out = backend.ops.numpy.divide(num, clamped_denom)
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),
    dict(
        name="max_sq_over_sum_abs", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Peak-squared to L1-sum ratio `max(x^2, axis=-1) / sum(|x|, axis=-1)`, returning `0.0` where `sum(|x|) == 0`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(np.sum(np.abs(x), axis=-1) > 0.0, np.max(np.square(x), axis=-1) / np.where(np.sum(np.abs(x), axis=-1) > 0.0, np.sum(np.abs(x), axis=-1), 1.0), 0.0)",
        spec="- Dtype: `dtypes.promote_to_float_dtype(x.dtype)`.\n- Guards `sum(|x|, axis=-1) > 0` with double-`where`.",
        code='''def _max_sq_over_sum_abs(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "max_sq_over_sum_abs"):
        return backend.ops.numpy.max_sq_over_sum_abs(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    num = backend.ops.numpy.max(backend.ops.numpy.square(x), axis=-1)
    den = backend.ops.numpy.sum(backend.ops.numpy.abs(x), axis=-1)
    is_valid = backend.ops.numpy.greater(den, 0.0)
    clamped_denom = backend.ops.numpy.where(is_valid, den, backend.ops.numpy.ones_like(den))
    out = backend.ops.numpy.divide(num, clamped_denom)
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),
    dict(
        name="mean_ratio_nonneg", module="numpy", signature="x", arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Mean-normalized profile `x / mean(x, axis=-1, keepdims=True)`, returning `0.0` where `mean(x) == 0`.\n\n"
                  "Arguments:\n    x: Non-negative input tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(np.mean(x, axis=-1, keepdims=True) > 0.0, x / np.where(np.mean(x, axis=-1, keepdims=True) > 0.0, np.mean(x, axis=-1, keepdims=True), 1.0), 0.0)",
        spec="- Dtype: `dtypes.promote_to_float_dtype(x.dtype)`.\n- Guards `mean(x, axis=-1, keepdims=True) > 0` with double-`where`.",
        code='''def _mean_ratio_nonneg(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mean_ratio_nonneg"):
        return backend.ops.numpy.mean_ratio_nonneg(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    m = backend.ops.numpy.mean(x, axis=-1, keepdims=True)
    is_valid = backend.ops.numpy.greater(m, 0.0)
    clamped_mean = backend.ops.numpy.where(is_valid, m, backend.ops.numpy.ones_like(m))
    out = backend.ops.numpy.divide(x, clamped_mean)
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),
    dict(
        name="gap_l1_over_sum_sq", module="numpy", signature="a, b", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Ratio `sum(|a - b|, axis=-1) / sum(a^2 + b^2, axis=-1)`, returning `0.0` when denominator is `0`.\n\n"
                  "Arguments:\n    a: First input tensor.\n    b: Second input tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(np.sum(np.square(x) + np.square(y), axis=-1) > 0.0, np.sum(np.abs(x - y), axis=-1) / np.where(np.sum(np.square(x) + np.square(y), axis=-1) > 0.0, np.sum(np.square(x) + np.square(y), axis=-1), 1.0), 0.0)",
        spec="- Dtype: `dtypes.result_type(a, b)` promoted to float.\n- Guards `sum(a^2 + b^2, axis=-1) > 0` with double-`where`.",
        code='''def _gap_l1_over_sum_sq(a, b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "gap_l1_over_sum_sq"):
        return backend.ops.numpy.gap_l1_over_sum_sq(a, b)
    a = backend.ops.convert_to_tensor(a)
    b = backend.ops.convert_to_tensor(b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(a.dtype, b.dtype))
    a = backend.ops.cast(a, dtype)
    b = backend.ops.cast(b, dtype)
    num = backend.ops.numpy.sum(backend.ops.numpy.abs(backend.ops.numpy.subtract(a, b)), axis=-1)
    den = backend.ops.numpy.sum(backend.ops.numpy.add(backend.ops.numpy.square(a), backend.ops.numpy.square(b)), axis=-1)
    is_valid = backend.ops.numpy.greater(den, 0.0)
    clamped_denom = backend.ops.numpy.where(is_valid, den, backend.ops.numpy.ones_like(den))
    out = backend.ops.numpy.divide(num, clamped_denom)
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),
    dict(
        name="peak_over_mean_abs", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Impulse factor `max(|x|, axis=-1) / mean(|x|, axis=-1)`, returning `0.0` where `mean(|x|) == 0`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(np.mean(np.abs(x), axis=-1) > 0.0, np.max(np.abs(x), axis=-1) / np.where(np.mean(np.abs(x), axis=-1) > 0.0, np.mean(np.abs(x), axis=-1), 1.0), 0.0)",
        spec="- Dtype: `dtypes.promote_to_float_dtype(x.dtype)`.\n- Guards `mean(|x|, axis=-1) > 0` with double-`where`.",
        code='''def _peak_over_mean_abs(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "peak_over_mean_abs"):
        return backend.ops.numpy.peak_over_mean_abs(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    ax = backend.ops.numpy.abs(x)
    num = backend.ops.numpy.max(ax, axis=-1)
    den = backend.ops.numpy.mean(ax, axis=-1)
    is_valid = backend.ops.numpy.greater(den, 0.0)
    clamped_denom = backend.ops.numpy.where(is_valid, den, backend.ops.numpy.ones_like(den))
    out = backend.ops.numpy.divide(num, clamped_denom)
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),
    dict(
        name="form_factor_rms_abs", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Waveform form factor `sqrt(mean(x^2, axis=-1)) / mean(|x|, axis=-1)`, returning `0.0` where `mean(|x|) == 0`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(np.mean(np.abs(x), axis=-1) > 0.0, np.sqrt(np.where(np.mean(np.square(x), axis=-1) > 0.0, np.mean(np.square(x), axis=-1), 1.0)) / np.where(np.mean(np.abs(x), axis=-1) > 0.0, np.mean(np.abs(x), axis=-1), 1.0), 0.0)",
        spec="- Dtype: `dtypes.promote_to_float_dtype(x.dtype)`.\n- Guards both `sqrt(mean(x^2))` and `mean(|x|)` with double-`where`.",
        code='''def _form_factor_rms_abs(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "form_factor_rms_abs"):
        return backend.ops.numpy.form_factor_rms_abs(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    ms = backend.ops.numpy.mean(backend.ops.numpy.square(x), axis=-1)
    ma = backend.ops.numpy.mean(backend.ops.numpy.abs(x), axis=-1)
    is_valid = backend.ops.numpy.greater(ma, 0.0)
    clamped_means = backend.ops.numpy.where(is_valid, ms, backend.ops.numpy.ones_like(ms))
    clamped_meana = backend.ops.numpy.where(is_valid, ma, backend.ops.numpy.ones_like(ma))
    out = backend.ops.numpy.divide(backend.ops.numpy.sqrt(clamped_means), clamped_meana)
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),
    dict(
        name="centered_mad_over_var", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Ratio of mean absolute deviation to variance `mean(|x - mu|, axis=-1) / mean((x - mu)^2, axis=-1)`, returning `0.0` where variance is `0`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(np.var(x, axis=-1) > 0.0, np.mean(np.abs(x - np.mean(x, axis=-1, keepdims=True)), axis=-1) / np.where(np.var(x, axis=-1) > 0.0, np.var(x, axis=-1), 1.0), 0.0)",
        spec="- Dtype: `dtypes.promote_to_float_dtype(x.dtype)`.\n- Guards `var > 0` with double-`where`.",
        code='''def _centered_mad_over_var(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "centered_mad_over_var"):
        return backend.ops.numpy.centered_mad_over_var(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    diff = backend.ops.numpy.subtract(x, backend.ops.numpy.mean(x, axis=-1, keepdims=True))
    mad = backend.ops.numpy.mean(backend.ops.numpy.abs(diff), axis=-1)
    var = backend.ops.numpy.mean(backend.ops.numpy.square(diff), axis=-1)
    is_valid = backend.ops.numpy.greater(var, 0.0)
    clamped_variance = backend.ops.numpy.where(is_valid, var, backend.ops.numpy.ones_like(var))
    out = backend.ops.numpy.divide(mad, clamped_variance)
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),
    dict(
        name="dual_dot_over_mean_sq", module="numpy", signature="a, b", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Normalized cross-energy `mean(a * b, axis=-1) / mean(a^2 + b^2, axis=-1)`, returning `0.0` when denominator is `0`.\n\n"
                  "Arguments:\n    a: First input tensor.\n    b: Second input tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(np.mean(np.square(x) + np.square(y), axis=-1) > 0.0, np.mean(x * y, axis=-1) / np.where(np.mean(np.square(x) + np.square(y), axis=-1) > 0.0, np.mean(np.square(x) + np.square(y), axis=-1), 1.0), 0.0)",
        spec="- Dtype: `dtypes.result_type(a, b)` promoted to float.\n- Guards `mean(a^2 + b^2, axis=-1) > 0` with double-`where`.",
        code='''def _dual_dot_over_mean_sq(a, b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "dual_dot_over_mean_sq"):
        return backend.ops.numpy.dual_dot_over_mean_sq(a, b)
    a = backend.ops.convert_to_tensor(a)
    b = backend.ops.convert_to_tensor(b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(a.dtype, b.dtype))
    a = backend.ops.cast(a, dtype)
    b = backend.ops.cast(b, dtype)
    num = backend.ops.numpy.mean(backend.ops.numpy.multiply(a, b), axis=-1)
    den = backend.ops.numpy.mean(backend.ops.numpy.add(backend.ops.numpy.square(a), backend.ops.numpy.square(b)), axis=-1)
    is_valid = backend.ops.numpy.greater(den, 0.0)
    clamped_denom = backend.ops.numpy.where(is_valid, den, backend.ops.numpy.ones_like(den))
    out = backend.ops.numpy.divide(num, clamped_denom)
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),

    # =========================================================================
    # FAMILY A5: Guards on a combined quantity (8 tasks)
    # =========================================================================
    dict(
        name="inv_difference_guard", module="numpy", signature="a, b", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Reciprocal difference `1 / (a - b)` when `a != b`, returning `0.0` where `a == b`.\n\n"
                  "Arguments:\n    a: First tensor.\n    b: Second tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where((x - y) != 0.0, 1.0 / np.where((x - y) != 0.0, x - y, 1.0), 0.0)",
        spec="- Dtype: `dtypes.result_type(a, b)` promoted to float.\n- Guards the combined denominator `a - b` with double-`where`.",
        code='''def _inv_difference_guard(a, b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "inv_difference_guard"):
        return backend.ops.numpy.inv_difference_guard(a, b)
    a = backend.ops.convert_to_tensor(a)
    b = backend.ops.convert_to_tensor(b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(a.dtype, b.dtype))
    a = backend.ops.cast(a, dtype)
    b = backend.ops.cast(b, dtype)
    diff = backend.ops.numpy.subtract(a, b)
    nonzero_mask = backend.ops.numpy.not_equal(diff, 0.0)
    clamped_delta = backend.ops.numpy.where(nonzero_mask, diff, backend.ops.numpy.ones_like(diff))
    out = backend.ops.numpy.divide(1.0, clamped_delta)
    return backend.ops.numpy.where(nonzero_mask, out, backend.ops.numpy.zeros_like(out))''',
    ),
    dict(
        name="sum_over_diff_guard", module="numpy", signature="a, b", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Ratio `(a + b) / (a - b)` when `a != b`, returning `0.0` where `a == b`.\n\n"
                  "Arguments:\n    a: First tensor.\n    b: Second tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where((x - y) != 0.0, (x + y) / np.where((x - y) != 0.0, x - y, 1.0), 0.0)",
        spec="- Dtype: `dtypes.result_type(a, b)` promoted to float.\n- Guards the combined denominator `a - b` with double-`where`.",
        code='''def _sum_over_diff_guard(a, b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sum_over_diff_guard"):
        return backend.ops.numpy.sum_over_diff_guard(a, b)
    a = backend.ops.convert_to_tensor(a)
    b = backend.ops.convert_to_tensor(b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(a.dtype, b.dtype))
    a = backend.ops.cast(a, dtype)
    b = backend.ops.cast(b, dtype)
    diff = backend.ops.numpy.subtract(a, b)
    nonzero_mask = backend.ops.numpy.not_equal(diff, 0.0)
    clamped_delta = backend.ops.numpy.where(nonzero_mask, diff, backend.ops.numpy.ones_like(diff))
    out = backend.ops.numpy.divide(backend.ops.numpy.add(a, b), clamped_delta)
    return backend.ops.numpy.where(nonzero_mask, out, backend.ops.numpy.zeros_like(out))''',
    ),
    dict(
        name="sqrt_excess_diff_guard", module="numpy", signature="a, b", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Square root of positive excess `sqrt(a - b)` when `a > b`, returning `0.0` when `a <= b`.\n\n"
                  "Arguments:\n    a: First tensor.\n    b: Second tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where((x - y) > 0.0, np.sqrt(np.where((x - y) > 0.0, x - y, 1.0)), 0.0)",
        spec="- Dtype: `dtypes.result_type(a, b)` promoted to float.\n- Guards `a - b > 0` with double-`where`.",
        code='''def _sqrt_excess_diff_guard(a, b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sqrt_excess_diff_guard"):
        return backend.ops.numpy.sqrt_excess_diff_guard(a, b)
    a = backend.ops.convert_to_tensor(a)
    b = backend.ops.convert_to_tensor(b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(a.dtype, b.dtype))
    a = backend.ops.cast(a, dtype)
    b = backend.ops.cast(b, dtype)
    diff = backend.ops.numpy.subtract(a, b)
    is_valid = backend.ops.numpy.greater(diff, 0.0)
    clamped_delta = backend.ops.numpy.where(is_valid, diff, backend.ops.numpy.ones_like(diff))
    return backend.ops.numpy.where(is_valid, backend.ops.numpy.sqrt(clamped_delta), backend.ops.numpy.zeros_like(clamped_delta))''',
    ),
    dict(
        name="log_ratio_gap_guard", module="numpy", signature="a, b", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Logarithmic slope `(log1p(a) - log1p(b)) / (a - b)` when `a != b`, returning `1 / (1 + a)` where `a == b`.\n\n"
                  "Arguments:\n    a: First non-negative tensor.\n    b: Second non-negative tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where((x - y) != 0.0, (np.log1p(x) - np.log1p(y)) / np.where((x - y) != 0.0, x - y, 1.0), 1.0 / (1.0 + x))",
        spec="- Dtype: `dtypes.result_type(a, b)` promoted to float.\n- Guards `a - b != 0` with double-`where` and exact limit `1 / (1 + a)`.",
        code='''def _log_ratio_gap_guard(a, b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "log_ratio_gap_guard"):
        return backend.ops.numpy.log_ratio_gap_guard(a, b)
    a = backend.ops.convert_to_tensor(a)
    b = backend.ops.convert_to_tensor(b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(a.dtype, b.dtype))
    a = backend.ops.cast(a, dtype)
    b = backend.ops.cast(b, dtype)
    diff = backend.ops.numpy.subtract(a, b)
    nonzero_mask = backend.ops.numpy.not_equal(diff, 0.0)
    clamped_delta = backend.ops.numpy.where(nonzero_mask, diff, backend.ops.numpy.ones_like(diff))
    out = backend.ops.numpy.divide(backend.ops.numpy.subtract(backend.ops.numpy.log1p(a), backend.ops.numpy.log1p(b)), clamped_delta)
    lim = backend.ops.numpy.divide(1.0, backend.ops.numpy.add(1.0, a))
    return backend.ops.numpy.where(nonzero_mask, out, lim)''',
    ),
    dict(
        name="prod_minus_one_inv", module="numpy", signature="a, b", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Combined-product ratio `(a + b) / (a * b - 1)` when `a * b != 1`, returning `0.0` where `a * b == 1`.\n\n"
                  "Arguments:\n    a: First positive tensor (>= 1).\n    b: Second positive tensor (>= 1).\n\nReturns:\n    Output tensor.",
        ref="np.where((x * y - 1.0) != 0.0, (x + y) / np.where((x * y - 1.0) != 0.0, x * y - 1.0, 1.0), 0.0)",
        spec="- Dtype: `dtypes.result_type(a, b)` promoted to float.\n- Guards `a * b - 1 != 0` (which hits 0 at `a = b = 1`) with double-`where`.",
        code='''def _prod_minus_one_inv(a, b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "prod_minus_one_inv"):
        return backend.ops.numpy.prod_minus_one_inv(a, b)
    a = backend.ops.convert_to_tensor(a)
    b = backend.ops.convert_to_tensor(b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(a.dtype, b.dtype))
    a = backend.ops.cast(a, dtype)
    b = backend.ops.cast(b, dtype)
    den = backend.ops.numpy.subtract(backend.ops.numpy.multiply(a, b), 1.0)
    nonzero_mask = backend.ops.numpy.not_equal(den, 0.0)
    clamped_denom = backend.ops.numpy.where(nonzero_mask, den, backend.ops.numpy.ones_like(den))
    out = backend.ops.numpy.divide(backend.ops.numpy.add(a, b), clamped_denom)
    return backend.ops.numpy.where(nonzero_mask, out, backend.ops.numpy.zeros_like(out))''',
    ),
    dict(
        name="sqrt_prod_minus_one", module="numpy", signature="u, v", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Square root of excess product `sqrt(u * v - 1)` when `u * v > 1`, returning `0.0` at `u * v <= 1`.\n\n"
                  "Arguments:\n    u: First positive tensor (>= 1).\n    v: Second positive tensor (>= 1).\n\nReturns:\n    Output tensor.",
        ref="np.where((x * y - 1.0) > 0.0, np.sqrt(np.where((x * y - 1.0) > 0.0, x * y - 1.0, 1.0)), 0.0)",
        spec="- Dtype: `dtypes.result_type(u, v)` promoted to float.\n- Guards `u * v - 1 > 0` with double-`where`.",
        code='''def _sqrt_prod_minus_one(u, v):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sqrt_prod_minus_one"):
        return backend.ops.numpy.sqrt_prod_minus_one(u, v)
    u = backend.ops.convert_to_tensor(u)
    v = backend.ops.convert_to_tensor(v)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(u.dtype, v.dtype))
    u = backend.ops.cast(u, dtype)
    v = backend.ops.cast(v, dtype)
    excess_val = backend.ops.numpy.subtract(backend.ops.numpy.multiply(u, v), 1.0)
    is_valid = backend.ops.numpy.greater(excess_val, 0.0)
    clamped_excess = backend.ops.numpy.where(is_valid, excess_val, backend.ops.numpy.ones_like(excess_val))
    return backend.ops.numpy.where(is_valid, backend.ops.numpy.sqrt(clamped_excess), backend.ops.numpy.zeros_like(clamped_excess))''',
    ),
    dict(
        name="weighted_sum_ratio_guard", module="numpy", signature="a, b", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Weighted difference ratio `(a^2 - b^2) / (2 * a + 3 * b)` when `2 * a + 3 * b > 0`, returning `0.0` at `(0, 0)`.\n\n"
                  "Arguments:\n    a: First non-negative tensor.\n    b: Second non-negative tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where((2.0 * x + 3.0 * y) > 0.0, (np.square(x) - np.square(y)) / np.where((2.0 * x + 3.0 * y) > 0.0, 2.0 * x + 3.0 * y, 1.0), 0.0)",
        spec="- Dtype: `dtypes.result_type(a, b)` promoted to float.\n- Guards `2*a + 3*b > 0` with double-`where`.",
        code='''def _weighted_sum_ratio_guard(a, b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "weighted_sum_ratio_guard"):
        return backend.ops.numpy.weighted_sum_ratio_guard(a, b)
    a = backend.ops.convert_to_tensor(a)
    b = backend.ops.convert_to_tensor(b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(a.dtype, b.dtype))
    a = backend.ops.cast(a, dtype)
    b = backend.ops.cast(b, dtype)
    den = backend.ops.numpy.add(backend.ops.numpy.multiply(2.0, a), backend.ops.numpy.multiply(3.0, b))
    is_valid = backend.ops.numpy.greater(den, 0.0)
    clamped_denom = backend.ops.numpy.where(is_valid, den, backend.ops.numpy.ones_like(den))
    num = backend.ops.numpy.subtract(backend.ops.numpy.square(a), backend.ops.numpy.square(b))
    out = backend.ops.numpy.divide(num, clamped_denom)
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),
    dict(
        name="diff_sq_over_sum_sq_guard", module="numpy", signature="a, b", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Normalized squared contrast `(a - b)^2 / (a^2 + b^2)` when `a^2 + b^2 > 0`, returning `0.0` at `(0, 0)`.\n\n"
                  "Arguments:\n    a: First tensor.\n    b: Second tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where((np.square(x) + np.square(y)) > 0.0, np.square(x - y) / np.where((np.square(x) + np.square(y)) > 0.0, np.square(x) + np.square(y), 1.0), 0.0)",
        spec="- Dtype: `dtypes.result_type(a, b)` promoted to float.\n- Guards `a^2 + b^2 > 0` with double-`where`.",
        code='''def _diff_sq_over_sum_sq_guard(a, b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "diff_sq_over_sum_sq_guard"):
        return backend.ops.numpy.diff_sq_over_sum_sq_guard(a, b)
    a = backend.ops.convert_to_tensor(a)
    b = backend.ops.convert_to_tensor(b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(a.dtype, b.dtype))
    a = backend.ops.cast(a, dtype)
    b = backend.ops.cast(b, dtype)
    den = backend.ops.numpy.add(backend.ops.numpy.square(a), backend.ops.numpy.square(b))
    is_valid = backend.ops.numpy.greater(den, 0.0)
    clamped_denom = backend.ops.numpy.where(is_valid, den, backend.ops.numpy.ones_like(den))
    out = backend.ops.numpy.divide(backend.ops.numpy.square(backend.ops.numpy.subtract(a, b)), clamped_denom)
    return backend.ops.numpy.where(is_valid, out, backend.ops.numpy.zeros_like(out))''',
    ),

    # =========================================================================
    # FAMILY B: Unit-rescale tasks (30 tasks)
    # Docstring states raw SI/standard formula & units; ref and code apply exact rescaled constants.
    # =========================================================================
    dict(
        name="ohms_power_milliwatts", module="numpy", signature="current_ma, resistance_ohm", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Joule heating power `P = I^2 * R` (in W for `I` in A and `R` in ohms), returned in **milliwatts** for `current_ma` in mA and `resistance_ohm` in ohms.\n\n"
                  "Arguments:\n    current_ma: Current in milliamperes (>= 0).\n    resistance_ohm: Resistance in ohms (>= 0).\n\nReturns:\n    Output tensor in mW.",
        ref="0.001 * np.square(x) * y",
        spec="- Dtype: `dtypes.result_type(current_ma, resistance_ohm)` promoted to float.\n- Unit conversion: `(1e-3 A)^2 * 1 ohm = 1e-6 W = 0.001 mW`.",
        code='''def _ohms_power_milliwatts(current_ma, resistance_ohm):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "ohms_power_milliwatts"):
        return backend.ops.numpy.ohms_power_milliwatts(current_ma, resistance_ohm)
    current_ma = backend.ops.convert_to_tensor(current_ma)
    resistance_ohm = backend.ops.convert_to_tensor(resistance_ohm)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(current_ma.dtype, resistance_ohm.dtype))
    current_ma = backend.ops.cast(current_ma, dtype)
    resistance_ohm = backend.ops.cast(resistance_ohm, dtype)
    return backend.ops.numpy.multiply(0.001, backend.ops.numpy.multiply(backend.ops.numpy.square(current_ma), resistance_ohm))''',
    ),
    dict(
        name="capacitor_energy_mj", module="numpy", signature="cap_uf, voltage_v", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Capacitor stored energy `E = 0.5 * C * V^2` (in J for `C` in F and `V` in V), returned in **millijoules** for `cap_uf` in microfarads and `voltage_v` in volts.\n\n"
                  "Arguments:\n    cap_uf: Capacitance in microfarads (>= 0).\n    voltage_v: Voltage in volts (>= 0).\n\nReturns:\n    Output tensor in mJ.",
        ref="0.0005 * x * np.square(y)",
        spec="- Dtype: `dtypes.result_type(cap_uf, voltage_v)` promoted to float.\n- Unit conversion: `0.5 * 1e-6 F * 1000 mJ/J = 0.0005`.",
        code='''def _capacitor_energy_mj(cap_uf, voltage_v):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "capacitor_energy_mj"):
        return backend.ops.numpy.capacitor_energy_mj(cap_uf, voltage_v)
    cap_uf = backend.ops.convert_to_tensor(cap_uf)
    voltage_v = backend.ops.convert_to_tensor(voltage_v)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(cap_uf.dtype, voltage_v.dtype))
    cap_uf = backend.ops.cast(cap_uf, dtype)
    voltage_v = backend.ops.cast(voltage_v, dtype)
    return backend.ops.numpy.multiply(0.0005, backend.ops.numpy.multiply(cap_uf, backend.ops.numpy.square(voltage_v)))''',
    ),
    dict(
        name="inductor_energy_j", module="numpy", signature="inductance_mh, current_a", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Inductor magnetic energy `E = 0.5 * L * I^2` (in J for `L` in H and `I` in A), for `inductance_mh` in millihenries and `current_a` in amperes.\n\n"
                  "Arguments:\n    inductance_mh: Inductance in millihenries (>= 0).\n    current_a: Current in amperes (>= 0).\n\nReturns:\n    Output tensor in J.",
        ref="0.0005 * x * np.square(y)",
        spec="- Dtype: `dtypes.result_type(inductance_mh, current_a)` promoted to float.\n- Unit conversion: `0.5 * 1e-3 H = 0.0005`.",
        code='''def _inductor_energy_j(inductance_mh, current_a):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "inductor_energy_j"):
        return backend.ops.numpy.inductor_energy_j(inductance_mh, current_a)
    inductance_mh = backend.ops.convert_to_tensor(inductance_mh)
    current_a = backend.ops.convert_to_tensor(current_a)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(inductance_mh.dtype, current_a.dtype))
    inductance_mh = backend.ops.cast(inductance_mh, dtype)
    current_a = backend.ops.cast(current_a, dtype)
    return backend.ops.numpy.multiply(0.0005, backend.ops.numpy.multiply(inductance_mh, backend.ops.numpy.square(current_a)))''',
    ),
    dict(
        name="rc_cutoff_freq_khz", module="numpy", signature="r_kohm, c_uf", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="RC low-pass cutoff frequency `f_c = 1 / (2 * pi * R * C)` (in Hz for `R` in ohms and `C` in F), returned in **kilohertz** for `r_kohm` in kOhm and `c_uf` in microfarads.\n\n"
                  "Arguments:\n    r_kohm: Resistance in kOhm (> 0).\n    c_uf: Capacitance in microfarads (> 0).\n\nReturns:\n    Output tensor in kHz.",
        ref="0.15915494309189535 / (x * y)",
        spec="- Dtype: `dtypes.result_type(r_kohm, c_uf)` promoted to float.\n- Unit conversion: `1 / (2*pi * 1e3 * 1e-6) Hz / 1000 = 0.15915494309189535 kHz`.",
        code='''def _rc_cutoff_freq_khz(r_kohm, c_uf):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "rc_cutoff_freq_khz"):
        return backend.ops.numpy.rc_cutoff_freq_khz(r_kohm, c_uf)
    r_kohm = backend.ops.convert_to_tensor(r_kohm)
    c_uf = backend.ops.convert_to_tensor(c_uf)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(r_kohm.dtype, c_uf.dtype))
    r_kohm = backend.ops.cast(r_kohm, dtype)
    c_uf = backend.ops.cast(c_uf, dtype)
    return backend.ops.numpy.divide(0.15915494309189535, backend.ops.numpy.multiply(r_kohm, c_uf))''',
    ),
    dict(
        name="rl_time_constant_ms", module="numpy", signature="inductance_mh, resistance_ohm", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="RL circuit time constant `tau = L / R` (in s for `L` in H and `R` in ohms), returned in **milliseconds** for `inductance_mh` in millihenries and `resistance_ohm` in tens of ohms (`10 * ohm`).\n\n"
                  "Arguments:\n    inductance_mh: Inductance in mH (> 0).\n    resistance_ohm: Resistance in 10-ohm units (> 0).\n\nReturns:\n    Output tensor in ms.",
        ref="0.1 * x / y",
        spec="- Dtype: `dtypes.result_type(inductance_mh, resistance_ohm)` promoted to float.\n- Unit conversion: `(1e-3 H / 10 ohm) * 1000 ms/s = 0.1`.",
        code='''def _rl_time_constant_ms(inductance_mh, resistance_ohm):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "rl_time_constant_ms"):
        return backend.ops.numpy.rl_time_constant_ms(inductance_mh, resistance_ohm)
    inductance_mh = backend.ops.convert_to_tensor(inductance_mh)
    resistance_ohm = backend.ops.convert_to_tensor(resistance_ohm)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(inductance_mh.dtype, resistance_ohm.dtype))
    inductance_mh = backend.ops.cast(inductance_mh, dtype)
    resistance_ohm = backend.ops.cast(resistance_ohm, dtype)
    return backend.ops.numpy.divide(backend.ops.numpy.multiply(0.1, inductance_mh), resistance_ohm)''',
    ),
    dict(
        name="copper_wire_resistance_mohm", module="numpy", signature="length_m, area_mm2", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="DC resistance of copper wire `R = rho * L / A` with `rho = 1.68e-8` ohm*m, returned in **milliohms** for `length_m` in meters and `area_mm2` in mm^2.\n\n"
                  "Arguments:\n    length_m: Wire length in meters (> 0).\n    area_mm2: Cross-sectional area in mm^2 (> 0).\n\nReturns:\n    Output tensor in mOhm.",
        ref="16.8 * x / y",
        spec="- Dtype: `dtypes.result_type(length_m, area_mm2)` promoted to float.\n- Unit conversion: `1.68e-8 / 1e-6 * 1000 = 16.8`.",
        code='''def _copper_wire_resistance_mohm(length_m, area_mm2):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "copper_wire_resistance_mohm"):
        return backend.ops.numpy.copper_wire_resistance_mohm(length_m, area_mm2)
    length_m = backend.ops.convert_to_tensor(length_m)
    area_mm2 = backend.ops.convert_to_tensor(area_mm2)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(length_m.dtype, area_mm2.dtype))
    length_m = backend.ops.cast(length_m, dtype)
    area_mm2 = backend.ops.cast(area_mm2, dtype)
    return backend.ops.numpy.divide(backend.ops.numpy.multiply(16.8, length_m), area_mm2)''',
    ),
    dict(
        name="thermal_conduction_kw", module="numpy", signature="area_m2, delta_t_c", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Fourier heat conduction `Q = k * A * dT / thickness` across a 10 mm aluminum plate (`k = 205` W/(m*K)), returned in **kilowatts**.\n\n"
                  "Arguments:\n    area_m2: Plate area in m^2 (>= 0).\n    delta_t_c: Temperature difference in C (>= 0).\n\nReturns:\n    Output tensor in kW.",
        ref="20.5 * x * y",
        spec="- Dtype: `dtypes.result_type(area_m2, delta_t_c)` promoted to float.\n- Unit conversion: `(205 / 0.01) / 1000 = 20.5`.",
        code='''def _thermal_conduction_kw(area_m2, delta_t_c):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "thermal_conduction_kw"):
        return backend.ops.numpy.thermal_conduction_kw(area_m2, delta_t_c)
    area_m2 = backend.ops.convert_to_tensor(area_m2)
    delta_t_c = backend.ops.convert_to_tensor(delta_t_c)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(area_m2.dtype, delta_t_c.dtype))
    area_m2 = backend.ops.cast(area_m2, dtype)
    delta_t_c = backend.ops.cast(delta_t_c, dtype)
    return backend.ops.numpy.multiply(20.5, backend.ops.numpy.multiply(area_m2, delta_t_c))''',
    ),
    dict(
        name="steel_thermal_expansion_mm", module="numpy", signature="length_m, delta_t_c", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Linear thermal expansion of steel `dL = alpha * L * dT` with `alpha = 1.2e-5` /C, returned in **millimeters** for `length_m` in meters.\n\n"
                  "Arguments:\n    length_m: Initial length in meters.\n    delta_t_c: Temperature change in C.\n\nReturns:\n    Output tensor in mm.",
        ref="0.012 * x * y",
        spec="- Dtype: `dtypes.result_type(length_m, delta_t_c)` promoted to float.\n- Unit conversion: `1.2e-5 * 1000 mm/m = 0.012`.",
        code='''def _steel_thermal_expansion_mm(length_m, delta_t_c):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "steel_thermal_expansion_mm"):
        return backend.ops.numpy.steel_thermal_expansion_mm(length_m, delta_t_c)
    length_m = backend.ops.convert_to_tensor(length_m)
    delta_t_c = backend.ops.convert_to_tensor(delta_t_c)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(length_m.dtype, delta_t_c.dtype))
    length_m = backend.ops.cast(length_m, dtype)
    delta_t_c = backend.ops.cast(delta_t_c, dtype)
    return backend.ops.numpy.multiply(0.012, backend.ops.numpy.multiply(length_m, delta_t_c))''',
    ),
    dict(
        name="spring_potential_mj", module="numpy", signature="stiffness_nm, disp_cm", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Hookean spring energy `U = 0.5 * k * x^2` (in J for `k` in N/m and `x` in m), returned in **millijoules** for `disp_cm` in centimeters.\n\n"
                  "Arguments:\n    stiffness_nm: Spring stiffness in N/m (>= 0).\n    disp_cm: Displacement in cm (>= 0).\n\nReturns:\n    Output tensor in mJ.",
        ref="0.05 * x * np.square(y)",
        spec="- Dtype: `dtypes.result_type(stiffness_nm, disp_cm)` promoted to float.\n- Unit conversion: `0.5 * (1e-2)^2 * 1000 = 0.05`.",
        code='''def _spring_potential_mj(stiffness_nm, disp_cm):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "spring_potential_mj"):
        return backend.ops.numpy.spring_potential_mj(stiffness_nm, disp_cm)
    stiffness_nm = backend.ops.convert_to_tensor(stiffness_nm)
    disp_cm = backend.ops.convert_to_tensor(disp_cm)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(stiffness_nm.dtype, disp_cm.dtype))
    stiffness_nm = backend.ops.cast(stiffness_nm, dtype)
    disp_cm = backend.ops.cast(disp_cm, dtype)
    return backend.ops.numpy.multiply(0.05, backend.ops.numpy.multiply(stiffness_nm, backend.ops.numpy.square(disp_cm)))''',
    ),
    dict(
        name="flywheel_ke_kj", module="numpy", signature="inertia_kgm2, rpm_hundreds", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Rotational kinetic energy `E = 0.5 * I * omega^2` (in J with `omega = 2*pi*RPM/60`), returned in **kilojoules** for `rpm_hundreds` in hundreds of RPM.\n\n"
                  "Arguments:\n    inertia_kgm2: Moment of inertia in kg*m^2 (>= 0).\n    rpm_hundreds: Angular speed in 100-RPM units (>= 0).\n\nReturns:\n    Output tensor in kJ.",
        ref="0.05483113556160755 * x * np.square(y)",
        spec="- Dtype: `dtypes.result_type(inertia_kgm2, rpm_hundreds)` promoted to float.\n- Unit conversion: `0.5 * (100 * 2*pi / 60)^2 / 1000 = 0.05483113556160755`.",
        code='''def _flywheel_ke_kj(inertia_kgm2, rpm_hundreds):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "flywheel_ke_kj"):
        return backend.ops.numpy.flywheel_ke_kj(inertia_kgm2, rpm_hundreds)
    inertia_kgm2 = backend.ops.convert_to_tensor(inertia_kgm2)
    rpm_hundreds = backend.ops.convert_to_tensor(rpm_hundreds)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(inertia_kgm2.dtype, rpm_hundreds.dtype))
    inertia_kgm2 = backend.ops.cast(inertia_kgm2, dtype)
    rpm_hundreds = backend.ops.cast(rpm_hundreds, dtype)
    return backend.ops.numpy.multiply(0.05483113556160755, backend.ops.numpy.multiply(inertia_kgm2, backend.ops.numpy.square(rpm_hundreds)))''',
    ),
    dict(
        name="centripetal_accel_g", module="numpy", signature="speed_kmh, radius_m", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Lateral centripetal acceleration `a = v^2 / r` (in m/s^2), returned in **g-units** (`g = 9.81` m/s^2) for `speed_kmh` in km/h and `radius_m` in meters.\n\n"
                  "Arguments:\n    speed_kmh: Vehicle speed in km/h (> 0).\n    radius_m: Turn radius in meters (> 0).\n\nReturns:\n    Output tensor in g.",
        ref="0.007865529001648607 * np.square(x) / y",
        spec="- Dtype: `dtypes.result_type(speed_kmh, radius_m)` promoted to float.\n- Unit conversion: `(1/3.6)^2 / 9.81 = 0.007865529001648607`.",
        code='''def _centripetal_accel_g(speed_kmh, radius_m):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "centripetal_accel_g"):
        return backend.ops.numpy.centripetal_accel_g(speed_kmh, radius_m)
    speed_kmh = backend.ops.convert_to_tensor(speed_kmh)
    radius_m = backend.ops.convert_to_tensor(radius_m)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(speed_kmh.dtype, radius_m.dtype))
    speed_kmh = backend.ops.cast(speed_kmh, dtype)
    radius_m = backend.ops.cast(radius_m, dtype)
    return backend.ops.numpy.divide(backend.ops.numpy.multiply(0.007865529001648607, backend.ops.numpy.square(speed_kmh)), radius_m)''',
    ),
    dict(
        name="braking_distance_m", module="numpy", signature="speed_kmh, friction_mu", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Stopping distance `d = v^2 / (2 * mu * g)` with `g = 9.81` m/s^2, returned in **meters** for `speed_kmh` in km/h.\n\n"
                  "Arguments:\n    speed_kmh: Initial speed in km/h (> 0).\n    friction_mu: Tire-road friction coefficient (> 0).\n\nReturns:\n    Output tensor in m.",
        ref="0.0039327645008243035 * np.square(x) / y",
        spec="- Dtype: `dtypes.result_type(speed_kmh, friction_mu)` promoted to float.\n- Unit conversion: `(1/3.6)^2 / (2 * 9.81) = 0.0039327645008243035`.",
        code='''def _braking_distance_m(speed_kmh, friction_mu):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "braking_distance_m"):
        return backend.ops.numpy.braking_distance_m(speed_kmh, friction_mu)
    speed_kmh = backend.ops.convert_to_tensor(speed_kmh)
    friction_mu = backend.ops.convert_to_tensor(friction_mu)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(speed_kmh.dtype, friction_mu.dtype))
    speed_kmh = backend.ops.cast(speed_kmh, dtype)
    friction_mu = backend.ops.cast(friction_mu, dtype)
    return backend.ops.numpy.divide(backend.ops.numpy.multiply(0.0039327645008243035, backend.ops.numpy.square(speed_kmh)), friction_mu)''',
    ),
    dict(
        name="hydrostatic_gauge_bar", module="numpy", signature="depth_m", arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Freshwater hydrostatic gauge pressure `P = rho * g * h` (`rho = 1000` kg/m^3, `g = 9.81` m/s^2), returned in **bar** (`1e5` Pa) for `depth_m` in meters.\n\n"
                  "Arguments:\n    depth_m: Water depth in meters (>= 0).\n\nReturns:\n    Output tensor in bar.",
        ref="0.0981 * x",
        spec="- Dtype: `dtypes.promote_to_float_dtype(depth_m.dtype)`.\n- Unit conversion: `1000 * 9.81 / 1e5 = 0.0981`.",
        code='''def _hydrostatic_gauge_bar(depth_m):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "hydrostatic_gauge_bar"):
        return backend.ops.numpy.hydrostatic_gauge_bar(depth_m)
    depth_m = backend.ops.convert_to_tensor(depth_m)
    dtype = dtypes.promote_to_float_dtype(depth_m.dtype)
    depth_m = backend.ops.cast(depth_m, dtype)
    return backend.ops.numpy.multiply(0.0981, depth_m)''',
    ),
    dict(
        name="buoyant_force_kn", module="numpy", signature="specific_gravity, volume_l", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Archimedes buoyant force `F = sg * rho_w * g * V` (`rho_w = 1000` kg/m^3, `g = 9.81` m/s^2), returned in **kilonewtons** for `volume_l` in liters.\n\n"
                  "Arguments:\n    specific_gravity: Fluid specific gravity (>= 0).\n    volume_l: Displaced volume in liters (>= 0).\n\nReturns:\n    Output tensor in kN.",
        ref="0.00981 * x * y",
        spec="- Dtype: `dtypes.result_type(specific_gravity, volume_l)` promoted to float.\n- Unit conversion: `1000 * 9.81 * 1e-3 / 1000 = 0.00981`.",
        code='''def _buoyant_force_kn(specific_gravity, volume_l):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "buoyant_force_kn"):
        return backend.ops.numpy.buoyant_force_kn(specific_gravity, volume_l)
    specific_gravity = backend.ops.convert_to_tensor(specific_gravity)
    volume_l = backend.ops.convert_to_tensor(volume_l)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(specific_gravity.dtype, volume_l.dtype))
    specific_gravity = backend.ops.cast(specific_gravity, dtype)
    volume_l = backend.ops.cast(volume_l, dtype)
    return backend.ops.numpy.multiply(0.00981, backend.ops.numpy.multiply(specific_gravity, volume_l))''',
    ),
    dict(
        name="pump_hydraulic_power_kw", module="numpy", signature="flow_lps, head_m", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Water pump hydraulic power `P = rho * g * Q * H` (`rho = 1000`, `g = 9.81`), returned in **kilowatts** for `flow_lps` in L/s and `head_m` in meters (with 80% pump efficiency -> divide by `0.8`).\n\n"
                  "Arguments:\n    flow_lps: Volumetric flow rate in L/s (>= 0).\n    head_m: Total dynamic head in meters (>= 0).\n\nReturns:\n    Output tensor in kW.",
        ref="0.0122625 * x * y",
        spec="- Dtype: `dtypes.result_type(flow_lps, head_m)` promoted to float.\n- Unit conversion: `0.00981 / 0.8 = 0.0122625`.",
        code='''def _pump_hydraulic_power_kw(flow_lps, head_m):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "pump_hydraulic_power_kw"):
        return backend.ops.numpy.pump_hydraulic_power_kw(flow_lps, head_m)
    flow_lps = backend.ops.convert_to_tensor(flow_lps)
    head_m = backend.ops.convert_to_tensor(head_m)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(flow_lps.dtype, head_m.dtype))
    flow_lps = backend.ops.cast(flow_lps, dtype)
    head_m = backend.ops.cast(head_m, dtype)
    return backend.ops.numpy.multiply(0.0122625, backend.ops.numpy.multiply(flow_lps, head_m))''',
    ),
    dict(
        name="wind_turbine_power_kw", module="numpy", signature="swept_area_m2, wind_mps", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Wind turbine electrical power `P = 0.5 * rho * Cp * A * v^3` (`rho = 1.225` kg/m^3, `Cp = 0.4`), returned in **kilowatts**.\n\n"
                  "Arguments:\n    swept_area_m2: Rotor swept area in m^2 (>= 0).\n    wind_mps: Wind speed in m/s (>= 0).\n\nReturns:\n    Output tensor in kW.",
        ref="0.000245 * x * np.power(y, 3.0)",
        spec="- Dtype: `dtypes.result_type(swept_area_m2, wind_mps)` promoted to float.\n- Unit conversion: `0.5 * 1.225 * 0.4 / 1000 = 0.000245`.",
        code='''def _wind_turbine_power_kw(swept_area_m2, wind_mps):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "wind_turbine_power_kw"):
        return backend.ops.numpy.wind_turbine_power_kw(swept_area_m2, wind_mps)
    swept_area_m2 = backend.ops.convert_to_tensor(swept_area_m2)
    wind_mps = backend.ops.convert_to_tensor(wind_mps)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(swept_area_m2.dtype, wind_mps.dtype))
    swept_area_m2 = backend.ops.cast(swept_area_m2, dtype)
    wind_mps = backend.ops.cast(wind_mps, dtype)
    v3 = backend.ops.numpy.multiply(wind_mps, backend.ops.numpy.square(wind_mps))
    return backend.ops.numpy.multiply(0.000245, backend.ops.numpy.multiply(swept_area_m2, v3))''',
    ),
    dict(
        name="pv_array_output_kw", module="numpy", signature="area_m2, irradiance_wm2", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Photovoltaic array DC output `P = eta * A * G` (`eta = 0.21`), returned in **kilowatts** for `irradiance_wm2` in W/m^2.\n\n"
                  "Arguments:\n    area_m2: Panel area in m^2 (>= 0).\n    irradiance_wm2: Solar irradiance in W/m^2 (>= 0).\n\nReturns:\n    Output tensor in kW.",
        ref="0.00021 * x * y",
        spec="- Dtype: `dtypes.result_type(area_m2, irradiance_wm2)` promoted to float.\n- Unit conversion: `0.21 / 1000 = 0.00021`.",
        code='''def _pv_array_output_kw(area_m2, irradiance_wm2):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "pv_array_output_kw"):
        return backend.ops.numpy.pv_array_output_kw(area_m2, irradiance_wm2)
    area_m2 = backend.ops.convert_to_tensor(area_m2)
    irradiance_wm2 = backend.ops.convert_to_tensor(irradiance_wm2)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(area_m2.dtype, irradiance_wm2.dtype))
    area_m2 = backend.ops.cast(area_m2, dtype)
    irradiance_wm2 = backend.ops.cast(irradiance_wm2, dtype)
    return backend.ops.numpy.multiply(0.00021, backend.ops.numpy.multiply(area_m2, irradiance_wm2))''',
    ),
    dict(
        name="photon_energy_ev_um", module="numpy", signature="wavelength_um", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Photon energy `E = h * c / lambda` (in J for `lambda` in m), returned in **electronvolts** for `wavelength_um` in micrometers.\n\n"
                  "Arguments:\n    wavelength_um: Wavelength in micrometers (> 0).\n\nReturns:\n    Output tensor in eV.",
        ref="1.2398419843320026 / x",
        spec="- Dtype: `dtypes.promote_to_float_dtype(wavelength_um.dtype)`.\n- Unit conversion: `h*c / (e * 1e-6) = 1.2398419843320026`.",
        code='''def _photon_energy_ev_um(wavelength_um):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "photon_energy_ev_um"):
        return backend.ops.numpy.photon_energy_ev_um(wavelength_um)
    wavelength_um = backend.ops.convert_to_tensor(wavelength_um)
    dtype = dtypes.promote_to_float_dtype(wavelength_um.dtype)
    wavelength_um = backend.ops.cast(wavelength_um, dtype)
    return backend.ops.numpy.divide(1.2398419843320026, wavelength_um)''',
    ),
    dict(
        name="magnetic_flux_uwb", module="numpy", signature="b_mt, area_cm2", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Magnetic flux `Phi = B * A` (in Wb for `B` in T and `A` in m^2), returned in **microwebers** for `b_mt` in mT and `area_cm2` in cm^2.\n\n"
                  "Arguments:\n    b_mt: Magnetic flux density in mT (>= 0).\n    area_cm2: Loop area in cm^2 (>= 0).\n\nReturns:\n    Output tensor in uWb.",
        ref="0.1 * x * y",
        spec="- Dtype: `dtypes.result_type(b_mt, area_cm2)` promoted to float.\n- Unit conversion: `1e-3 * 1e-4 * 1e6 = 0.1`.",
        code='''def _magnetic_flux_uwb(b_mt, area_cm2):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "magnetic_flux_uwb"):
        return backend.ops.numpy.magnetic_flux_uwb(b_mt, area_cm2)
    b_mt = backend.ops.convert_to_tensor(b_mt)
    area_cm2 = backend.ops.convert_to_tensor(area_cm2)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(b_mt.dtype, area_cm2.dtype))
    b_mt = backend.ops.cast(b_mt, dtype)
    area_cm2 = backend.ops.cast(area_cm2, dtype)
    return backend.ops.numpy.multiply(0.1, backend.ops.numpy.multiply(b_mt, area_cm2))''',
    ),
    dict(
        name="wire_lorentz_force_mn", module="numpy", signature="current_a, length_cm", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Transverse magnetic force `F = B * I * L` (in N) in a `B = 0.5` T field, returned in **millinewtons** for `length_cm` in cm.\n\n"
                  "Arguments:\n    current_a: Current in amperes.\n    length_cm: Conductor length in cm.\n\nReturns:\n    Output tensor in mN.",
        ref="5.0 * x * y",
        spec="- Dtype: `dtypes.result_type(current_a, length_cm)` promoted to float.\n- Unit conversion: `0.5 * 1e-2 * 1000 = 5.0`.",
        code='''def _wire_lorentz_force_mn(current_a, length_cm):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "wire_lorentz_force_mn"):
        return backend.ops.numpy.wire_lorentz_force_mn(current_a, length_cm)
    current_a = backend.ops.convert_to_tensor(current_a)
    length_cm = backend.ops.convert_to_tensor(length_cm)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(current_a.dtype, length_cm.dtype))
    current_a = backend.ops.cast(current_a, dtype)
    length_cm = backend.ops.cast(length_cm, dtype)
    return backend.ops.numpy.multiply(5.0, backend.ops.numpy.multiply(current_a, length_cm))''',
    ),
    dict(
        name="ideal_gas_pressure_bar", module="numpy", signature="moles, temp_k", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Ideal gas pressure `P = n * R * T / V` (`R = 8.314462618` J/(mol*K), `V = 10` L), returned in **bar** (`1e5` Pa).\n\n"
                  "Arguments:\n    moles: Gas amount in moles (>= 0).\n    temp_k: Absolute temperature in K (>= 0).\n\nReturns:\n    Output tensor in bar.",
        ref="0.008314462618 * x * y",
        spec="- Dtype: `dtypes.result_type(moles, temp_k)` promoted to float.\n- Unit conversion: `8.314462618 / (0.01 * 1e5) = 0.008314462618`.",
        code='''def _ideal_gas_pressure_bar(moles, temp_k):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "ideal_gas_pressure_bar"):
        return backend.ops.numpy.ideal_gas_pressure_bar(moles, temp_k)
    moles = backend.ops.convert_to_tensor(moles)
    temp_k = backend.ops.convert_to_tensor(temp_k)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(moles.dtype, temp_k.dtype))
    moles = backend.ops.cast(moles, dtype)
    temp_k = backend.ops.cast(temp_k, dtype)
    return backend.ops.numpy.multiply(0.008314462618, backend.ops.numpy.multiply(moles, temp_k))''',
    ),
    dict(
        name="water_sensible_heat_kj", module="numpy", signature="mass_g, delta_t_c", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Water sensible heat `Q = m * c * dT` (`c = 4.184` J/(g*C)), returned in **kilojoules** for `mass_g` in grams.\n\n"
                  "Arguments:\n    mass_g: Water mass in grams.\n    delta_t_c: Temperature change in C.\n\nReturns:\n    Output tensor in kJ.",
        ref="0.004184 * x * y",
        spec="- Dtype: `dtypes.result_type(mass_g, delta_t_c)` promoted to float.\n- Unit conversion: `4.184 / 1000 = 0.004184`.",
        code='''def _water_sensible_heat_kj(mass_g, delta_t_c):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "water_sensible_heat_kj"):
        return backend.ops.numpy.water_sensible_heat_kj(mass_g, delta_t_c)
    mass_g = backend.ops.convert_to_tensor(mass_g)
    delta_t_c = backend.ops.convert_to_tensor(delta_t_c)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(mass_g.dtype, delta_t_c.dtype))
    mass_g = backend.ops.cast(mass_g, dtype)
    delta_t_c = backend.ops.cast(delta_t_c, dtype)
    return backend.ops.numpy.multiply(0.004184, backend.ops.numpy.multiply(mass_g, delta_t_c))''',
    ),
    dict(
        name="mpg_to_l_per_100km", module="numpy", signature="mpg_us", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Convert US miles per gallon to **liters per 100 km** (`3.785411784 L/gal`, `1.609344 km/mi`): `235.2145833 / mpg_us`.\n\n"
                  "Arguments:\n    mpg_us: Fuel economy in US mpg (> 0).\n\nReturns:\n    Output tensor in L/100km.",
        ref="235.2145833 / x",
        spec="- Dtype: `dtypes.promote_to_float_dtype(mpg_us.dtype)`.\n- Unit conversion: `100 * 3.785411784 / 1.609344 = 235.2145833`.",
        code='''def _mpg_to_l_per_100km(mpg_us):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mpg_to_l_per_100km"):
        return backend.ops.numpy.mpg_to_l_per_100km(mpg_us)
    mpg_us = backend.ops.convert_to_tensor(mpg_us)
    dtype = dtypes.promote_to_float_dtype(mpg_us.dtype)
    mpg_us = backend.ops.cast(mpg_us, dtype)
    return backend.ops.numpy.divide(235.2145833, mpg_us)''',
    ),
    dict(
        name="cable_voltage_drop_mv", module="numpy", signature="current_a, length_m", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Two-wire DC voltage drop `dV = 2 * I * R_per_m * L` for 2.5 mm^2 copper (`R_per_m = 6.72e-3` ohm/m), returned in **millivolts**.\n\n"
                  "Arguments:\n    current_a: Load current in A (>= 0).\n    length_m: One-way cable length in m (>= 0).\n\nReturns:\n    Output tensor in mV.",
        ref="13.44 * x * y",
        spec="- Dtype: `dtypes.result_type(current_a, length_m)` promoted to float.\n- Unit conversion: `2 * 6.72e-3 * 1000 = 13.44`.",
        code='''def _cable_voltage_drop_mv(current_a, length_m):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "cable_voltage_drop_mv"):
        return backend.ops.numpy.cable_voltage_drop_mv(current_a, length_m)
    current_a = backend.ops.convert_to_tensor(current_a)
    length_m = backend.ops.convert_to_tensor(length_m)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(current_a.dtype, length_m.dtype))
    current_a = backend.ops.cast(current_a, dtype)
    length_m = backend.ops.cast(length_m, dtype)
    return backend.ops.numpy.multiply(13.44, backend.ops.numpy.multiply(current_a, length_m))''',
    ),
    dict(
        name="sound_travel_time_ms", module="numpy", signature="distance_m", arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Acoustic propagation time `t = d / c` in air (`c = 343` m/s), returned in **milliseconds** for `distance_m` in meters.\n\n"
                  "Arguments:\n    distance_m: Distance in meters (>= 0).\n\nReturns:\n    Output tensor in ms.",
        ref="2.9154518950437316 * x",
        spec="- Dtype: `dtypes.promote_to_float_dtype(distance_m.dtype)`.\n- Unit conversion: `1000 / 343 = 2.9154518950437316`.",
        code='''def _sound_travel_time_ms(distance_m):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sound_travel_time_ms"):
        return backend.ops.numpy.sound_travel_time_ms(distance_m)
    distance_m = backend.ops.convert_to_tensor(distance_m)
    dtype = dtypes.promote_to_float_dtype(distance_m.dtype)
    distance_m = backend.ops.cast(distance_m, dtype)
    return backend.ops.numpy.multiply(2.9154518950437316, distance_m)''',
    ),
    dict(
        name="radar_range_km", module="numpy", signature="echo_delay_us", arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Monostatic radar slant range `R = c * t / 2` (`c = 2.99792458e8` m/s), returned in **kilometers** for round-trip `echo_delay_us` in microseconds.\n\n"
                  "Arguments:\n    echo_delay_us: Round-trip echo delay in microseconds (>= 0).\n\nReturns:\n    Output tensor in km.",
        ref="0.149896229 * x",
        spec="- Dtype: `dtypes.promote_to_float_dtype(echo_delay_us.dtype)`.\n- Unit conversion: `2.99792458e8 * 1e-6 / (2 * 1000) = 0.149896229`.",
        code='''def _radar_range_km(echo_delay_us):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "radar_range_km"):
        return backend.ops.numpy.radar_range_km(echo_delay_us)
    echo_delay_us = backend.ops.convert_to_tensor(echo_delay_us)
    dtype = dtypes.promote_to_float_dtype(echo_delay_us.dtype)
    echo_delay_us = backend.ops.cast(echo_delay_us, dtype)
    return backend.ops.numpy.multiply(0.149896229, echo_delay_us)''',
    ),
    dict(
        name="fiber_delay_us", module="numpy", signature="length_km", arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Optical fiber group delay `t = n * L / c` (`n = 1.468`, `c = 2.99792458e8` m/s), returned in **microseconds** for `length_km` in km.\n\n"
                  "Arguments:\n    length_km: Fiber length in km (>= 0).\n\nReturns:\n    Output tensor in us.",
        ref="4.896720898132134 * x",
        spec="- Dtype: `dtypes.promote_to_float_dtype(length_km.dtype)`.\n- Unit conversion: `1.468 * 1000 * 1e6 / 2.99792458e8 = 4.896720898132134`.",
        code='''def _fiber_delay_us(length_km):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "fiber_delay_us"):
        return backend.ops.numpy.fiber_delay_us(length_km)
    length_km = backend.ops.convert_to_tensor(length_km)
    dtype = dtypes.promote_to_float_dtype(length_km.dtype)
    length_km = backend.ops.cast(length_km, dtype)
    return backend.ops.numpy.multiply(4.896720898132134, length_km)''',
    ),
    dict(
        name="battery_energy_wh", module="numpy", signature="capacity_mah, nominal_v", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Battery stored energy `E = Q * V` (in Wh for `Q` in Ah), returned in **watt-hours** for `capacity_mah` in mAh and `nominal_v` in volts.\n\n"
                  "Arguments:\n    capacity_mah: Capacity in mAh (>= 0).\n    nominal_v: Nominal voltage in V (>= 0).\n\nReturns:\n    Output tensor in Wh.",
        ref="0.001 * x * y",
        spec="- Dtype: `dtypes.result_type(capacity_mah, nominal_v)` promoted to float.\n- Unit conversion: `1e-3 Ah/mAh = 0.001`.",
        code='''def _battery_energy_wh(capacity_mah, nominal_v):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "battery_energy_wh"):
        return backend.ops.numpy.battery_energy_wh(capacity_mah, nominal_v)
    capacity_mah = backend.ops.convert_to_tensor(capacity_mah)
    nominal_v = backend.ops.convert_to_tensor(nominal_v)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(capacity_mah.dtype, nominal_v.dtype))
    capacity_mah = backend.ops.cast(capacity_mah, dtype)
    nominal_v = backend.ops.cast(nominal_v, dtype)
    return backend.ops.numpy.multiply(0.001, backend.ops.numpy.multiply(capacity_mah, nominal_v))''',
    ),
    dict(
        name="shaft_torque_nm", module="numpy", signature="power_kw, krpm", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Rotating shaft torque `T = P / omega` (in N*m for `P` in W and `omega` in rad/s), for `power_kw` in kW and `krpm` in thousands of RPM.\n\n"
                  "Arguments:\n    power_kw: Shaft power in kW (> 0).\n    krpm: Shaft speed in 1000-RPM units (> 0).\n\nReturns:\n    Output tensor in N*m.",
        ref="9.549296585513721 * x / y",
        spec="- Dtype: `dtypes.result_type(power_kw, krpm)` promoted to float.\n- Unit conversion: `1000 / (1000 * 2*pi / 60) = 60 / (2*pi) = 9.549296585513721`.",
        code='''def _shaft_torque_nm(power_kw, krpm):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "shaft_torque_nm"):
        return backend.ops.numpy.shaft_torque_nm(power_kw, krpm)
    power_kw = backend.ops.convert_to_tensor(power_kw)
    krpm = backend.ops.convert_to_tensor(krpm)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(power_kw.dtype, krpm.dtype))
    power_kw = backend.ops.cast(power_kw, dtype)
    krpm = backend.ops.cast(krpm, dtype)
    return backend.ops.numpy.divide(backend.ops.numpy.multiply(9.549296585513721, power_kw), krpm)''',
    ),
    dict(
        name="beam_bending_stress_mpa", module="numpy", signature="moment_knm, section_100cm3", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Euler-Bernoulli bending stress `sigma = M / S` (in Pa for `M` in N*m and `S` in m^3), returned in **MPa** for `moment_knm` in kN*m and `section_100cm3` in `100 cm^3` units.\n\n"
                  "Arguments:\n    moment_knm: Bending moment in kN*m (> 0).\n    section_100cm3: Section modulus in 100 cm^3 units (> 0).\n\nReturns:\n    Output tensor in MPa.",
        ref="10.0 * x / y",
        spec="- Dtype: `dtypes.result_type(moment_knm, section_100cm3)` promoted to float.\n- Unit conversion: `1e3 / (1e-4 * 1e6) = 10.0`.",
        code='''def _beam_bending_stress_mpa(moment_knm, section_100cm3):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "beam_bending_stress_mpa"):
        return backend.ops.numpy.beam_bending_stress_mpa(moment_knm, section_100cm3)
    moment_knm = backend.ops.convert_to_tensor(moment_knm)
    section_100cm3 = backend.ops.convert_to_tensor(section_100cm3)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(moment_knm.dtype, section_100cm3.dtype))
    moment_knm = backend.ops.cast(moment_knm, dtype)
    section_100cm3 = backend.ops.cast(section_100cm3, dtype)
    return backend.ops.numpy.divide(backend.ops.numpy.multiply(10.0, moment_knm), section_100cm3)''',
    ),
    dict(
        name="axial_strain_microstrain", module="numpy", signature="stress_mpa", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Hooke elastic axial strain `eps = sigma / E` for structural steel (`E = 200` GPa), returned in **microstrain** (`1e-6`) for `stress_mpa` in MPa.\n\n"
                  "Arguments:\n    stress_mpa: Axial stress in MPa.\n\nReturns:\n    Output tensor in microstrain.",
        ref="5.0 * x",
        spec="- Dtype: `dtypes.promote_to_float_dtype(stress_mpa.dtype)`.\n- Unit conversion: `(1e6 / 200e9) * 1e6 = 5.0`.",
        code='''def _axial_strain_microstrain(stress_mpa):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "axial_strain_microstrain"):
        return backend.ops.numpy.axial_strain_microstrain(stress_mpa)
    stress_mpa = backend.ops.convert_to_tensor(stress_mpa)
    dtype = dtypes.promote_to_float_dtype(stress_mpa.dtype)
    stress_mpa = backend.ops.cast(stress_mpa, dtype)
    return backend.ops.numpy.multiply(5.0, stress_mpa)''',
    ),
    dict(
        name="data_transfer_time_min", module="numpy", signature="size_gb, rate_mbps", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="File transfer time `t = (8 * size_bytes) / bits_per_sec` (in s), returned in **minutes** for `size_gb` in decimal gigabytes (`10^9` bytes) and `rate_mbps` in megabits per second (`10^6` bps).\n\n"
                  "Arguments:\n    size_gb: File size in GB (> 0).\n    rate_mbps: Link bandwidth in Mbps (> 0).\n\nReturns:\n    Output tensor in minutes.",
        ref="133.33333333333334 * x / y",
        spec="- Dtype: `dtypes.result_type(size_gb, rate_mbps)` promoted to float.\n- Unit conversion: `(8 * 1e9 / 1e6) / 60 = 133.33333333333334`.",
        code='''def _data_transfer_time_min(size_gb, rate_mbps):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "data_transfer_time_min"):
        return backend.ops.numpy.data_transfer_time_min(size_gb, rate_mbps)
    size_gb = backend.ops.convert_to_tensor(size_gb)
    rate_mbps = backend.ops.convert_to_tensor(rate_mbps)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(size_gb.dtype, rate_mbps.dtype))
    size_gb = backend.ops.cast(size_gb, dtype)
    rate_mbps = backend.ops.cast(rate_mbps, dtype)
    return backend.ops.numpy.divide(backend.ops.numpy.multiply(133.33333333333334, size_gb), rate_mbps)''',
    ),
    dict(
        name="led_series_resistor_kohm", module="numpy", signature="v_drop_v, current_10ma", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="LED current-limiting resistor `R = V / I` (in ohms for `I` in A), returned in **kilohms** for `v_drop_v` in volts and `current_10ma` in 10-mA units.\n\n"
                  "Arguments:\n    v_drop_v: Voltage across resistor in V (> 0).\n    current_10ma: Target LED current in 10-mA units (> 0).\n\nReturns:\n    Output tensor in kOhm.",
        ref="0.1 * x / y",
        spec="- Dtype: `dtypes.result_type(v_drop_v, current_10ma)` promoted to float.\n- Unit conversion: `1 V / (0.01 A) / 1000 = 0.1 kOhm`.",
        code='''def _led_series_resistor_kohm(v_drop_v, current_10ma):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "led_series_resistor_kohm"):
        return backend.ops.numpy.led_series_resistor_kohm(v_drop_v, current_10ma)
    v_drop_v = backend.ops.convert_to_tensor(v_drop_v)
    current_10ma = backend.ops.convert_to_tensor(current_10ma)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(v_drop_v.dtype, current_10ma.dtype))
    v_drop_v = backend.ops.cast(v_drop_v, dtype)
    current_10ma = backend.ops.cast(current_10ma, dtype)
    return backend.ops.numpy.divide(backend.ops.numpy.multiply(0.1, v_drop_v), current_10ma)''',
    ),
]