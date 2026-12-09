"""Curated synthetic Keras 3 backend-agnostic op catalog — Part 1 (50 tasks).

Contains:
  - Family 1: Elementwise special functions & log-densities (38 tasks)
  - Family 2 (Part A): Axis reductions & statistics (12 tasks)
"""

TASKS = [
    # =========================================================================
    # FAMILY 1: Elementwise Special Functions (38 tasks)
    # =========================================================================
    dict(
        name="xlog1py", module="numpy", signature="x, y", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Compute `x * log1p(y)`, returning 0 where `x == 0`.\n\n"
                  "Arguments:\n    x: First input tensor.\n    y: Second input tensor (y > -1).\n\nReturns:\n    Output tensor.",
        ref="sp.special.xlog1py(x, y)",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Symbolic/JIT: elementwise with broadcasting.\n"
             "- Autodiff: double where replaces y with 0 where x == 0 before log1p so boundary points never yield NaN grads.",
        code='''def _xlog1py(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "xlog1py"):
        return backend.ops.numpy.xlog1py(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    x_is_zero = backend.ops.numpy.equal(x, backend.ops.cast(0.0, dtype))
    safe_y = backend.ops.numpy.where(x_is_zero, backend.ops.numpy.zeros_like(y), y)
    out = backend.ops.numpy.multiply(x, backend.ops.numpy.log1p(safe_y))
    return backend.ops.numpy.where(x_is_zero, backend.ops.numpy.zeros_like(out), out)''',
        naive_code='''def _xlog1py(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "xlog1py"):
        return backend.ops.numpy.xlog1py(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    out = backend.ops.numpy.multiply(x, backend.ops.numpy.log1p(y))
    return backend.ops.numpy.where(backend.ops.numpy.equal(x, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(out), out)''',
    ),
    dict(
        name="kl_div_elem", module="numpy", signature="x, y", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Elementwise KL divergence term `x * log(x / y) - x + y` for `x > 0, y > 0`; "
                  "`y` if `x == 0, y >= 0`; `inf` otherwise.\n\n"
                  "Arguments:\n    x: First non-negative tensor.\n    y: Second non-negative tensor.\n\nReturns:\n    Output tensor.",
        ref="sp.special.kl_div(x, y)",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Autodiff: double where masks x and y to 1 outside x > 0 and y > 0 before divide/log.\n"
             "- Edges: matches SciPy kl_div at x == 0 (returns y) and invalid negative/zero-y inputs (returns inf).",
        code='''def _kl_div_elem(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "kl_div_elem"):
        return backend.ops.numpy.kl_div_elem(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    zero = backend.ops.cast(0.0, dtype)
    both_pos = backend.ops.numpy.logical_and(
        backend.ops.numpy.greater(x, zero), backend.ops.numpy.greater(y, zero)
    )
    safe_x = backend.ops.numpy.where(both_pos, x, backend.ops.numpy.ones_like(x))
    safe_y = backend.ops.numpy.where(both_pos, y, backend.ops.numpy.ones_like(y))
    val = backend.ops.numpy.add(
        backend.ops.numpy.subtract(
            backend.ops.numpy.multiply(safe_x, backend.ops.numpy.log(backend.ops.numpy.divide(safe_x, safe_y))),
            safe_x,
        ),
        safe_y,
    )
    zero_case = backend.ops.numpy.logical_and(
        backend.ops.numpy.equal(x, zero), backend.ops.numpy.greater_equal(y, zero)
    )
    other = backend.ops.numpy.where(
        zero_case, y, backend.ops.numpy.full_like(val, float("inf"))
    )
    return backend.ops.numpy.where(both_pos, val, other)''',
        naive_code='''def _kl_div_elem(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "kl_div_elem"):
        return backend.ops.numpy.kl_div_elem(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    val = backend.ops.numpy.add(
        backend.ops.numpy.subtract(
            backend.ops.numpy.multiply(x, backend.ops.numpy.log(backend.ops.numpy.divide(x, y))),
            x,
        ),
        y,
    )
    return backend.ops.numpy.where(backend.ops.numpy.equal(x, backend.ops.cast(0.0, dtype)), y, val)''',
    ),
    dict(
        name="pseudo_huber_elem", module="numpy", signature="delta, r", arity=2, domain="positive_first",
        differentiable=True, float_output=True,
        docstring="Pseudo-Huber loss `delta**2 * (sqrt(1 + (r / delta)**2) - 1)`.\n\n"
                  "Arguments:\n    delta: Positive scale parameter tensor.\n    r: Residual tensor.\n\nReturns:\n    Output tensor.",
        ref="sp.special.pseudo_huber(x, y)",
        spec="- Dtype: result_type(delta, r) promoted to float.\n"
             "- Autodiff: double where guards delta <= 0 before dividing r / delta.\n"
             "- Edges: matches SciPy pseudo_huber with inf for delta < 0 and 0 for delta == 0.",
        code='''def _pseudo_huber_elem(delta, r):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "pseudo_huber_elem"):
        return backend.ops.numpy.pseudo_huber_elem(delta, r)
    delta = backend.ops.convert_to_tensor(delta)
    r = backend.ops.convert_to_tensor(r)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(delta.dtype, r.dtype))
    delta = backend.ops.cast(delta, dtype)
    r = backend.ops.cast(r, dtype)
    zero = backend.ops.cast(0.0, dtype)
    one = backend.ops.cast(1.0, dtype)
    pos = backend.ops.numpy.greater(delta, zero)
    safe_d = backend.ops.numpy.where(pos, delta, backend.ops.numpy.ones_like(delta))
    ratio = backend.ops.numpy.divide(r, safe_d)
    val = backend.ops.numpy.multiply(
        backend.ops.numpy.square(safe_d),
        backend.ops.numpy.subtract(
            backend.ops.numpy.sqrt(backend.ops.numpy.add(one, backend.ops.numpy.square(ratio))),
            one,
        ),
    )
    other = backend.ops.numpy.where(
        backend.ops.numpy.equal(delta, zero),
        backend.ops.numpy.zeros_like(val),
        backend.ops.numpy.full_like(val, float("inf")),
    )
    return backend.ops.numpy.where(pos, val, other)''',
        naive_code='''def _pseudo_huber_elem(delta, r):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "pseudo_huber_elem"):
        return backend.ops.numpy.pseudo_huber_elem(delta, r)
    delta = backend.ops.convert_to_tensor(delta)
    r = backend.ops.convert_to_tensor(r)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(delta.dtype, r.dtype))
    delta = backend.ops.cast(delta, dtype)
    r = backend.ops.cast(r, dtype)
    one = backend.ops.cast(1.0, dtype)
    ratio = backend.ops.numpy.divide(r, delta)
    return backend.ops.numpy.multiply(
        backend.ops.numpy.square(delta),
        backend.ops.numpy.subtract(
            backend.ops.numpy.sqrt(backend.ops.numpy.add(one, backend.ops.numpy.square(ratio))),
            one,
        ),
    )''',
    ),
    dict(
        name="boxcox_half", module="numpy", signature="x", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Box-Cox transform with fixed lambda = 0.5: `(sqrt(x) - 1) / 0.5` for `x > 0`.\n\n"
                  "Arguments:\n    x: Positive input tensor.\n\nReturns:\n    Transformed tensor.",
        ref="sp.special.boxcox(x, 0.5)",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Symbolic/JIT: elementwise only.\n"
             "- Composition: 2 * (sqrt(x) - 1) avoids division by 0.5 and stays smooth on x > 0.",
        code='''def _boxcox_half(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "boxcox_half"):
        return backend.ops.numpy.boxcox_half(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.multiply(
        backend.ops.cast(2.0, dtype),
        backend.ops.numpy.subtract(backend.ops.numpy.sqrt(x), backend.ops.cast(1.0, dtype)),
    )''',
    ),
    dict(
        name="boxcox1p_half", module="numpy", signature="x", arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Box-Cox transform of `1 + x` with fixed lambda = 0.5: `2 * (sqrt(1 + x) - 1)`.\n\n"
                  "Arguments:\n    x: Non-negative input tensor.\n\nReturns:\n    Transformed tensor.",
        ref="sp.special.boxcox1p(x, 0.5)",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Stability: 2 * x / (sqrt(1 + x) + 1) avoids catastrophic cancellation near x == 0.\n"
             "- Autodiff: denominator >= 1 on x >= 0, smooth everywhere.",
        code='''def _boxcox1p_half(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "boxcox1p_half"):
        return backend.ops.numpy.boxcox1p_half(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    one = backend.ops.cast(1.0, dtype)
    denom = backend.ops.numpy.add(backend.ops.numpy.sqrt(backend.ops.numpy.add(one, x)), one)
    return backend.ops.numpy.divide(backend.ops.numpy.multiply(backend.ops.cast(2.0, dtype), x), denom)''',
    ),
    dict(
        name="boxcox_general", module="numpy", signature="x, lmbda", arity=2, domain="positive_first",
        differentiable=True, float_output=True,
        docstring="Box-Cox transform `(x**lmbda - 1) / lmbda` for `lmbda != 0`, and `log(x)` at `lmbda == 0`.\n\n"
                  "Arguments:\n    x: Positive input tensor.\n    lmbda: Power parameter tensor.\n\nReturns:\n    Transformed tensor.",
        ref="sp.special.boxcox(x, y)",
        spec="- Dtype: result_type(x, lmbda) promoted to float.\n"
             "- Stability: uses expm1(lmbda * log(x)) / lmbda for accuracy near lmbda == 0.\n"
             "- Autodiff: double where replaces lmbda == 0 with 1 before dividing, returning log(x) at 0.",
        code='''def _boxcox_general(x, lmbda):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "boxcox_general"):
        return backend.ops.numpy.boxcox_general(x, lmbda)
    x = backend.ops.convert_to_tensor(x)
    lmbda = backend.ops.convert_to_tensor(lmbda)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, lmbda.dtype))
    x = backend.ops.cast(x, dtype)
    lmbda = backend.ops.cast(lmbda, dtype)
    log_x = backend.ops.numpy.log(x)
    is_zero = backend.ops.numpy.equal(lmbda, backend.ops.cast(0.0, dtype))
    safe_l = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(lmbda), lmbda)
    val = backend.ops.numpy.divide(
        backend.ops.numpy.expm1(backend.ops.numpy.multiply(safe_l, log_x)),
        safe_l,
    )
    return backend.ops.numpy.where(is_zero, log_x, val)''',
        naive_code='''def _boxcox_general(x, lmbda):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "boxcox_general"):
        return backend.ops.numpy.boxcox_general(x, lmbda)
    x = backend.ops.convert_to_tensor(x)
    lmbda = backend.ops.convert_to_tensor(lmbda)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, lmbda.dtype))
    x = backend.ops.cast(x, dtype)
    lmbda = backend.ops.cast(lmbda, dtype)
    log_x = backend.ops.numpy.log(x)
    val = backend.ops.numpy.divide(backend.ops.numpy.expm1(backend.ops.numpy.multiply(lmbda, log_x)), lmbda)
    return backend.ops.numpy.where(backend.ops.numpy.equal(lmbda, backend.ops.cast(0.0, dtype)), log_x, val)''',
    ),
    dict(
        name="powm1_elem", module="numpy", signature="x, y", arity=2, domain="positive_first",
        differentiable=True, float_output=True,
        docstring="Compute `x**y - 1` accurately for positive `x` via `expm1(y * log(x))`.\n\n"
                  "Arguments:\n    x: Positive base tensor.\n    y: Exponent tensor.\n\nReturns:\n    Output tensor.",
        ref="sp.special.powm1(x, y)",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Stability: expm1(y * log(x)) avoids cancellation when y * log(x) is small.",
        code='''def _powm1_elem(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "powm1_elem"):
        return backend.ops.numpy.powm1_elem(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    return backend.ops.numpy.expm1(backend.ops.numpy.multiply(y, backend.ops.numpy.log(x)))''',
    ),
    dict(
        name="gudermannian", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Gudermannian function `gd(x) = 2 * arctan(tanh(x / 2))`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Output tensor in (-pi/2, pi/2).",
        ref="(2.0 * np.arctan(np.tanh(0.5 * x.astype(np.result_type(x, np.float32))))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Stability: 2 * arctan(tanh(x / 2)) avoids exp overflow for large |x| and maps +/-inf to +/-pi/2.",
        code='''def _gudermannian(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "gudermannian"):
        return backend.ops.numpy.gudermannian(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    half = backend.ops.cast(0.5, dtype)
    two = backend.ops.cast(2.0, dtype)
    return backend.ops.numpy.multiply(two, backend.ops.numpy.arctan(backend.ops.numpy.tanh(backend.ops.numpy.multiply(half, x))))''',
    ),
    dict(
        name="inv_gudermannian", module="numpy", signature="x", arity=1, domain="unit",
        differentiable=True, float_output=True,
        docstring="Inverse Gudermannian function `2 * arctanh(tan(x / 2))` for `x` in `(-pi/2, pi/2)`.\n\n"
                  "Arguments:\n    x: Input tensor in [0, 1).\n\nReturns:\n    Output tensor.",
        ref="(2.0 * np.arctanh(np.tan(0.5 * x.astype(np.result_type(x, np.float32))))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Symbolic/JIT: elementwise only, smooth on [0, 1).",
        code='''def _inv_gudermannian(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "inv_gudermannian"):
        return backend.ops.numpy.inv_gudermannian(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    half = backend.ops.cast(0.5, dtype)
    two = backend.ops.cast(2.0, dtype)
    return backend.ops.numpy.multiply(two, backend.ops.numpy.arctanh(backend.ops.numpy.tan(backend.ops.numpy.multiply(half, x))))''',
    ),
    dict(
        name="gauss_logpdf_std", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Log probability density of a standard normal distribution: `-0.5 * (x**2 + log(2 * pi))`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Log-PDF tensor.",
        ref="(-0.5 * (np.square(x.astype(np.result_type(x, np.float32))) + np.log(2.0 * np.pi))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: elementwise quadratic minus constant 0.5 * log(2 * pi).",
        code='''def _gauss_logpdf_std(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "gauss_logpdf_std"):
        return backend.ops.numpy.gauss_logpdf_std(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    c = backend.ops.cast(0.5 * python_math.log(2.0 * python_math.pi), dtype)
    half = backend.ops.cast(0.5, dtype)
    return backend.ops.numpy.negative(
        backend.ops.numpy.add(backend.ops.numpy.multiply(half, backend.ops.numpy.square(x)), c)
    )''',
    ),
    dict(
        name="laplace_logpdf_std", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Log probability density of a standard Laplace(0, 1) distribution: `-|x| - log(2)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Log-PDF tensor.",
        ref="(-np.abs(x.astype(np.result_type(x, np.float32))) - np.log(2.0)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: elementwise -abs(x) - log(2).",
        code='''def _laplace_logpdf_std(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "laplace_logpdf_std"):
        return backend.ops.numpy.laplace_logpdf_std(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    log2 = backend.ops.cast(python_math.log(2.0), dtype)
    return backend.ops.numpy.subtract(backend.ops.numpy.negative(backend.ops.numpy.abs(x)), log2)''',
    ),
    dict(
        name="cauchy_logpdf_std", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Log probability density of a standard Cauchy(0, 1) distribution: `-log(pi) - log1p(x**2)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Log-PDF tensor.",
        ref="(-np.log(np.pi) - np.log1p(np.square(x.astype(np.result_type(x, np.float32))))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Stability: uses log1p(square(x)) for accuracy near x == 0.",
        code='''def _cauchy_logpdf_std(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "cauchy_logpdf_std"):
        return backend.ops.numpy.cauchy_logpdf_std(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    log_pi = backend.ops.cast(python_math.log(python_math.pi), dtype)
    return backend.ops.numpy.negative(
        backend.ops.numpy.add(log_pi, backend.ops.numpy.log1p(backend.ops.numpy.square(x)))
    )''',
    ),
    dict(
        name="logistic_logpdf_std", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Log probability density of a standard Logistic(0, 1) distribution: `-|x| - 2 * log1p(exp(-|x|))`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Log-PDF tensor.",
        ref="(-np.abs(x.astype(np.result_type(x, np.float32))) - 2.0 * np.log1p(np.exp(-np.abs(x.astype(np.result_type(x, np.float32)))))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Stability: symmetric -|x| - 2 * log1p(exp(-|x|)) avoids overflow at large |x| and maps +/-inf to -inf.",
        code='''def _logistic_logpdf_std(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "logistic_logpdf_std"):
        return backend.ops.numpy.logistic_logpdf_std(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    abs_x = backend.ops.numpy.abs(x)
    two = backend.ops.cast(2.0, dtype)
    term = backend.ops.numpy.multiply(two, backend.ops.numpy.log1p(backend.ops.numpy.exp(backend.ops.numpy.negative(abs_x))))
    return backend.ops.numpy.negative(backend.ops.numpy.add(abs_x, term))''',
    ),
    dict(
        name="rayleigh_logpdf_unit", module="numpy", signature="x", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Log probability density of a unit-scale Rayleigh distribution: `log(x) - 0.5 * x**2` for `x > 0`.\n\n"
                  "Arguments:\n    x: Positive input tensor.\n\nReturns:\n    Log-PDF tensor.",
        ref="(np.log(x.astype(np.result_type(x, np.float32))) - 0.5 * np.square(x.astype(np.result_type(x, np.float32)))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: log(x) - 0.5 * square(x) on positive inputs.",
        code='''def _rayleigh_logpdf_unit(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "rayleigh_logpdf_unit"):
        return backend.ops.numpy.rayleigh_logpdf_unit(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    half = backend.ops.cast(0.5, dtype)
    return backend.ops.numpy.subtract(
        backend.ops.numpy.log(x), backend.ops.numpy.multiply(half, backend.ops.numpy.square(x))
    )''',
    ),
    dict(
        name="lognormal_logpdf_std", module="numpy", signature="x", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Log probability density of a standard LogNormal(0, 1) distribution for `x > 0`.\n\n"
                  "Arguments:\n    x: Positive input tensor.\n\nReturns:\n    Log-PDF tensor.",
        ref="(-np.log(x.astype(np.result_type(x, np.float32))) - 0.5 * np.square(np.log(x.astype(np.result_type(x, np.float32)))) - 0.5 * np.log(2.0 * np.pi)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: -log(x) - 0.5 * log(x)**2 - 0.5 * log(2 * pi).",
        code='''def _lognormal_logpdf_std(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "lognormal_logpdf_std"):
        return backend.ops.numpy.lognormal_logpdf_std(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    lx = backend.ops.numpy.log(x)
    half = backend.ops.cast(0.5, dtype)
    c = backend.ops.cast(0.5 * python_math.log(2.0 * python_math.pi), dtype)
    return backend.ops.numpy.negative(
        backend.ops.numpy.add(backend.ops.numpy.add(lx, backend.ops.numpy.multiply(half, backend.ops.numpy.square(lx))), c)
    )''',
    ),
    dict(
        name="log_expit_stable", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Numerically stable log of the logistic sigmoid `log(1 / (1 + exp(-x)))`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Output tensor.",
        ref="sp.special.log_expit(x.astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Stability: -log1p(exp(-|x|)) + min(x, 0) avoids overflow for both large positive and large negative x.",
        code='''def _log_expit_stable(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "log_expit_stable"):
        return backend.ops.numpy.log_expit_stable(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    zero = backend.ops.cast(0.0, dtype)
    neg_abs = backend.ops.numpy.negative(backend.ops.numpy.abs(x))
    return backend.ops.numpy.subtract(
        backend.ops.numpy.minimum(x, zero),
        backend.ops.numpy.log1p(backend.ops.numpy.exp(neg_abs)),
    )''',
        naive_code='''def _log_expit_stable(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "log_expit_stable"):
        return backend.ops.numpy.log_expit_stable(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.negative(backend.ops.numpy.log1p(backend.ops.numpy.exp(backend.ops.numpy.negative(x))))''',
    ),
    dict(
        name="log1mexp_pos", module="numpy", signature="x", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Numerically stable `log(1 - exp(-x))` for `x > 0`.\n\n"
                  "Arguments:\n    x: Positive input tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(x <= np.log(2.0), np.log(-np.expm1(-x)), np.log1p(-np.exp(-x))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Stability: splits at log(2): log(-expm1(-x)) for small x and log1p(-exp(-x)) for large x.\n"
             "- Autodiff: double where masks each branch input away from singularity before log/log1p.",
        code='''def _log1mexp_pos(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "log1mexp_pos"):
        return backend.ops.numpy.log1mexp_pos(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    thresh = backend.ops.cast(python_math.log(2.0), dtype)
    small = backend.ops.numpy.less_equal(x, thresh)
    safe_small = backend.ops.numpy.where(small, x, thresh)
    safe_large = backend.ops.numpy.where(small, thresh, x)
    branch_small = backend.ops.numpy.log(backend.ops.numpy.negative(backend.ops.numpy.expm1(backend.ops.numpy.negative(safe_small))))
    branch_large = backend.ops.numpy.log1p(backend.ops.numpy.negative(backend.ops.numpy.exp(backend.ops.numpy.negative(safe_large))))
    return backend.ops.numpy.where(small, branch_small, branch_large)''',
    ),
    dict(
        name="log1pexp_stable", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Numerically stable `log(1 + exp(x))` without overflow for large positive `x`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Output tensor.",
        ref="(np.maximum(x.astype(np.result_type(x, np.float32)), 0.0) + np.log1p(np.exp(-np.abs(x.astype(np.result_type(x, np.float32)))))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Stability: max(x, 0) + log1p(exp(-|x|)) avoids exp overflow for large positive x and maps +inf -> +inf, -inf -> 0.",
        code='''def _log1pexp_stable(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "log1pexp_stable"):
        return backend.ops.numpy.log1pexp_stable(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    zero = backend.ops.cast(0.0, dtype)
    return backend.ops.numpy.add(
        backend.ops.numpy.maximum(x, zero),
        backend.ops.numpy.log1p(backend.ops.numpy.exp(backend.ops.numpy.negative(backend.ops.numpy.abs(x)))),
    )''',
        naive_code='''def _log1pexp_stable(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "log1pexp_stable"):
        return backend.ops.numpy.log1pexp_stable(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.log1p(backend.ops.numpy.exp(x))''',
    ),
    dict(
        name="inv_softplus_pos", module="numpy", signature="x", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Inverse softplus `x + log(-expm1(-x))` for `x > 0`.\n\n"
                  "Arguments:\n    x: Positive input tensor.\n\nReturns:\n    Output tensor.",
        ref="(x.astype(np.result_type(x, np.float32)) + np.log(-np.expm1(-x.astype(np.result_type(x, np.float32))))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Stability: x + log(-expm1(-x)) avoids exp(x) overflow for large x > 0.",
        code='''def _inv_softplus_pos(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "inv_softplus_pos"):
        return backend.ops.numpy.inv_softplus_pos(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.add(
        x,
        backend.ops.numpy.log(backend.ops.numpy.negative(backend.ops.numpy.expm1(backend.ops.numpy.negative(x)))),
    )''',
    ),
    dict(
        name="sech_elem", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Hyperbolic secant `1 / cosh(x)` computed stably as `2 * exp(-|x|) / (1 + exp(-2|x|))`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Output tensor in (0, 1].",
        ref="(2.0 * np.exp(-np.abs(x.astype(np.result_type(x, np.float32)))) / (1.0 + np.exp(-2.0 * np.abs(x.astype(np.result_type(x, np.float32)))))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Stability: uses exp(-|x|) form so large |x| and +/-inf cleanly evaluate to 0 without cosh overflow.",
        code='''def _sech_elem(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sech_elem"):
        return backend.ops.numpy.sech_elem(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    e = backend.ops.numpy.exp(backend.ops.numpy.negative(backend.ops.numpy.abs(x)))
    two = backend.ops.cast(2.0, dtype)
    one = backend.ops.cast(1.0, dtype)
    return backend.ops.numpy.divide(
        backend.ops.numpy.multiply(two, e),
        backend.ops.numpy.add(one, backend.ops.numpy.square(e)),
    )''',
    ),
    dict(
        name="csch_pos", module="numpy", signature="x", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Hyperbolic cosecant `1 / sinh(x)` for positive `x`, computed stably via `expm1`.\n\n"
                  "Arguments:\n    x: Positive input tensor.\n\nReturns:\n    Output tensor.",
        ref="(1.0 / np.sinh(x.astype(np.result_type(x, np.float32)))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Stability: 2 * exp(-x) / (-expm1(-2x)) avoids sinh overflow for large positive x.",
        code='''def _csch_pos(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "csch_pos"):
        return backend.ops.numpy.csch_pos(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    two = backend.ops.cast(2.0, dtype)
    num = backend.ops.numpy.multiply(two, backend.ops.numpy.exp(backend.ops.numpy.negative(x)))
    den = backend.ops.numpy.negative(backend.ops.numpy.expm1(backend.ops.numpy.multiply(backend.ops.cast(-2.0, dtype), x)))
    return backend.ops.numpy.divide(num, den)''',
    ),
    dict(
        name="coth_pos", module="numpy", signature="x", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Hyperbolic cotangent `cosh(x) / sinh(x)` for positive `x`.\n\n"
                  "Arguments:\n    x: Positive input tensor.\n\nReturns:\n    Output tensor.",
        ref="(1.0 / np.tanh(x.astype(np.result_type(x, np.float32)))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: 1 / tanh(x) is bounded and smooth on x >= 1.",
        code='''def _coth_pos(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "coth_pos"):
        return backend.ops.numpy.coth_pos(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.divide(backend.ops.cast(1.0, dtype), backend.ops.numpy.tanh(x))''',
    ),
    dict(
        name="cos_minus_one", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Accurate `cos(x) - 1` computed as `-2 * sin(x / 2)**2` to avoid cancellation near 0.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Output tensor in [-2, 0].",
        ref="(-2.0 * np.square(np.sin(0.5 * x.astype(np.result_type(x, np.float32))))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Stability: half-angle identity -2 * sin(x / 2)**2 preserves precision near x == 0.",
        code='''def _cos_minus_one(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "cos_minus_one"):
        return backend.ops.numpy.cos_minus_one(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    half_x = backend.ops.numpy.multiply(backend.ops.cast(0.5, dtype), x)
    return backend.ops.numpy.multiply(backend.ops.cast(-2.0, dtype), backend.ops.numpy.square(backend.ops.numpy.sin(half_x)))''',
    ),
    dict(
        name="atan_over_x", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Cardinal arctangent `arctan(x) / x`, equal to `1` at `x == 0`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(x == 0, 1.0, np.arctan(x) / np.where(x == 0, 1.0, x)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: double where replaces x == 0 with 1 before dividing, then selects 1 at x == 0.",
        code='''def _atan_over_x(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "atan_over_x"):
        return backend.ops.numpy.atan_over_x(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    is_zero = backend.ops.numpy.equal(x, backend.ops.cast(0.0, dtype))
    safe_x = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(x), x)
    out = backend.ops.numpy.divide(backend.ops.numpy.arctan(safe_x), safe_x)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(out), out)''',
        naive_code='''def _atan_over_x(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "atan_over_x"):
        return backend.ops.numpy.atan_over_x(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    out = backend.ops.numpy.divide(backend.ops.numpy.arctan(x), x)
    return backend.ops.numpy.where(backend.ops.numpy.equal(x, backend.ops.cast(0.0, dtype)), backend.ops.numpy.ones_like(out), out)''',
    ),
    dict(
        name="tanh_over_x", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Cardinal hyperbolic tangent `tanh(x) / x`, equal to `1` at `x == 0`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(x == 0, 1.0, np.tanh(x) / np.where(x == 0, 1.0, x)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: double where masks x == 0 before dividing so gradient at 0 is finite.",
        code='''def _tanh_over_x(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "tanh_over_x"):
        return backend.ops.numpy.tanh_over_x(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    is_zero = backend.ops.numpy.equal(x, backend.ops.cast(0.0, dtype))
    safe_x = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(x), x)
    out = backend.ops.numpy.divide(backend.ops.numpy.tanh(safe_x), safe_x)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(out), out)''',
        naive_code='''def _tanh_over_x(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "tanh_over_x"):
        return backend.ops.numpy.tanh_over_x(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    out = backend.ops.numpy.divide(backend.ops.numpy.tanh(x), x)
    return backend.ops.numpy.where(backend.ops.numpy.equal(x, backend.ops.cast(0.0, dtype)), backend.ops.numpy.ones_like(out), out)''',
    ),
    dict(
        name="log1p_over_x", module="numpy", signature="x", arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Relative logarithm `log1p(x) / x` for `x >= 0`, equal to `1` at `x == 0`.\n\n"
                  "Arguments:\n    x: Non-negative input tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(x == 0, 1.0, np.log1p(x) / np.where(x == 0, 1.0, x)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: double where replaces x == 0 with 1 before log1p(x)/x so gradient at 0 is finite.",
        code='''def _log1p_over_x(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "log1p_over_x"):
        return backend.ops.numpy.log1p_over_x(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    is_zero = backend.ops.numpy.equal(x, backend.ops.cast(0.0, dtype))
    safe_x = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(x), x)
    out = backend.ops.numpy.divide(backend.ops.numpy.log1p(safe_x), safe_x)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(out), out)''',
        naive_code='''def _log1p_over_x(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "log1p_over_x"):
        return backend.ops.numpy.log1p_over_x(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    out = backend.ops.numpy.divide(backend.ops.numpy.log1p(x), x)
    return backend.ops.numpy.where(backend.ops.numpy.equal(x, backend.ops.cast(0.0, dtype)), backend.ops.numpy.ones_like(out), out)''',
    ),
    dict(
        name="asinh_over_x", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Cardinal inverse hyperbolic sine `arcsinh(x) / x`, equal to `1` at `x == 0`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(x == 0, 1.0, np.arcsinh(x) / np.where(x == 0, 1.0, x)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: double where guards x == 0 before division so 0/0 never enters the graph.",
        code='''def _asinh_over_x(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "asinh_over_x"):
        return backend.ops.numpy.asinh_over_x(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    is_zero = backend.ops.numpy.equal(x, backend.ops.cast(0.0, dtype))
    safe_x = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(x), x)
    out = backend.ops.numpy.divide(backend.ops.numpy.arcsinh(safe_x), safe_x)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(out), out)''',
        naive_code='''def _asinh_over_x(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "asinh_over_x"):
        return backend.ops.numpy.asinh_over_x(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    out = backend.ops.numpy.divide(backend.ops.numpy.arcsinh(x), x)
    return backend.ops.numpy.where(backend.ops.numpy.equal(x, backend.ops.cast(0.0, dtype)), backend.ops.numpy.ones_like(out), out)''',
    ),
    dict(
        name="one_minus_cos_over_x2", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Compute `(1 - cos(x)) / x**2`, equal to `0.5` at `x == 0`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(x == 0, 0.5, 2.0 * np.square(np.sin(0.5 * x) / np.where(x == 0, 1.0, x))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Stability: uses 2 * (sin(x/2) / x)**2 to avoid cancellation near 0.\n"
             "- Autodiff: double where masks x == 0 to 1 before dividing, returning 0.5 at 0.",
        code='''def _one_minus_cos_over_x2(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "one_minus_cos_over_x2"):
        return backend.ops.numpy.one_minus_cos_over_x2(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    half = backend.ops.cast(0.5, dtype)
    two = backend.ops.cast(2.0, dtype)
    is_zero = backend.ops.numpy.equal(x, backend.ops.cast(0.0, dtype))
    safe_x = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(x), x)
    ratio = backend.ops.numpy.divide(backend.ops.numpy.sin(backend.ops.numpy.multiply(half, safe_x)), safe_x)
    out = backend.ops.numpy.multiply(two, backend.ops.numpy.square(ratio))
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.full_like(out, 0.5), out)''',
        naive_code='''def _one_minus_cos_over_x2(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "one_minus_cos_over_x2"):
        return backend.ops.numpy.one_minus_cos_over_x2(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    out = backend.ops.numpy.divide(backend.ops.numpy.subtract(backend.ops.cast(1.0, dtype), backend.ops.numpy.cos(x)), backend.ops.numpy.square(x))
    return backend.ops.numpy.where(backend.ops.numpy.equal(x, backend.ops.cast(0.0, dtype)), backend.ops.numpy.full_like(out, 0.5), out)''',
    ),
    dict(
        name="smooth_abs_eps", module="numpy", signature="x, eps=1e-4", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Smooth approximation to `|x|`: `sqrt(x**2 + eps**2) - eps`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    eps: Positive smoothing constant.\n\nReturns:\n    Output tensor.",
        ref="(np.sqrt(np.square(x.astype(np.result_type(x, np.float32))) + 1e-8) - 1e-4).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: eps**2 > 0 keeps sqrt strictly positive so gradients are smooth at x == 0.",
        code='''def _smooth_abs_eps(x, eps=1e-4):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "smooth_abs_eps"):
        return backend.ops.numpy.smooth_abs_eps(x, eps=eps)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    e = backend.ops.cast(eps, dtype)
    return backend.ops.numpy.subtract(
        backend.ops.numpy.sqrt(backend.ops.numpy.add(backend.ops.numpy.square(x), backend.ops.numpy.square(e))),
        e,
    )''',
    ),
    dict(
        name="signed_log1p", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Signed log1p compression `sign(x) * log1p(|x|)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Compressed tensor.",
        ref="(np.sign(x.astype(np.result_type(x, np.float32))) * np.log1p(np.abs(x.astype(np.result_type(x, np.float32))))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: sign(x) * log1p(abs(x)), monotonic and defined for all real x.",
        code='''def _signed_log1p(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "signed_log1p"):
        return backend.ops.numpy.signed_log1p(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.multiply(backend.ops.numpy.sign(x), backend.ops.numpy.log1p(backend.ops.numpy.abs(x)))''',
    ),
    dict(
        name="signed_expm1", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Inverse of signed_log1p: `sign(x) * expm1(|x|)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Expanded tensor.",
        ref="(np.sign(x.astype(np.result_type(x, np.float32))) * np.expm1(np.abs(x.astype(np.result_type(x, np.float32))))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: sign(x) * expm1(abs(x)), exact inverse of signed_log1p.",
        code='''def _signed_expm1(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "signed_expm1"):
        return backend.ops.numpy.signed_expm1(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.multiply(backend.ops.numpy.sign(x), backend.ops.numpy.expm1(backend.ops.numpy.abs(x)))''',
    ),
    dict(
        name="soft_clamp_unit", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Smoothly clamp `x` into `(-1, 1)` via `x / sqrt(1 + x**2)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Output tensor in (-1, 1).",
        ref="np.where(np.isinf(x), np.sign(x), x / np.sqrt(1.0 + np.square(x))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Edges: maps +/-inf to +/-1 via where(isinf(x), sign(x), ...), avoiding inf/inf NaN.\n"
             "- Autodiff: double where masks inf before squaring.",
        code='''def _soft_clamp_unit(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "soft_clamp_unit"):
        return backend.ops.numpy.soft_clamp_unit(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    inf_mask = backend.ops.numpy.isinf(x)
    safe_x = backend.ops.numpy.where(inf_mask, backend.ops.numpy.zeros_like(x), x)
    one = backend.ops.cast(1.0, dtype)
    val = backend.ops.numpy.divide(safe_x, backend.ops.numpy.sqrt(backend.ops.numpy.add(one, backend.ops.numpy.square(safe_x))))
    return backend.ops.numpy.where(inf_mask, backend.ops.numpy.sign(x), val)''',
        naive_code='''def _soft_clamp_unit(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "soft_clamp_unit"):
        return backend.ops.numpy.soft_clamp_unit(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.divide(x, backend.ops.numpy.sqrt(backend.ops.numpy.add(backend.ops.cast(1.0, dtype), backend.ops.numpy.square(x))))''',
    ),
    dict(
        name="log_one_minus_sigmoid", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Numerically stable `log(1 - sigmoid(x)) = -max(x, 0) - log1p(exp(-|x|))`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Output tensor.",
        ref="(-np.maximum(x.astype(np.result_type(x, np.float32)), 0.0) - np.log1p(np.exp(-np.abs(x.astype(np.result_type(x, np.float32)))))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Stability: -max(x, 0) - log1p(exp(-|x|)) avoids underflow/overflow across all real x.",
        code='''def _log_one_minus_sigmoid(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "log_one_minus_sigmoid"):
        return backend.ops.numpy.log_one_minus_sigmoid(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    zero = backend.ops.cast(0.0, dtype)
    return backend.ops.numpy.negative(
        backend.ops.numpy.add(
            backend.ops.numpy.maximum(x, zero),
            backend.ops.numpy.log1p(backend.ops.numpy.exp(backend.ops.numpy.negative(backend.ops.numpy.abs(x)))),
        )
    )''',
    ),
    dict(
        name="kl_bernoulli", module="numpy", signature="p, q", arity=2, domain="unit",
        differentiable=True, float_output=True,
        docstring="Elementwise Bernoulli KL divergence `p * log(p/q) + (1-p) * log((1-p)/(1-q))` with `0*log(0)=0`.\n\n"
                  "Arguments:\n    p: Target probability tensor in [0, 1).\n    q: Predicted probability tensor in [0, 1).\n\nReturns:\n    Output tensor.",
        ref="sp.special.rel_entr(x, y) + sp.special.rel_entr(1.0 - x, 1.0 - y)",
        spec="- Dtype: result_type(p, q) promoted to float.\n"
             "- Autodiff: double where masks zero-probability branches to 1 before log/divide so p==0 or q==0 never yields NaN grads.\n"
             "- Edges: matches rel_entr(p, q) + rel_entr(1 - p, 1 - q) at boundary 0.",
        code='''def _kl_bernoulli(p, q):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "kl_bernoulli"):
        return backend.ops.numpy.kl_bernoulli(p, q)
    p = backend.ops.convert_to_tensor(p)
    q = backend.ops.convert_to_tensor(q)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(p.dtype, q.dtype))
    p = backend.ops.cast(p, dtype)
    q = backend.ops.cast(q, dtype)
    zero = backend.ops.cast(0.0, dtype)
    one = backend.ops.cast(1.0, dtype)
    pos = backend.ops.numpy.logical_and(backend.ops.numpy.greater(p, zero), backend.ops.numpy.greater(q, zero))
    sp_ = backend.ops.numpy.where(pos, p, backend.ops.numpy.ones_like(p))
    sq_ = backend.ops.numpy.where(pos, q, backend.ops.numpy.ones_like(q))
    t1_val = backend.ops.numpy.multiply(sp_, backend.ops.numpy.log(backend.ops.numpy.divide(sp_, sq_)))
    t1_other = backend.ops.numpy.where(backend.ops.numpy.equal(p, zero), backend.ops.numpy.zeros_like(t1_val), backend.ops.numpy.full_like(t1_val, float("inf")))
    t1 = backend.ops.numpy.where(pos, t1_val, t1_other)
    p1 = backend.ops.numpy.subtract(one, p)
    q1 = backend.ops.numpy.subtract(one, q)
    pos1 = backend.ops.numpy.logical_and(backend.ops.numpy.greater(p1, zero), backend.ops.numpy.greater(q1, zero))
    sp1 = backend.ops.numpy.where(pos1, p1, backend.ops.numpy.ones_like(p1))
    sq1 = backend.ops.numpy.where(pos1, q1, backend.ops.numpy.ones_like(q1))
    t2_val = backend.ops.numpy.multiply(sp1, backend.ops.numpy.log(backend.ops.numpy.divide(sp1, sq1)))
    t2_other = backend.ops.numpy.where(backend.ops.numpy.equal(p1, zero), backend.ops.numpy.zeros_like(t2_val), backend.ops.numpy.full_like(t2_val, float("inf")))
    t2 = backend.ops.numpy.where(pos1, t2_val, t2_other)
    return backend.ops.numpy.add(t1, t2)''',
        naive_code='''def _kl_bernoulli(p, q):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "kl_bernoulli"):
        return backend.ops.numpy.kl_bernoulli(p, q)
    p = backend.ops.convert_to_tensor(p)
    q = backend.ops.convert_to_tensor(q)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(p.dtype, q.dtype))
    p = backend.ops.cast(p, dtype)
    q = backend.ops.cast(q, dtype)
    one = backend.ops.cast(1.0, dtype)
    t1 = backend.ops.numpy.multiply(p, backend.ops.numpy.log(backend.ops.numpy.divide(p, q)))
    t2 = backend.ops.numpy.multiply(backend.ops.numpy.subtract(one, p), backend.ops.numpy.log(backend.ops.numpy.divide(backend.ops.numpy.subtract(one, p), backend.ops.numpy.subtract(one, q))))
    return backend.ops.numpy.add(t1, t2)''',
    ),
    dict(
        name="hellinger_sq_elem", module="numpy", signature="p, q", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Elementwise squared Hellinger term `0.5 * (sqrt(p) - sqrt(q))**2` for positive inputs.\n\n"
                  "Arguments:\n    p: Positive tensor.\n    q: Positive tensor.\n\nReturns:\n    Output tensor.",
        ref="(0.5 * np.square(np.sqrt(x.astype(np.result_type(x, y, np.float32))) - np.sqrt(y.astype(np.result_type(x, y, np.float32))))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(p, q) promoted to float.\n"
             "- Composition: 0.5 * square(sqrt(p) - sqrt(q)).",
        code='''def _hellinger_sq_elem(p, q):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "hellinger_sq_elem"):
        return backend.ops.numpy.hellinger_sq_elem(p, q)
    p = backend.ops.convert_to_tensor(p)
    q = backend.ops.convert_to_tensor(q)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(p.dtype, q.dtype))
    p = backend.ops.cast(p, dtype)
    q = backend.ops.cast(q, dtype)
    diff = backend.ops.numpy.subtract(backend.ops.numpy.sqrt(p), backend.ops.numpy.sqrt(q))
    return backend.ops.numpy.multiply(backend.ops.cast(0.5, dtype), backend.ops.numpy.square(diff))''',
    ),
    dict(
        name="symmetric_rel_diff", module="numpy", signature="x, y", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Symmetric relative difference `2 * |x - y| / (|x| + |y|)`, returning `0` when both are `0`.\n\n"
                  "Arguments:\n    x: Non-negative tensor.\n    y: Non-negative tensor.\n\nReturns:\n    Output tensor in [0, 2].",
        ref="np.where((np.abs(x) + np.abs(y)) == 0, 0.0, 2.0 * np.abs(x - y) / np.where((np.abs(x) + np.abs(y)) == 0, 1.0, np.abs(x) + np.abs(y))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Autodiff: double where masks zero denominator to 1 before dividing, then selects 0 where denom == 0.",
        code='''def _symmetric_rel_diff(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "symmetric_rel_diff"):
        return backend.ops.numpy.symmetric_rel_diff(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    denom = backend.ops.numpy.add(backend.ops.numpy.abs(x), backend.ops.numpy.abs(y))
    is_zero = backend.ops.numpy.equal(denom, backend.ops.cast(0.0, dtype))
    safe_d = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(denom), denom)
    val = backend.ops.numpy.divide(
        backend.ops.numpy.multiply(backend.ops.cast(2.0, dtype), backend.ops.numpy.abs(backend.ops.numpy.subtract(x, y))),
        safe_d,
    )
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(val), val)''',
        naive_code='''def _symmetric_rel_diff(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "symmetric_rel_diff"):
        return backend.ops.numpy.symmetric_rel_diff(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    denom = backend.ops.numpy.add(backend.ops.numpy.abs(x), backend.ops.numpy.abs(y))
    val = backend.ops.numpy.divide(
        backend.ops.numpy.multiply(backend.ops.cast(2.0, dtype), backend.ops.numpy.abs(backend.ops.numpy.subtract(x, y))),
        denom,
    )
    return backend.ops.numpy.where(backend.ops.numpy.equal(denom, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(val), val)''',
    ),
    dict(
        name="itakura_saito_elem", module="numpy", signature="x, y", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Elementwise Itakura-Saito divergence `x / y - log(x / y) - 1` for positive `x, y`.\n\n"
                  "Arguments:\n    x: Positive tensor.\n    y: Positive tensor.\n\nReturns:\n    Non-negative divergence tensor.",
        ref="(x.astype(np.result_type(x, y, np.float32)) / y.astype(np.result_type(x, y, np.float32)) - np.log(x.astype(np.result_type(x, y, np.float32)) / y.astype(np.result_type(x, y, np.float32))) - 1.0).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Composition: ratio - log(ratio) - 1 where ratio = x / y on positive inputs.",
        code='''def _itakura_saito_elem(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "itakura_saito_elem"):
        return backend.ops.numpy.itakura_saito_elem(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    ratio = backend.ops.numpy.divide(x, y)
    return backend.ops.numpy.subtract(
        backend.ops.numpy.subtract(ratio, backend.ops.numpy.log(ratio)),
        backend.ops.cast(1.0, dtype),
    )''',
    ),
    dict(
        name="harmonic_pair", module="numpy", signature="x, y", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Elementwise harmonic mean `2 * x * y / (x + y)` for non-negative `x, y`, returning `0` if `x + y == 0`.\n\n"
                  "Arguments:\n    x: Non-negative tensor.\n    y: Non-negative tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where((x + y) == 0, 0.0, 2.0 * x * y / np.where((x + y) == 0, 1.0, x + y)).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Autodiff: double where guards x + y == 0 before dividing so all-zero inputs yield finite gradients.",
        code='''def _harmonic_pair(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "harmonic_pair"):
        return backend.ops.numpy.harmonic_pair(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    s = backend.ops.numpy.add(x, y)
    is_zero = backend.ops.numpy.equal(s, backend.ops.cast(0.0, dtype))
    safe_s = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(s), s)
    val = backend.ops.numpy.divide(
        backend.ops.numpy.multiply(backend.ops.cast(2.0, dtype), backend.ops.numpy.multiply(x, y)),
        safe_s,
    )
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(val), val)''',
        naive_code='''def _harmonic_pair(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "harmonic_pair"):
        return backend.ops.numpy.harmonic_pair(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    s = backend.ops.numpy.add(x, y)
    val = backend.ops.numpy.divide(
        backend.ops.numpy.multiply(backend.ops.cast(2.0, dtype), backend.ops.numpy.multiply(x, y)),
        s,
    )
    return backend.ops.numpy.where(backend.ops.numpy.equal(s, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(val), val)''',
    ),
    dict(
        name="geometric_pair", module="numpy", signature="x, y", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Elementwise geometric mean `sqrt(x * y)` computed stably as `exp(0.5 * (log(x) + log(y)))` for positive `x, y`.\n\n"
                  "Arguments:\n    x: Positive tensor.\n    y: Positive tensor.\n\nReturns:\n    Output tensor.",
        ref="np.exp(0.5 * (np.log(x.astype(np.result_type(x, y, np.float32))) + np.log(y.astype(np.result_type(x, y, np.float32))))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Stability: log-space exp(0.5 * (log(x) + log(y))) avoids overflow of x * y.",
        code='''def _geometric_pair(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "geometric_pair"):
        return backend.ops.numpy.geometric_pair(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    half = backend.ops.cast(0.5, dtype)
    return backend.ops.numpy.exp(
        backend.ops.numpy.multiply(half, backend.ops.numpy.add(backend.ops.numpy.log(x), backend.ops.numpy.log(y)))
    )''',
    ),
    dict(
        name="logarithmic_mean_pair", module="numpy", signature="x, y", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Logarithmic mean `(x - y) / (log(x) - log(y))` for positive `x, y`, equal to `x` when `x == y`.\n\n"
                  "Arguments:\n    x: Positive tensor.\n    y: Positive tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(x == y, x, (x - y) / np.where(x == y, 1.0, np.log(x) - np.log(y))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Autodiff: double where masks x == y before dividing by log(x) - log(y), returning x at equality.",
        code='''def _logarithmic_mean_pair(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "logarithmic_mean_pair"):
        return backend.ops.numpy.logarithmic_mean_pair(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    eq = backend.ops.numpy.equal(x, y)
    denom = backend.ops.numpy.subtract(backend.ops.numpy.log(x), backend.ops.numpy.log(y))
    safe_d = backend.ops.numpy.where(eq, backend.ops.numpy.ones_like(denom), denom)
    val = backend.ops.numpy.divide(backend.ops.numpy.subtract(x, y), safe_d)
    return backend.ops.numpy.where(eq, x, val)''',
        naive_code='''def _logarithmic_mean_pair(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "logarithmic_mean_pair"):
        return backend.ops.numpy.logarithmic_mean_pair(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    val = backend.ops.numpy.divide(backend.ops.numpy.subtract(x, y), backend.ops.numpy.subtract(backend.ops.numpy.log(x), backend.ops.numpy.log(y)))
    return backend.ops.numpy.where(backend.ops.numpy.equal(x, y), x, val)''',
    ),
    dict(
        name="heronian_mean_pair", module="numpy", signature="x, y", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Heronian mean `(x + sqrt(x * y) + y) / 3` for positive `x, y`.\n\n"
                  "Arguments:\n    x: Positive tensor.\n    y: Positive tensor.\n\nReturns:\n    Output tensor.",
        ref="((x.astype(np.result_type(x, y, np.float32)) + np.sqrt(x.astype(np.result_type(x, y, np.float32)) * y.astype(np.result_type(x, y, np.float32))) + y.astype(np.result_type(x, y, np.float32))) / 3.0).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Composition: (x + sqrt(x * y) + y) / 3 on positive inputs.",
        code='''def _heronian_mean_pair(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "heronian_mean_pair"):
        return backend.ops.numpy.heronian_mean_pair(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    gm = backend.ops.numpy.sqrt(backend.ops.numpy.multiply(x, y))
    return backend.ops.numpy.divide(
        backend.ops.numpy.add(backend.ops.numpy.add(x, gm), y),
        backend.ops.cast(3.0, dtype),
    )''',
    ),
    dict(
        name="contraharmonic_pair", module="numpy", signature="x, y", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Elementwise contraharmonic mean `(x**2 + y**2) / (x + y)` for non-negative `x, y`, returning `0` if `x + y == 0`.\n\n"
                  "Arguments:\n    x: Non-negative tensor.\n    y: Non-negative tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where((x + y) == 0, 0.0, (x**2 + y**2) / np.where((x + y) == 0, 1.0, x + y)).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Autodiff: double where masks x + y == 0 to 1 before dividing, returning 0 at (0, 0).",
        code='''def _contraharmonic_pair(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "contraharmonic_pair"):
        return backend.ops.numpy.contraharmonic_pair(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    s = backend.ops.numpy.add(x, y)
    is_zero = backend.ops.numpy.equal(s, backend.ops.cast(0.0, dtype))
    safe_s = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(s), s)
    num = backend.ops.numpy.add(backend.ops.numpy.square(x), backend.ops.numpy.square(y))
    val = backend.ops.numpy.divide(num, safe_s)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(val), val)''',
        naive_code='''def _contraharmonic_pair(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "contraharmonic_pair"):
        return backend.ops.numpy.contraharmonic_pair(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    s = backend.ops.numpy.add(x, y)
    val = backend.ops.numpy.divide(backend.ops.numpy.add(backend.ops.numpy.square(x), backend.ops.numpy.square(y)), s)
    return backend.ops.numpy.where(backend.ops.numpy.equal(s, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(val), val)''',
    ),
    dict(
        name="logsubexp_ordered", module="numpy", signature="x, y", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Compute `log(exp(max(x, y)) - exp(min(x, y)))` when `x != y`, returning `-inf` at `x == y`.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n\nReturns:\n    Output tensor.",
        ref="np.where(x == y, -np.inf, np.maximum(x, y) + np.log(-np.expm1(-np.where(x == y, 1.0, np.abs(x - y))))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Stability: max(x, y) + log(-expm1(-|x - y|)) avoids overflow.\n"
             "- Autodiff: double where masks x == y before log(-expm1(...)), returning -inf at equality.",
        code='''def _logsubexp_ordered(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "logsubexp_ordered"):
        return backend.ops.numpy.logsubexp_ordered(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    eq = backend.ops.numpy.equal(x, y)
    diff = backend.ops.numpy.abs(backend.ops.numpy.subtract(x, y))
    safe_diff = backend.ops.numpy.where(eq, backend.ops.numpy.ones_like(diff), diff)
    val = backend.ops.numpy.add(
        backend.ops.numpy.maximum(x, y),
        backend.ops.numpy.log(backend.ops.numpy.negative(backend.ops.numpy.expm1(backend.ops.numpy.negative(safe_diff)))),
    )
    return backend.ops.numpy.where(eq, backend.ops.numpy.full_like(val, -float("inf")), val)''',
        naive_code='''def _logsubexp_ordered(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "logsubexp_ordered"):
        return backend.ops.numpy.logsubexp_ordered(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    diff = backend.ops.numpy.abs(backend.ops.numpy.subtract(x, y))
    val = backend.ops.numpy.add(
        backend.ops.numpy.maximum(x, y),
        backend.ops.numpy.log(backend.ops.numpy.negative(backend.ops.numpy.expm1(backend.ops.numpy.negative(diff)))),
    )
    return backend.ops.numpy.where(backend.ops.numpy.equal(x, y), backend.ops.numpy.full_like(val, -float("inf")), val)''',
    ),
    dict(
        name="soft_max_pair", module="numpy", signature="x, y", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Smooth maximum of two tensors: `log(exp(x) + exp(y))`.\n\n"
                  "Arguments:\n    x: First input tensor.\n    y: Second input tensor.\n\nReturns:\n    Smooth maximum tensor.",
        ref="np.logaddexp(x.astype(np.result_type(x, y, np.float32)), y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Composition: delegates to backend.ops.numpy.logaddexp for overflow-safe smooth maximum.",
        code='''def _soft_max_pair(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "soft_max_pair"):
        return backend.ops.numpy.soft_max_pair(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    return backend.ops.numpy.logaddexp(x, y)''',
    ),
    dict(
        name="soft_min_pair", module="numpy", signature="x, y", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Smooth minimum of two tensors: `-log(exp(-x) + exp(-y))`.\n\n"
                  "Arguments:\n    x: First input tensor.\n    y: Second input tensor.\n\nReturns:\n    Smooth minimum tensor.",
        ref="(-np.logaddexp(-x.astype(np.result_type(x, y, np.float32)), -y.astype(np.result_type(x, y, np.float32)))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Composition: -logaddexp(-x, -y) for overflow-safe smooth minimum.",
        code='''def _soft_min_pair(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "soft_min_pair"):
        return backend.ops.numpy.soft_min_pair(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    return backend.ops.numpy.negative(
        backend.ops.numpy.logaddexp(backend.ops.numpy.negative(x), backend.ops.numpy.negative(y))
    )''',
    ),
    dict(
        name="weibull_logpdf_k2", module="numpy", signature="x", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Log-PDF of Weibull(k=2, scale=1): `log(2) + log(x) - x**2` for `x > 0`.\n\n"
                  "Arguments:\n    x: Positive input tensor.\n\nReturns:\n    Log-PDF tensor.",
        ref="(np.log(2.0) + np.log(x.astype(np.result_type(x, np.float32))) - np.square(x.astype(np.result_type(x, np.float32)))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: log(2) + log(x) - square(x) on positive inputs.",
        code='''def _weibull_logpdf_k2(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "weibull_logpdf_k2"):
        return backend.ops.numpy.weibull_logpdf_k2(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    log2 = backend.ops.cast(python_math.log(2.0), dtype)
    return backend.ops.numpy.subtract(
        backend.ops.numpy.add(log2, backend.ops.numpy.log(x)),
        backend.ops.numpy.square(x),
    )''',
    ),
    dict(
        name="gumbel_logpdf_std", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Log-PDF of standard Gumbel(0, 1): `-x - exp(-x)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Log-PDF tensor.",
        ref="(-x.astype(np.result_type(x, np.float32)) - np.exp(-x.astype(np.result_type(x, np.float32)))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: elementwise -x - exp(-x).",
        code='''def _gumbel_logpdf_std(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "gumbel_logpdf_std"):
        return backend.ops.numpy.gumbel_logpdf_std(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    neg_x = backend.ops.numpy.negative(x)
    return backend.ops.numpy.subtract(neg_x, backend.ops.numpy.exp(neg_x))''',
    ),
    dict(
        name="gumbel_cdf_std", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="CDF of standard Gumbel(0, 1): `exp(-exp(-x))`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    CDF tensor in [0, 1].",
        ref="np.exp(-np.exp(-x.astype(np.result_type(x, np.float32)))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: elementwise exp(-exp(-x)).",
        code='''def _gumbel_cdf_std(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "gumbel_cdf_std"):
        return backend.ops.numpy.gumbel_cdf_std(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.exp(backend.ops.numpy.negative(backend.ops.numpy.exp(backend.ops.numpy.negative(x))))''',
    ),
    dict(
        name="cauchy_cdf_std", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="CDF of standard Cauchy(0, 1): `0.5 + arctan(x) / pi`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    CDF tensor in [0, 1].",
        ref="(0.5 + np.arctan(x.astype(np.result_type(x, np.float32))) / np.pi).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: 0.5 + arctan(x) / pi, bounded in [0, 1] including +/-inf.",
        code='''def _cauchy_cdf_std(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "cauchy_cdf_std"):
        return backend.ops.numpy.cauchy_cdf_std(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    inv_pi = backend.ops.cast(1.0 / python_math.pi, dtype)
    return backend.ops.numpy.add(
        backend.ops.cast(0.5, dtype),
        backend.ops.numpy.multiply(backend.ops.numpy.arctan(x), inv_pi),
    )''',
    ),

    # =========================================================================
    # FAMILY 2 (Part A): Axis Reductions & Statistics (12 tasks)
    # =========================================================================
    dict(
        name="geometric_mean_axis", module="numpy", signature="x, axis=-1, keepdims=False", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Geometric mean along `axis`: `exp(mean(log(x), axis))` for positive `x`.\n\n"
                  "Arguments:\n    x: Positive input tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Output tensor.",
        ref="np.exp(np.mean(np.log(x.astype(np.result_type(x, np.float32))), axis=-1)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Stability: log-space exp(mean(log(x))) avoids product overflow/underflow.",
        code='''def _geometric_mean_axis(x, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "geometric_mean_axis"):
        return backend.ops.numpy.geometric_mean_axis(x, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.exp(backend.ops.numpy.mean(backend.ops.numpy.log(x), axis=axis, keepdims=keepdims))''',
    ),
    dict(
        name="harmonic_mean_axis", module="numpy", signature="x, axis=-1, keepdims=False", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Harmonic mean along `axis`: `1 / mean(1 / x, axis)` for positive `x`.\n\n"
                  "Arguments:\n    x: Positive input tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Output tensor.",
        ref="(1.0 / np.mean(1.0 / x.astype(np.result_type(x, np.float32)), axis=-1)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: reciprocal of mean of reciprocals along `axis`.",
        code='''def _harmonic_mean_axis(x, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "harmonic_mean_axis"):
        return backend.ops.numpy.harmonic_mean_axis(x, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    one = backend.ops.cast(1.0, dtype)
    return backend.ops.numpy.divide(
        one, backend.ops.numpy.mean(backend.ops.numpy.divide(one, x), axis=axis, keepdims=keepdims)
    )''',
    ),
    dict(
        name="power_mean_p3", module="numpy", signature="x, axis=-1, keepdims=False", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Generalized power mean (p=3) along `axis`: `mean(x**3, axis)**(1/3)` for positive `x`.\n\n"
                  "Arguments:\n    x: Positive input tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Output tensor.",
        ref="np.power(np.mean(np.power(x.astype(np.result_type(x, np.float32)), 3.0), axis=-1), 1.0 / 3.0).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: power(mean(power(x, 3), axis), 1/3) on positive inputs.",
        code='''def _power_mean_p3(x, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "power_mean_p3"):
        return backend.ops.numpy.power_mean_p3(x, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    m3 = backend.ops.numpy.mean(backend.ops.numpy.power(x, backend.ops.cast(3.0, dtype)), axis=axis, keepdims=keepdims)
    return backend.ops.numpy.power(m3, backend.ops.cast(1.0 / 3.0, dtype))''',
    ),
    dict(
        name="mean_abs_dev", module="numpy", signature="x, axis=-1, keepdims=False", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Mean absolute deviation from the mean along `axis`: `mean(|x - mean(x)|, axis)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Output tensor.",
        ref="np.mean(np.abs(x.astype(np.result_type(x, np.float32)) - np.mean(x.astype(np.result_type(x, np.float32)), axis=-1, keepdims=True)), axis=-1).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: centers with mean(x, axis, keepdims=True), then mean(abs(x - mu)).",
        code='''def _mean_abs_dev(x, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mean_abs_dev"):
        return backend.ops.numpy.mean_abs_dev(x, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    mu = backend.ops.numpy.mean(x, axis=axis, keepdims=True)
    return backend.ops.numpy.mean(backend.ops.numpy.abs(backend.ops.numpy.subtract(x, mu)), axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="coeff_of_variation", module="numpy", signature="x, axis=-1, keepdims=False", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Coefficient of variation `std(x) / mean(x)` along `axis` for positive `x`.\n\n"
                  "Arguments:\n    x: Positive input tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Output tensor.",
        ref="(np.std(x.astype(np.result_type(x, np.float32)), axis=-1) / np.mean(x.astype(np.result_type(x, np.float32)), axis=-1)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: double where guards zero variance before sqrt so constant slices have finite gradients.",
        code='''def _coeff_of_variation(x, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "coeff_of_variation"):
        return backend.ops.numpy.coeff_of_variation(x, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    mu = backend.ops.numpy.mean(x, axis=axis, keepdims=True)
    var = backend.ops.numpy.mean(backend.ops.numpy.square(backend.ops.numpy.subtract(x, mu)), axis=axis, keepdims=keepdims)
    is_zero = backend.ops.numpy.equal(var, backend.ops.cast(0.0, dtype))
    safe_var = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(var), var)
    std = backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(var), backend.ops.numpy.sqrt(safe_var))
    mu_out = backend.ops.numpy.mean(x, axis=axis, keepdims=keepdims)
    return backend.ops.numpy.divide(std, mu_out)''',
        naive_code='''def _coeff_of_variation(x, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "coeff_of_variation"):
        return backend.ops.numpy.coeff_of_variation(x, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.divide(backend.ops.numpy.std(x, axis=axis, keepdims=keepdims), backend.ops.numpy.mean(x, axis=axis, keepdims=keepdims))''',
    ),
    dict(
        name="zscore_axis", module="numpy", signature="x, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Z-score standardization `(x - mean(x)) / std(x)` along `axis`, returning `0` on constant slices.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to standardize.\n\nReturns:\n    Standardized tensor, same shape as `x`.",
        ref="(lambda a: (lambda mu, v: np.where(v == 0, 0.0, (a - mu) / np.sqrt(np.where(v == 0, 1.0, v))))(np.mean(a, axis=-1, keepdims=True), np.var(a, axis=-1, keepdims=True)))(x.astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: double where guards zero variance before sqrt and division, returning 0 on constant slices.",
        code='''def _zscore_axis(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "zscore_axis"):
        return backend.ops.numpy.zscore_axis(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    mu = backend.ops.numpy.mean(x, axis=axis, keepdims=True)
    centered = backend.ops.numpy.subtract(x, mu)
    var = backend.ops.numpy.mean(backend.ops.numpy.square(centered), axis=axis, keepdims=True)
    is_zero = backend.ops.numpy.equal(var, backend.ops.cast(0.0, dtype))
    safe_var = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(var), var)
    out = backend.ops.numpy.divide(centered, backend.ops.numpy.sqrt(safe_var))
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(out), out)''',
        naive_code='''def _zscore_axis(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "zscore_axis"):
        return backend.ops.numpy.zscore_axis(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    mu = backend.ops.numpy.mean(x, axis=axis, keepdims=True)
    sd = backend.ops.numpy.std(x, axis=axis, keepdims=True)
    return backend.ops.numpy.where(backend.ops.numpy.equal(sd, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(x), backend.ops.numpy.divide(backend.ops.numpy.subtract(x, mu), sd))''',
    ),
    dict(
        name="skewness_axis", module="numpy", signature="x, axis=-1, keepdims=False", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Population skewness `mean(((x - mu) / std)**3)` along `axis`, returning `0` on constant slices.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Skewness tensor.",
        ref="(lambda a: (lambda c, v: np.where(v == 0, 0.0, np.mean(c**3, axis=-1) / np.power(np.where(v == 0, 1.0, v), 1.5)))(a - np.mean(a, axis=-1, keepdims=True), np.var(a, axis=-1)))(x.astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: double where masks zero variance to 1 before power(var, 1.5) and returns 0 on constant slices.",
        code='''def _skewness_axis(x, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "skewness_axis"):
        return backend.ops.numpy.skewness_axis(x, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    mu = backend.ops.numpy.mean(x, axis=axis, keepdims=True)
    c = backend.ops.numpy.subtract(x, mu)
    var = backend.ops.numpy.mean(backend.ops.numpy.square(c), axis=axis, keepdims=keepdims)
    m3 = backend.ops.numpy.mean(backend.ops.numpy.multiply(backend.ops.numpy.square(c), c), axis=axis, keepdims=keepdims)
    is_zero = backend.ops.numpy.equal(var, backend.ops.cast(0.0, dtype))
    safe_var = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(var), var)
    val = backend.ops.numpy.divide(m3, backend.ops.numpy.multiply(safe_var, backend.ops.numpy.sqrt(safe_var)))
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(val), val)''',
        naive_code='''def _skewness_axis(x, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "skewness_axis"):
        return backend.ops.numpy.skewness_axis(x, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    c = backend.ops.numpy.subtract(x, backend.ops.numpy.mean(x, axis=axis, keepdims=True))
    var = backend.ops.numpy.mean(backend.ops.numpy.square(c), axis=axis, keepdims=keepdims)
    m3 = backend.ops.numpy.mean(backend.ops.numpy.multiply(backend.ops.numpy.square(c), c), axis=axis, keepdims=keepdims)
    return backend.ops.numpy.where(backend.ops.numpy.equal(var, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(var), backend.ops.numpy.divide(m3, backend.ops.numpy.power(var, backend.ops.cast(1.5, dtype))))''',
    ),
    dict(
        name="excess_kurtosis_axis", module="numpy", signature="x, axis=-1, keepdims=False", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Population excess kurtosis `mean((x - mu)**4) / var**2 - 3` along `axis`, returning `0` on constant slices.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Excess kurtosis tensor.",
        ref="(lambda a: (lambda c, v: np.where(v == 0, 0.0, np.mean(c**4, axis=-1) / np.square(np.where(v == 0, 1.0, v)) - 3.0))(a - np.mean(a, axis=-1, keepdims=True), np.var(a, axis=-1)))(x.astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: double where masks zero variance to 1 before squaring and dividing, returning 0 on constant slices.",
        code='''def _excess_kurtosis_axis(x, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "excess_kurtosis_axis"):
        return backend.ops.numpy.excess_kurtosis_axis(x, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    mu = backend.ops.numpy.mean(x, axis=axis, keepdims=True)
    c2 = backend.ops.numpy.square(backend.ops.numpy.subtract(x, mu))
    var = backend.ops.numpy.mean(c2, axis=axis, keepdims=keepdims)
    m4 = backend.ops.numpy.mean(backend.ops.numpy.square(c2), axis=axis, keepdims=keepdims)
    is_zero = backend.ops.numpy.equal(var, backend.ops.cast(0.0, dtype))
    safe_var = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(var), var)
    val = backend.ops.numpy.subtract(
        backend.ops.numpy.divide(m4, backend.ops.numpy.square(safe_var)),
        backend.ops.cast(3.0, dtype),
    )
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(val), val)''',
        naive_code='''def _excess_kurtosis_axis(x, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "excess_kurtosis_axis"):
        return backend.ops.numpy.excess_kurtosis_axis(x, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    c2 = backend.ops.numpy.square(backend.ops.numpy.subtract(x, backend.ops.numpy.mean(x, axis=axis, keepdims=True)))
    var = backend.ops.numpy.mean(c2, axis=axis, keepdims=keepdims)
    m4 = backend.ops.numpy.mean(backend.ops.numpy.square(c2), axis=axis, keepdims=keepdims)
    return backend.ops.numpy.where(backend.ops.numpy.equal(var, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(var), backend.ops.numpy.subtract(backend.ops.numpy.divide(m4, backend.ops.numpy.square(var)), backend.ops.cast(3.0, dtype)))''',
    ),
    dict(
        name="cosine_sim_axis", module="numpy", signature="x, y, axis=-1, keepdims=False", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Cosine similarity along `axis`, returning `0` when either slice has zero L2 norm.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Cosine similarity tensor.",
        ref="(lambda a, b: (lambda d, nx, ny: np.where((nx == 0) | (ny == 0), 0.0, d / np.sqrt(np.where((nx == 0) | (ny == 0), 1.0, nx * ny))))(np.sum(a * b, axis=-1), np.sum(a * a, axis=-1), np.sum(b * b, axis=-1)))(x.astype(np.result_type(x, y, np.float32)), y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Autodiff: double where guards zero norm product before sqrt and division, returning 0 on zero slices.",
        code='''def _cosine_sim_axis(x, y, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "cosine_sim_axis"):
        return backend.ops.numpy.cosine_sim_axis(x, y, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    dot = backend.ops.numpy.sum(backend.ops.numpy.multiply(x, y), axis=axis, keepdims=keepdims)
    nx = backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=axis, keepdims=keepdims)
    ny = backend.ops.numpy.sum(backend.ops.numpy.square(y), axis=axis, keepdims=keepdims)
    prod = backend.ops.numpy.multiply(nx, ny)
    is_zero = backend.ops.numpy.equal(prod, backend.ops.cast(0.0, dtype))
    safe_prod = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(prod), prod)
    val = backend.ops.numpy.divide(dot, backend.ops.numpy.sqrt(safe_prod))
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(val), val)''',
        naive_code='''def _cosine_sim_axis(x, y, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "cosine_sim_axis"):
        return backend.ops.numpy.cosine_sim_axis(x, y, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    dot = backend.ops.numpy.sum(backend.ops.numpy.multiply(x, y), axis=axis, keepdims=keepdims)
    den = backend.ops.numpy.sqrt(backend.ops.numpy.multiply(backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=axis, keepdims=keepdims), backend.ops.numpy.sum(backend.ops.numpy.square(y), axis=axis, keepdims=keepdims)))
    return backend.ops.numpy.where(backend.ops.numpy.equal(den, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(dot), backend.ops.numpy.divide(dot, den))''',
    ),
    dict(
        name="prob_entropy_axis", module="numpy", signature="p, axis=-1, keepdims=False", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Shannon entropy `-sum(p_norm * log(p_norm))` of positive weights normalized along `axis`.\n\n"
                  "Arguments:\n    p: Positive unnormalized probability weights.\n    axis: Axis to normalize and reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Entropy tensor.",
        ref="(lambda q: -np.sum(q * np.log(q), axis=-1))((x / np.sum(x, axis=-1, keepdims=True)).astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(p).\n"
             "- Composition: normalizes p / sum(p, axis, keepdims=True) then reduces -sum(q * log(q)).",
        code='''def _prob_entropy_axis(p, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "prob_entropy_axis"):
        return backend.ops.numpy.prob_entropy_axis(p, axis=axis, keepdims=keepdims)
    p = backend.ops.convert_to_tensor(p)
    dtype = dtypes.promote_to_float_dtype(p.dtype)
    p = backend.ops.cast(p, dtype)
    q = backend.ops.numpy.divide(p, backend.ops.numpy.sum(p, axis=axis, keepdims=True))
    return backend.ops.numpy.negative(
        backend.ops.numpy.sum(backend.ops.numpy.multiply(q, backend.ops.numpy.log(q)), axis=axis, keepdims=keepdims)
    )''',
    ),
    dict(
        name="gini_impurity_axis", module="numpy", signature="p, axis=-1, keepdims=False", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Gini impurity `1 - sum((p / sum(p))**2)` along `axis` for positive weights.\n\n"
                  "Arguments:\n    p: Positive weights tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Gini impurity tensor in [0, 1).",
        ref="(1.0 - np.sum(np.square(x.astype(np.result_type(x, np.float32)) / np.sum(x.astype(np.result_type(x, np.float32)), axis=-1, keepdims=True)), axis=-1)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(p).\n"
             "- Composition: normalizes p along axis and returns 1 - sum(q**2).",
        code='''def _gini_impurity_axis(p, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "gini_impurity_axis"):
        return backend.ops.numpy.gini_impurity_axis(p, axis=axis, keepdims=keepdims)
    p = backend.ops.convert_to_tensor(p)
    dtype = dtypes.promote_to_float_dtype(p.dtype)
    p = backend.ops.cast(p, dtype)
    q = backend.ops.numpy.divide(p, backend.ops.numpy.sum(p, axis=axis, keepdims=True))
    return backend.ops.numpy.subtract(
        backend.ops.cast(1.0, dtype),
        backend.ops.numpy.sum(backend.ops.numpy.square(q), axis=axis, keepdims=keepdims),
    )''',
    ),
    dict(
        name="perplexity_axis", module="numpy", signature="p, axis=-1, keepdims=False", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Perplexity `exp(H(p))` of positive weights normalized along `axis`.\n\n"
                  "Arguments:\n    p: Positive weights tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Perplexity tensor.",
        ref="(lambda q: np.exp(-np.sum(q * np.log(q), axis=-1)))((x / np.sum(x, axis=-1, keepdims=True)).astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(p).\n"
             "- Composition: normalizes p along axis and computes exp(-sum(q * log(q))).",
        code='''def _perplexity_axis(p, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "perplexity_axis"):
        return backend.ops.numpy.perplexity_axis(p, axis=axis, keepdims=keepdims)
    p = backend.ops.convert_to_tensor(p)
    dtype = dtypes.promote_to_float_dtype(p.dtype)
    p = backend.ops.cast(p, dtype)
    q = backend.ops.numpy.divide(p, backend.ops.numpy.sum(p, axis=axis, keepdims=True))
    h = backend.ops.numpy.negative(
        backend.ops.numpy.sum(backend.ops.numpy.multiply(q, backend.ops.numpy.log(q)), axis=axis, keepdims=keepdims)
    )
    return backend.ops.numpy.exp(h)''',
    ),
]
