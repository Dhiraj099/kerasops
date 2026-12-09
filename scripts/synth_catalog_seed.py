"""Seed catalog of synthetic decomposition tasks (prototype, 10 tasks).

Each task: a NumPy/SciPy-defined function that is NOT a Keras op in any eval
split, written as a Keras-style backend-agnostic `_<name>()` helper.
Fields:
  name, module, signature, docstring, ref (python expr over np/sp, args x[,y]),
  arity, domain ("any" | "positive" | "unit" | "nonneg"), differentiable,
  float_output, code (verified helper), spec (<spec> body), naive_code
  (optional realistic bug, e.g. single-where -> NaN grads) for repair rows.
"""

TASKS = [
    dict(
        name="logit", module="numpy", signature="x", arity=1, domain="unit",
        differentiable=False, float_output=True,
        docstring="Logit (log-odds) of `x`: `log(x / (1 - x))`. Inverse of the sigmoid.\n\n"
                  "Arguments:\n    x: Input tensor with values in [0, 1].\n\nReturns:\n    Output tensor, same shape as `x`.",
        ref="sp.special.logit(x)",
        spec="- Dtype: promote_to_float_dtype(x) so ints -> floatx; keep fp16/bf16/fp64.\n"
             "- Symbolic/JIT: elementwise only, no shape logic.\n"
             "- Edges: log(0) and divide by 0 give -inf/+inf at x=0 and x=1, matching NumPy.",
        code='''def _logit(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "logit"):
        return backend.ops.numpy.logit(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.subtract(
        backend.ops.numpy.log(x), backend.ops.numpy.log1p(backend.ops.numpy.negative(x))
    )''',
    ),
    dict(
        name="xlogy", module="numpy", signature="x, y", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Compute `x * log(y)`, returning 0 where `x == 0` (even if `y == 0`).\n\n"
                  "Arguments:\n    x: First input tensor.\n    y: Second input tensor.\n\nReturns:\n    Output tensor.",
        ref="sp.special.xlogy(x, y)",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Symbolic/JIT: elementwise with broadcasting.\n"
             "- Autodiff: double where: replace y by 1 where x == 0 before log, so log(0) never enters the graph.",
        code='''def _xlogy(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "xlogy"):
        return backend.ops.numpy.xlogy(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    x_is_zero = backend.ops.numpy.equal(x, 0)
    safe_y = backend.ops.numpy.where(x_is_zero, backend.ops.numpy.ones_like(y), y)
    out = backend.ops.numpy.multiply(x, backend.ops.numpy.log(safe_y))
    return backend.ops.numpy.where(x_is_zero, backend.ops.numpy.zeros_like(out), out)''',
        naive_code='''def _xlogy(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "xlogy"):
        return backend.ops.numpy.xlogy(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    out = backend.ops.numpy.multiply(x, backend.ops.numpy.log(y))
    return backend.ops.numpy.where(backend.ops.numpy.equal(x, 0), backend.ops.numpy.zeros_like(out), out)''',
    ),
    dict(
        name="entr", module="numpy", signature="x", arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Elementwise entropy term: `-x * log(x)` for `x > 0`, `0` at `x == 0`, `-inf` for `x < 0`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Output tensor, same shape as `x`.",
        ref="sp.special.entr(x)",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Symbolic/JIT: elementwise.\n"
             "- Autodiff: double where so log never sees 0; zero branch returns exact 0.",
        code='''def _entr(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "entr"):
        return backend.ops.numpy.entr(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    positive = backend.ops.numpy.greater(x, 0)
    safe_x = backend.ops.numpy.where(positive, x, backend.ops.numpy.ones_like(x))
    value = backend.ops.numpy.negative(backend.ops.numpy.multiply(safe_x, backend.ops.numpy.log(safe_x)))
    zero_or_neg = backend.ops.numpy.where(
        backend.ops.numpy.equal(x, 0),
        backend.ops.numpy.zeros_like(x),
        backend.ops.numpy.full_like(x, -float("inf")),
    )
    return backend.ops.numpy.where(positive, value, zero_or_neg)''',
        naive_code='''def _entr(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "entr"):
        return backend.ops.numpy.entr(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    value = backend.ops.numpy.negative(backend.ops.numpy.multiply(x, backend.ops.numpy.log(x)))
    return backend.ops.numpy.where(backend.ops.numpy.equal(x, 0), backend.ops.numpy.zeros_like(x), value)''',
    ),
    dict(
        name="exprel", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Relative error exponential `(exp(x) - 1) / x`, equal to 1 at `x == 0`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Output tensor, same shape as `x`.",
        ref="sp.special.exprel(x)",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Accuracy: expm1 instead of exp - 1.\n"
             "- Autodiff: double where on x == 0 (safe denominator 1) so the gradient at 0 is finite.\n"
             "- Edge: +inf -> +inf (expm1(inf)/inf would be NaN).",
        code='''def _exprel(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "exprel"):
        return backend.ops.numpy.exprel(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    is_zero = backend.ops.numpy.equal(x, 0)
    safe_x = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(x), x)
    out = backend.ops.numpy.divide(backend.ops.numpy.expm1(safe_x), safe_x)
    out = backend.ops.numpy.where(backend.ops.numpy.isposinf(x), x, out)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(out), out)''',
        naive_code='''def _exprel(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "exprel"):
        return backend.ops.numpy.exprel(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    out = backend.ops.numpy.divide(backend.ops.numpy.expm1(x), x)
    return backend.ops.numpy.where(backend.ops.numpy.equal(x, 0), backend.ops.numpy.ones_like(out), out)''',
    ),
    dict(
        name="sinhc", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Hyperbolic sinc `sinh(x) / x`, equal to 1 at `x == 0`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Output tensor, same shape as `x`.",
        ref="np.where(x == 0, 1.0, np.sinh(x) / np.where(x == 0, 1.0, x)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: double where on x == 0 so 0/0 never enters the graph.",
        code='''def _sinhc(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sinhc"):
        return backend.ops.numpy.sinhc(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    is_zero = backend.ops.numpy.equal(x, 0)
    safe_x = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(x), x)
    out = backend.ops.numpy.divide(backend.ops.numpy.sinh(safe_x), safe_x)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(out), out)''',
    ),
    dict(
        name="huber", module="numpy", signature="delta, r", arity=2, domain="positive_first",
        differentiable=True, float_output=True,
        docstring="Huber loss term: `r**2 / 2` if `|r| <= delta`, else `delta * (|r| - delta / 2)`; "
                  "`inf` if `delta < 0`.\n\nArguments:\n    delta: Threshold tensor.\n    r: Residual tensor.\n\n"
                  "Returns:\n    Output tensor.",
        ref="sp.special.huber(x, y)",
        spec="- Dtype: result_type(delta, r) promoted to float.\n"
             "- Branches: where on |r| <= delta; both branches finite so a single where is safe.\n"
             "- Edge: delta < 0 -> inf, matching SciPy.",
        code='''def _huber(delta, r):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "huber"):
        return backend.ops.numpy.huber(delta, r)
    delta = backend.ops.convert_to_tensor(delta)
    r = backend.ops.convert_to_tensor(r)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(delta.dtype, r.dtype))
    delta = backend.ops.cast(delta, dtype)
    r = backend.ops.cast(r, dtype)
    abs_r = backend.ops.numpy.abs(r)
    quadratic = backend.ops.numpy.multiply(0.5, backend.ops.numpy.square(r))
    linear = backend.ops.numpy.multiply(delta, backend.ops.numpy.subtract(abs_r, backend.ops.numpy.multiply(0.5, delta)))
    out = backend.ops.numpy.where(backend.ops.numpy.less_equal(abs_r, delta), quadratic, linear)
    return backend.ops.numpy.where(
        backend.ops.numpy.less(delta, 0), backend.ops.numpy.full_like(out, float("inf")), out
    )''',
    ),
    dict(
        name="rel_entr", module="numpy", signature="x, y", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Relative entropy term: `x * log(x / y)` if `x > 0, y > 0`; `0` if `x == 0, y >= 0`; "
                  "`inf` otherwise.\n\nArguments:\n    x: First input tensor.\n    y: Second input tensor.\n\n"
                  "Returns:\n    Output tensor.",
        ref="sp.special.rel_entr(x, y)",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Autodiff: double where: x and y replaced by 1 outside the x>0, y>0 region before log/divide.\n"
             "- Edges: exact 0 and inf branches as in SciPy.",
        code='''def _rel_entr(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "rel_entr"):
        return backend.ops.numpy.rel_entr(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    both_pos = backend.ops.numpy.logical_and(backend.ops.numpy.greater(x, 0), backend.ops.numpy.greater(y, 0))
    safe_x = backend.ops.numpy.where(both_pos, x, backend.ops.numpy.ones_like(x))
    safe_y = backend.ops.numpy.where(both_pos, y, backend.ops.numpy.ones_like(y))
    value = backend.ops.numpy.multiply(safe_x, backend.ops.numpy.log(backend.ops.numpy.divide(safe_x, safe_y)))
    zero_case = backend.ops.numpy.logical_and(backend.ops.numpy.equal(x, 0), backend.ops.numpy.greater_equal(y, 0))
    other = backend.ops.numpy.where(zero_case, backend.ops.numpy.zeros_like(value), backend.ops.numpy.full_like(value, float("inf")))
    return backend.ops.numpy.where(both_pos, value, other)''',
    ),
    dict(
        name="rms", module="numpy", signature="x, axis=None, keepdims=False", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Root mean square of `x` along `axis`: `sqrt(mean(x**2, axis))`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis or axes to reduce. `None` reduces all.\n"
                  "    keepdims: Keep reduced axes with size 1.\n\nReturns:\n    Output tensor.",
        ref="np.sqrt(np.mean(np.square(x.astype(np.result_type(x, np.float32)))))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Symbolic/JIT: reduction via backend.ops.numpy.mean, axis/keepdims passed through.\n"
             "- Autodiff: sqrt'(0) is inf, so guard the all-zero case: sqrt of where(ms == 0, 1, ms), then where back to 0.",
        code='''def _rms(x, axis=None, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "rms"):
        return backend.ops.numpy.rms(x, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    ms = backend.ops.numpy.mean(backend.ops.numpy.square(x), axis=axis, keepdims=keepdims)
    is_zero = backend.ops.numpy.equal(ms, 0)
    safe_ms = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(ms), ms)
    out = backend.ops.numpy.sqrt(safe_ms)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(out), out)''',
        naive_code='''def _rms(x, axis=None, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "rms"):
        return backend.ops.numpy.rms(x, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.sqrt(backend.ops.numpy.mean(backend.ops.numpy.square(x), axis=axis, keepdims=keepdims))''',
    ),
    dict(
        name="logcosh", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Numerically stable `log(cosh(x))`.\n\nArguments:\n    x: Input tensor.\n\n"
                  "Returns:\n    Output tensor, same shape as `x`.",
        ref="np.logaddexp(x, -x) - np.log(2.0).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Stability: |x| + log1p(exp(-2|x|)) - log(2) avoids cosh overflow for large |x|.\n"
             "- Autodiff: smooth everywhere; abs has a defined subgradient at 0.",
        code='''def _logcosh(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "logcosh"):
        return backend.ops.numpy.logcosh(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    abs_x = backend.ops.numpy.abs(x)
    tail = backend.ops.numpy.log1p(backend.ops.numpy.exp(backend.ops.numpy.multiply(-2.0, abs_x)))
    return backend.ops.numpy.subtract(backend.ops.numpy.add(abs_x, tail), python_math.log(2.0))''',
    ),
    dict(
        name="cummean", module="numpy", signature="x, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Cumulative mean along `axis`: element `i` is the mean of the first `i + 1` elements.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis along which to accumulate.\n\n"
                  "Returns:\n    Output tensor, same shape as `x`.",
        ref="(np.cumsum(x.astype(np.result_type(x, np.float32)), axis=-1) / np.arange(1, x.shape[-1] + 1))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Symbolic/JIT: counts from backend.ops.numpy.arange over backend.ops.shape(x)[axis], reshaped to "
             "broadcast along `axis` (works for static dims).\n- Autodiff: division by counts >= 1, no guard needed.",
        code='''def _cummean(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "cummean"):
        return backend.ops.numpy.cummean(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    ndim = len(x.shape)
    axis = canonicalize_axis(axis, ndim)
    n = backend.ops.shape(x)[axis]
    counts = backend.ops.numpy.arange(1, n + 1, dtype=dtype)
    counts = backend.ops.numpy.reshape(counts, [-1] + [1] * (ndim - axis - 1))
    return backend.ops.numpy.divide(backend.ops.numpy.cumsum(x, axis=axis), counts)''',
    ),
]
