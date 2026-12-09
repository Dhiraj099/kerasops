"""Curated synthetic Keras 3 backend-agnostic op catalog — Batch 2, Part 2 (50 tasks).

Targets eval gaps:
  - Family C: Ops with `offset` or `axis` arguments (25 tasks; no trace or ptp)
  - Family D: `data_format` image ops (25 tasks; no grayscale or luma)
"""

TASKS = [
    # =========================================================================
    # FAMILY C: Ops with `offset` or `axis` arguments (25 tasks; no trace/ptp)
    # =========================================================================
    dict(
        name="roll_add_offset_axis", module="numpy", signature="x, offset=1, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Add `x` to its circularly shifted copy `x + roll(x, offset, axis=axis)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    offset: Shift offset.\n    axis: Axis to roll.\n\nReturns:\n    Output tensor.",
        ref="(x + np.roll(x, 1, axis=-1)).astype(x.dtype)",
        spec="- Dtype: preserved as x.dtype.\n"
             "- Composition: add(x, roll(x, offset, axis=axis)).",
        code='''def _roll_add_offset_axis(x, offset=1, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "roll_add_offset_axis"):
        return backend.ops.numpy.roll_add_offset_axis(x, offset=offset, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    return backend.ops.numpy.add(x, backend.ops.numpy.roll(x, offset, axis=axis))''',
    ),
    dict(
        name="roll_sub_offset_axis", module="numpy", signature="x, offset=1, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Subtract circularly shifted copy `x - roll(x, offset, axis=axis)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    offset: Shift offset.\n    axis: Axis to roll.\n\nReturns:\n    Output tensor.",
        ref="(x - np.roll(x, 1, axis=-1)).astype(x.dtype)",
        spec="- Dtype: preserved as x.dtype.\n"
             "- Composition: subtract(x, roll(x, offset, axis=axis)).",
        code='''def _roll_sub_offset_axis(x, offset=1, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "roll_sub_offset_axis"):
        return backend.ops.numpy.roll_sub_offset_axis(x, offset=offset, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    return backend.ops.numpy.subtract(x, backend.ops.numpy.roll(x, offset, axis=axis))''',
    ),
    dict(
        name="roll_mul_offset_axis", module="numpy", signature="x, offset=1, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Multiply `x` by its circularly shifted copy `x * roll(x, offset, axis=axis)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    offset: Shift offset.\n    axis: Axis to roll.\n\nReturns:\n    Output tensor.",
        ref="(x * np.roll(x, 1, axis=-1)).astype(x.dtype)",
        spec="- Dtype: preserved as x.dtype.\n"
             "- Composition: multiply(x, roll(x, offset, axis=axis)).",
        code='''def _roll_mul_offset_axis(x, offset=1, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "roll_mul_offset_axis"):
        return backend.ops.numpy.roll_mul_offset_axis(x, offset=offset, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    return backend.ops.numpy.multiply(x, backend.ops.numpy.roll(x, offset, axis=axis))''',
    ),
    dict(
        name="roll_avg_offset_axis", module="numpy", signature="x, offset=1, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Average `x` with its circularly shifted copy `0.5 * (x + roll(x, offset, axis=axis))`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    offset: Shift offset.\n    axis: Axis to roll.\n\nReturns:\n    Averaged tensor.",
        ref="(0.5 * (x.astype(np.result_type(x, np.float32)) + np.roll(x.astype(np.result_type(x, np.float32)), 1, axis=-1))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: 0.5 * (x + roll(x, offset, axis=axis)).",
        code='''def _roll_avg_offset_axis(x, offset=1, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "roll_avg_offset_axis"):
        return backend.ops.numpy.roll_avg_offset_axis(x, offset=offset, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.multiply(
        backend.ops.cast(0.5, dtype),
        backend.ops.numpy.add(x, backend.ops.numpy.roll(x, offset, axis=axis)),
    )''',
    ),
    dict(
        name="autocov_lag_axis", module="numpy", signature="x, offset=1, axis=-1, keepdims=False", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Circular lag-`offset` autocovariance `mean((x - mu) * roll(x - mu, offset, axis), axis)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    offset: Lag offset.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Autocovariance tensor.",
        ref="(lambda c: np.mean(c * np.roll(c, 1, axis=-1), axis=-1))(x.astype(np.result_type(x, np.float32)) - np.mean(x.astype(np.result_type(x, np.float32)), axis=-1, keepdims=True)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: centers x along axis and takes mean(c * roll(c, offset, axis)).",
        code='''def _autocov_lag_axis(x, offset=1, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "autocov_lag_axis"):
        return backend.ops.numpy.autocov_lag_axis(x, offset=offset, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    c = backend.ops.numpy.subtract(x, backend.ops.numpy.mean(x, axis=axis, keepdims=True))
    return backend.ops.numpy.mean(
        backend.ops.numpy.multiply(c, backend.ops.numpy.roll(c, offset, axis=axis)),
        axis=axis,
        keepdims=keepdims,
    )''',
    ),
    dict(
        name="autocorr_lag_axis", module="numpy", signature="x, offset=1, axis=-1, keepdims=False", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Circular lag-`offset` autocorrelation `autocov(x, offset) / var(x)` along `axis`, returning `0` on constant slices.\n\n"
                  "Arguments:\n    x: Input tensor.\n    offset: Lag offset.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Autocorrelation tensor in [-1, 1].",
        ref="(lambda c: (lambda v, cov: np.where(v == 0, 0.0, cov / np.where(v == 0, 1.0, v)))(np.mean(c*c, axis=-1), np.mean(c * np.roll(c, 1, axis=-1), axis=-1)))(x.astype(np.result_type(x, np.float32)) - np.mean(x.astype(np.result_type(x, np.float32)), axis=-1, keepdims=True)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: double where masks zero variance to 1 before dividing, returning 0 on constant slices.",
        code='''def _autocorr_lag_axis(x, offset=1, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "autocorr_lag_axis"):
        return backend.ops.numpy.autocorr_lag_axis(x, offset=offset, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    c = backend.ops.numpy.subtract(x, backend.ops.numpy.mean(x, axis=axis, keepdims=True))
    var = backend.ops.numpy.mean(backend.ops.numpy.square(c), axis=axis, keepdims=keepdims)
    cov = backend.ops.numpy.mean(
        backend.ops.numpy.multiply(c, backend.ops.numpy.roll(c, offset, axis=axis)),
        axis=axis,
        keepdims=keepdims,
    )
    is_zero = backend.ops.numpy.equal(var, backend.ops.cast(0.0, dtype))
    safe_var = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(var), var)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(cov), backend.ops.numpy.divide(cov, safe_var))''',
        naive_code='''def _autocorr_lag_axis(x, offset=1, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "autocorr_lag_axis"):
        return backend.ops.numpy.autocorr_lag_axis(x, offset=offset, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    c = backend.ops.numpy.subtract(x, backend.ops.numpy.mean(x, axis=axis, keepdims=True))
    var = backend.ops.numpy.mean(backend.ops.numpy.square(c), axis=axis, keepdims=keepdims)
    cov = backend.ops.numpy.mean(backend.ops.numpy.multiply(c, backend.ops.numpy.roll(c, offset, axis=axis)), axis=axis, keepdims=keepdims)
    return backend.ops.numpy.where(backend.ops.numpy.equal(var, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(cov), backend.ops.numpy.divide(cov, var))''',
    ),
    dict(
        name="reverse_cumsum_axis", module="numpy", signature="x, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Suffix cumulative sum along `axis`: `flip(cumsum(flip(x, axis), axis), axis)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to accumulate.\n\nReturns:\n    Suffix sum tensor.",
        ref="np.flip(np.cumsum(np.flip(x, axis=-1), axis=-1), axis=-1).astype(x.dtype)",
        spec="- Dtype: preserved as x.dtype.\n"
             "- Composition: flip -> cumsum -> flip along `axis`.",
        code='''def _reverse_cumsum_axis(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "reverse_cumsum_axis"):
        return backend.ops.numpy.reverse_cumsum_axis(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    rev = backend.ops.numpy.flip(x, axis=axis)
    cs = backend.ops.numpy.cumsum(rev, axis=axis)
    return backend.ops.cast(backend.ops.numpy.flip(cs, axis=axis), x.dtype)''',
    ),
    dict(
        name="exclusive_cumsum_axis", module="numpy", signature="x, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Exclusive prefix sum along `axis`: `cumsum(x, axis) - x`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to accumulate.\n\nReturns:\n    Exclusive prefix sum tensor.",
        ref="(np.cumsum(x, axis=-1) - x).astype(x.dtype)",
        spec="- Dtype: preserved as x.dtype.\n"
             "- Composition: subtract(cumsum(x, axis=axis), x).",
        code='''def _exclusive_cumsum_axis(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "exclusive_cumsum_axis"):
        return backend.ops.numpy.exclusive_cumsum_axis(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    cs = backend.ops.cast(backend.ops.numpy.cumsum(x, axis=axis), x.dtype)
    return backend.ops.numpy.subtract(cs, x)''',
    ),
    dict(
        name="exclusive_suffix_sum_axis", module="numpy", signature="x, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Exclusive suffix sum along `axis`: `sum(x, axis, keepdims=True) - cumsum(x, axis)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to accumulate.\n\nReturns:\n    Exclusive suffix sum tensor.",
        ref="(np.sum(x, axis=-1, keepdims=True) - np.cumsum(x, axis=-1)).astype(x.dtype)",
        spec="- Dtype: preserved as x.dtype.\n"
             "- Composition: subtract(sum(x, axis, keepdims=True), cumsum(x, axis)).",
        code='''def _exclusive_suffix_sum_axis(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "exclusive_suffix_sum_axis"):
        return backend.ops.numpy.exclusive_suffix_sum_axis(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    tot = backend.ops.cast(backend.ops.numpy.sum(x, axis=axis, keepdims=True), x.dtype)
    cs = backend.ops.cast(backend.ops.numpy.cumsum(x, axis=axis), x.dtype)
    return backend.ops.numpy.subtract(tot, cs)''',
    ),
    dict(
        name="axis_alternating_sum", module="numpy", signature="x, axis=-1, keepdims=False", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Alternating sum `sum((-1)**i * x_i)` along `axis`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Alternating sum tensor.",
        ref="np.sum(x.astype(np.result_type(x, np.float32)) * (1.0 - 2.0 * (np.arange(x.shape[-1]) % 2)), axis=-1).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Shapes: canonicalizes `axis`, builds +/-1 signs of length shape(x)[axis], reshapes to broadcast along `axis`.",
        code='''def _axis_alternating_sum(x, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "axis_alternating_sum"):
        return backend.ops.numpy.axis_alternating_sum(x, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    ndim = len(x.shape)
    ax = canonicalize_axis(axis, ndim)
    n = backend.ops.shape(x)[ax]
    idx = backend.ops.numpy.arange(n, dtype="int32")
    signs = backend.ops.cast(
        backend.ops.numpy.subtract(backend.ops.cast(1, "int32"), backend.ops.numpy.multiply(backend.ops.cast(2, "int32"), backend.ops.numpy.mod(idx, backend.ops.cast(2, "int32")))),
        dtype,
    )
    bshape = [1] * ndim
    bshape[ax] = -1
    signs = backend.ops.numpy.reshape(signs, bshape)
    return backend.ops.numpy.sum(backend.ops.numpy.multiply(x, signs), axis=ax, keepdims=keepdims)''',
    ),
    dict(
        name="axis_weighted_index_sum", module="numpy", signature="x, offset=1, axis=-1, keepdims=False", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Index-weighted sum `sum((i + offset) * x_i)` along `axis`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    offset: Starting index offset.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Weighted sum tensor.",
        ref="np.sum(x.astype(np.result_type(x, np.float32)) * (np.arange(x.shape[-1], dtype=np.result_type(x, np.float32)) + 1.0), axis=-1).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Shapes: canonicalizes `axis`, builds arange(n) + offset reshaped to broadcast along `axis`.",
        code='''def _axis_weighted_index_sum(x, offset=1, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "axis_weighted_index_sum"):
        return backend.ops.numpy.axis_weighted_index_sum(x, offset=offset, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    ndim = len(x.shape)
    ax = canonicalize_axis(axis, ndim)
    n = backend.ops.shape(x)[ax]
    w = backend.ops.numpy.add(backend.ops.numpy.arange(n, dtype=dtype), backend.ops.cast(offset, dtype))
    bshape = [1] * ndim
    bshape[ax] = -1
    w = backend.ops.numpy.reshape(w, bshape)
    return backend.ops.numpy.sum(backend.ops.numpy.multiply(x, w), axis=ax, keepdims=keepdims)''',
    ),
    dict(
        name="axis_energy_centroid", module="numpy", signature="x, offset=0, axis=-1, keepdims=False", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Energy-weighted index centroid `sum((i + offset) * x_i**2) / sum(x_i**2)` along `axis`, returning `0` on zero slices.\n\n"
                  "Arguments:\n    x: Input tensor.\n    offset: Index offset.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Centroid tensor.",
        ref="(lambda e: (lambda s: np.where(s == 0, 0.0, np.sum(e * np.arange(x.shape[-1], dtype=e.dtype), axis=-1) / np.where(s == 0, 1.0, s)))(np.sum(e, axis=-1)))(np.square(x.astype(np.result_type(x, np.float32)))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: double where masks zero energy sum to 1 before dividing, returning 0 on zero slices.",
        code='''def _axis_energy_centroid(x, offset=0, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "axis_energy_centroid"):
        return backend.ops.numpy.axis_energy_centroid(x, offset=offset, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    ndim = len(x.shape)
    ax = canonicalize_axis(axis, ndim)
    n = backend.ops.shape(x)[ax]
    w = backend.ops.numpy.add(backend.ops.numpy.arange(n, dtype=dtype), backend.ops.cast(offset, dtype))
    bshape = [1] * ndim
    bshape[ax] = -1
    w = backend.ops.numpy.reshape(w, bshape)
    e = backend.ops.numpy.square(x)
    num = backend.ops.numpy.sum(backend.ops.numpy.multiply(e, w), axis=ax, keepdims=keepdims)
    den = backend.ops.numpy.sum(e, axis=ax, keepdims=keepdims)
    is_zero = backend.ops.numpy.equal(den, backend.ops.cast(0.0, dtype))
    safe_den = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(den), den)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(num), backend.ops.numpy.divide(num, safe_den))''',
        naive_code='''def _axis_energy_centroid(x, offset=0, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "axis_energy_centroid"):
        return backend.ops.numpy.axis_energy_centroid(x, offset=offset, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    ndim = len(x.shape)
    ax = canonicalize_axis(axis, ndim)
    n = backend.ops.shape(x)[ax]
    w = backend.ops.numpy.reshape(backend.ops.numpy.add(backend.ops.numpy.arange(n, dtype=dtype), backend.ops.cast(offset, dtype)), [1]*ax + [-1] + [1]*(ndim - ax - 1))
    e = backend.ops.numpy.square(x)
    den = backend.ops.numpy.sum(e, axis=ax, keepdims=keepdims)
    return backend.ops.numpy.where(backend.ops.numpy.equal(den, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(den), backend.ops.numpy.divide(backend.ops.numpy.sum(backend.ops.numpy.multiply(e, w), axis=ax, keepdims=keepdims), den))''',
    ),
    dict(
        name="axis_demean_offset", module="numpy", signature="x, offset=1.0, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Center `x` along `axis` and add a constant `offset`: `x - mean(x, axis, keepdims=True) + offset`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    offset: Target mean offset.\n    axis: Axis to center.\n\nReturns:\n    Shifted tensor.",
        ref="(x.astype(np.result_type(x, np.float32)) - np.mean(x.astype(np.result_type(x, np.float32)), axis=-1, keepdims=True) + 1.0).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: subtract mean along axis and add cast(offset, dtype).",
        code='''def _axis_demean_offset(x, offset=1.0, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "axis_demean_offset"):
        return backend.ops.numpy.axis_demean_offset(x, offset=offset, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    mu = backend.ops.numpy.mean(x, axis=axis, keepdims=True)
    return backend.ops.numpy.add(backend.ops.numpy.subtract(x, mu), backend.ops.cast(offset, dtype))''',
    ),
    dict(
        name="axis_shift_to_zero_min", module="numpy", signature="x, offset=0.0, axis=-1", arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Shift slices along `axis` so their minimum equals `offset`: `x - min(x, axis, keepdims=True) + offset`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    offset: New minimum value.\n    axis: Axis to shift.\n\nReturns:\n    Shifted tensor.",
        ref="(x.astype(np.result_type(x, np.float32)) - np.min(x.astype(np.result_type(x, np.float32)), axis=-1, keepdims=True)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: x - min(x, axis=axis, keepdims=True) + offset.",
        code='''def _axis_shift_to_zero_min(x, offset=0.0, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "axis_shift_to_zero_min"):
        return backend.ops.numpy.axis_shift_to_zero_min(x, offset=offset, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    mn = backend.ops.numpy.min(x, axis=axis, keepdims=True)
    return backend.ops.numpy.add(backend.ops.numpy.subtract(x, mn), backend.ops.cast(offset, dtype))''',
    ),
    dict(
        name="axis_shift_to_zero_max", module="numpy", signature="x, offset=0.0, axis=-1", arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Shift slices along `axis` so their maximum equals `offset`: `x - max(x, axis, keepdims=True) + offset`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    offset: New maximum value.\n    axis: Axis to shift.\n\nReturns:\n    Shifted tensor.",
        ref="(x.astype(np.result_type(x, np.float32)) - np.max(x.astype(np.result_type(x, np.float32)), axis=-1, keepdims=True)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: x - max(x, axis=axis, keepdims=True) + offset.",
        code='''def _axis_shift_to_zero_max(x, offset=0.0, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "axis_shift_to_zero_max"):
        return backend.ops.numpy.axis_shift_to_zero_max(x, offset=offset, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    mx = backend.ops.numpy.max(x, axis=axis, keepdims=True)
    return backend.ops.numpy.add(backend.ops.numpy.subtract(x, mx), backend.ops.cast(offset, dtype))''',
    ),
    dict(
        name="lag_diff_axis", module="numpy", signature="x, offset=1, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Non-periodic lag difference along `axis`: `slice(offset:) - slice(:-offset)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    offset: Positive lag.\n    axis: Axis to difference.\n\nReturns:\n    Difference tensor.",
        ref="x[..., 1:] - x[..., :-1]",
        spec="- Dtype: preserved as x.dtype.\n"
             "- Shapes: moves `axis` to -1 via moveaxis, slices [..., offset:] - [..., :-offset], and moves axis back.",
        code='''def _lag_diff_axis(x, offset=1, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "lag_diff_axis"):
        return backend.ops.numpy.lag_diff_axis(x, offset=offset, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    ax = canonicalize_axis(axis, len(x.shape))
    y = backend.ops.numpy.moveaxis(x, ax, -1)
    d = backend.ops.numpy.subtract(y[..., offset:], y[..., :-offset])
    return backend.ops.numpy.moveaxis(d, -1, ax)''',
    ),
    dict(
        name="lag_sum_axis", module="numpy", signature="x, offset=1, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Non-periodic lag sum along `axis`: `slice(offset:) + slice(:-offset)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    offset: Positive lag.\n    axis: Axis to sum.\n\nReturns:\n    Sum tensor.",
        ref="x[..., 1:] + x[..., :-1]",
        spec="- Dtype: preserved as x.dtype.\n"
             "- Shapes: moves `axis` to -1, adds [..., offset:] + [..., :-offset], and moves axis back.",
        code='''def _lag_sum_axis(x, offset=1, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "lag_sum_axis"):
        return backend.ops.numpy.lag_sum_axis(x, offset=offset, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    ax = canonicalize_axis(axis, len(x.shape))
    y = backend.ops.numpy.moveaxis(x, ax, -1)
    s = backend.ops.numpy.add(y[..., offset:], y[..., :-offset])
    return backend.ops.numpy.moveaxis(s, -1, ax)''',
    ),
    dict(
        name="lag_ratio_pos_axis", module="numpy", signature="x, offset=1, axis=-1", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Positive lag ratio `slice(offset:) / slice(:-offset)` along `axis`.\n\n"
                  "Arguments:\n    x: Positive tensor.\n    offset: Positive lag.\n    axis: Axis to divide.\n\nReturns:\n    Ratio tensor.",
        ref="(x.astype(np.result_type(x, np.float32))[..., 1:] / x.astype(np.result_type(x, np.float32))[..., :-1]).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Shapes: moves `axis` to -1, divides [..., offset:] / [..., :-offset], and moves axis back.",
        code='''def _lag_ratio_pos_axis(x, offset=1, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "lag_ratio_pos_axis"):
        return backend.ops.numpy.lag_ratio_pos_axis(x, offset=offset, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    ax = canonicalize_axis(axis, len(x.shape))
    y = backend.ops.numpy.moveaxis(x, ax, -1)
    r = backend.ops.numpy.divide(y[..., offset:], y[..., :-offset])
    return backend.ops.numpy.moveaxis(r, -1, ax)''',
    ),
    dict(
        name="lag_log_return_axis", module="numpy", signature="x, offset=1, axis=-1", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Log-return `log(x[offset:]) - log(x[:-offset])` along `axis` for positive series.\n\n"
                  "Arguments:\n    x: Positive tensor.\n    offset: Positive lag.\n    axis: Time axis.\n\nReturns:\n    Log-return tensor.",
        ref="(np.log(x.astype(np.result_type(x, np.float32))[..., 1:]) - np.log(x.astype(np.result_type(x, np.float32))[..., :-1])).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Shapes: moves `axis` to -1, computes log(y[..., offset:]) - log(y[..., :-offset]), and moves axis back.",
        code='''def _lag_log_return_axis(x, offset=1, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "lag_log_return_axis"):
        return backend.ops.numpy.lag_log_return_axis(x, offset=offset, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    ax = canonicalize_axis(axis, len(x.shape))
    ly = backend.ops.numpy.log(backend.ops.numpy.moveaxis(x, ax, -1))
    r = backend.ops.numpy.subtract(ly[..., offset:], ly[..., :-offset])
    return backend.ops.numpy.moveaxis(r, -1, ax)''',
    ),
    dict(
        name="shift_zero_right_axis", module="numpy", signature="x, offset=1, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Shift elements right by `offset` along `axis`, filling vacated leading entries with `0`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    offset: Positive shift.\n    axis: Axis to shift.\n\nReturns:\n    Shifted tensor, same shape as `x`.",
        ref="np.concatenate([np.zeros(x.shape[:-1] + (1,), dtype=x.dtype), x[..., :-1]], axis=-1)",
        spec="- Dtype: preserved via zeros_like.\n"
             "- Shapes: moves `axis` to -1, concatenates zeros_like(y[..., :offset]) with y[..., :-offset], moves back.",
        code='''def _shift_zero_right_axis(x, offset=1, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "shift_zero_right_axis"):
        return backend.ops.numpy.shift_zero_right_axis(x, offset=offset, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    ax = canonicalize_axis(axis, len(x.shape))
    y = backend.ops.numpy.moveaxis(x, ax, -1)
    pad = backend.ops.numpy.zeros_like(y[..., :offset])
    out = backend.ops.numpy.concatenate([pad, y[..., :-offset]], axis=-1)
    return backend.ops.numpy.moveaxis(out, -1, ax)''',
    ),
    dict(
        name="shift_zero_left_axis", module="numpy", signature="x, offset=1, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Shift elements left by `offset` along `axis`, filling vacated trailing entries with `0`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    offset: Positive shift.\n    axis: Axis to shift.\n\nReturns:\n    Shifted tensor, same shape as `x`.",
        ref="np.concatenate([x[..., 1:], np.zeros(x.shape[:-1] + (1,), dtype=x.dtype)], axis=-1)",
        spec="- Dtype: preserved via zeros_like.\n"
             "- Shapes: moves `axis` to -1, concatenates y[..., offset:] with zeros_like(y[..., :offset]), moves back.",
        code='''def _shift_zero_left_axis(x, offset=1, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "shift_zero_left_axis"):
        return backend.ops.numpy.shift_zero_left_axis(x, offset=offset, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    ax = canonicalize_axis(axis, len(x.shape))
    y = backend.ops.numpy.moveaxis(x, ax, -1)
    pad = backend.ops.numpy.zeros_like(y[..., :offset])
    out = backend.ops.numpy.concatenate([y[..., offset:], pad], axis=-1)
    return backend.ops.numpy.moveaxis(out, -1, ax)''',
    ),
    dict(
        name="axis_first_last_diff", module="numpy", signature="x, axis=-1, keepdims=False", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Difference between last and first elements along `axis`: `x[..., -1] - x[..., 0]`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Endpoint difference tensor.",
        ref="(x[..., -1] - x[..., 0]).astype(x.dtype)",
        spec="- Dtype: preserved as x.dtype.\n"
             "- Shapes: moves `axis` to -1, slices last - first, and handles keepdims cleanly.",
        code='''def _axis_first_last_diff(x, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "axis_first_last_diff"):
        return backend.ops.numpy.axis_first_last_diff(x, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    ax = canonicalize_axis(axis, len(x.shape))
    y = backend.ops.numpy.moveaxis(x, ax, -1)
    if keepdims:
        out = backend.ops.numpy.subtract(y[..., -1:], y[..., :1])
        return backend.ops.numpy.moveaxis(out, -1, ax)
    return backend.ops.numpy.subtract(y[..., -1], y[..., 0])''',
    ),
    dict(
        name="axis_first_last_avg", module="numpy", signature="x, axis=-1, keepdims=False", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Average of first and last elements along `axis`: `0.5 * (x[..., 0] + x[..., -1])`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Endpoint average tensor.",
        ref="(0.5 * (x.astype(np.result_type(x, np.float32))[..., 0] + x.astype(np.result_type(x, np.float32))[..., -1])).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Shapes: moves `axis` to -1, averages first and last slices, handles keepdims.",
        code='''def _axis_first_last_avg(x, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "axis_first_last_avg"):
        return backend.ops.numpy.axis_first_last_avg(x, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    ax = canonicalize_axis(axis, len(x.shape))
    y = backend.ops.numpy.moveaxis(x, ax, -1)
    half = backend.ops.cast(0.5, dtype)
    if keepdims:
        out = backend.ops.numpy.multiply(half, backend.ops.numpy.add(y[..., :1], y[..., -1:]))
        return backend.ops.numpy.moveaxis(out, -1, ax)
    return backend.ops.numpy.multiply(half, backend.ops.numpy.add(y[..., 0], y[..., -1]))''',
    ),
    dict(
        name="axis_weighted_avg3", module="numpy", signature="x, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Periodic binomial 3-tap filter `0.25 * roll(x, -1) + 0.5 * x + 0.25 * roll(x, 1)` along `axis`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to filter.\n\nReturns:\n    Filtered tensor.",
        ref="(0.25 * np.roll(x.astype(np.result_type(x, np.float32)), -1, axis=-1) + 0.5 * x.astype(np.result_type(x, np.float32)) + 0.25 * np.roll(x.astype(np.result_type(x, np.float32)), 1, axis=-1)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: 0.25 * roll(x, -1, axis) + 0.5 * x + 0.25 * roll(x, 1, axis).",
        code='''def _axis_weighted_avg3(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "axis_weighted_avg3"):
        return backend.ops.numpy.axis_weighted_avg3(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    q = backend.ops.cast(0.25, dtype)
    h = backend.ops.cast(0.5, dtype)
    neighbors = backend.ops.numpy.add(backend.ops.numpy.roll(x, -1, axis=axis), backend.ops.numpy.roll(x, 1, axis=axis))
    return backend.ops.numpy.add(backend.ops.numpy.multiply(h, x), backend.ops.numpy.multiply(q, neighbors))''',
    ),
    dict(
        name="axis_offset_blend", module="numpy", signature="x, offset=1, alpha=0.7, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Convex blend `alpha * x + (1 - alpha) * roll(x, offset, axis=axis)` along `axis`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    offset: Roll offset.\n    alpha: Blend weight.\n    axis: Axis to roll.\n\nReturns:\n    Blended tensor.",
        ref="(0.7 * x.astype(np.result_type(x, np.float32)) + 0.3 * np.roll(x.astype(np.result_type(x, np.float32)), 1, axis=-1)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: alpha * x + (1 - alpha) * roll(x, offset, axis).",
        code='''def _axis_offset_blend(x, offset=1, alpha=0.7, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "axis_offset_blend"):
        return backend.ops.numpy.axis_offset_blend(x, offset=offset, alpha=alpha, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    a = backend.ops.cast(alpha, dtype)
    b = backend.ops.cast(1.0 - alpha, dtype)
    return backend.ops.numpy.add(
        backend.ops.numpy.multiply(a, x),
        backend.ops.numpy.multiply(b, backend.ops.numpy.roll(x, offset, axis=axis)),
    )''',
    ),

    # =========================================================================
    # FAMILY D: `data_format` Image Ops (25 tasks; no grayscale or luma)
    # =========================================================================
    dict(
        name="channel_mean_img", module="numpy", signature='images, data_format="channels_last", keepdims=True', arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Mean across the channel axis determined by `data_format` (`channels_last` -> -1, `channels_first` -> -3 or 0 for rank < 3).\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `channels_last` or `channels_first`.\n    keepdims: Keep channel axis.\n\nReturns:\n    Channel-averaged tensor.",
        ref="np.mean(x.astype(np.result_type(x, np.float32)), axis=-1, keepdims=True).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(images).\n"
             "- Data format: resolves channel axis from data_format and len(images.shape), then reduces mean.",
        code='''def _channel_mean_img(images, data_format="channels_last", keepdims=True):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "channel_mean_img"):
        return backend.ops.numpy.channel_mean_img(images, data_format=data_format, keepdims=keepdims)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(images.shape) >= 3 else 0)
    return backend.ops.numpy.mean(images, axis=c_axis, keepdims=keepdims)''',
    ),
    dict(
        name="channel_max_img", module="numpy", signature='images, data_format="channels_last", keepdims=True', arity=1, domain="nonneg",
        differentiable=True, float_output=False,
        docstring="Maximum across the channel axis determined by `data_format`.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `channels_last` or `channels_first`.\n    keepdims: Keep channel axis.\n\nReturns:\n    Channel-max tensor.",
        ref="np.max(x, axis=-1, keepdims=True)",
        spec="- Dtype: preserved as images.dtype.\n"
             "- Data format: resolves channel axis from data_format and reduces max.",
        code='''def _channel_max_img(images, data_format="channels_last", keepdims=True):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "channel_max_img"):
        return backend.ops.numpy.channel_max_img(images, data_format=data_format, keepdims=keepdims)
    images = backend.ops.convert_to_tensor(images)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(images.shape) >= 3 else 0)
    return backend.ops.numpy.max(images, axis=c_axis, keepdims=keepdims)''',
    ),
    dict(
        name="channel_min_img", module="numpy", signature='images, data_format="channels_last", keepdims=True', arity=1, domain="nonneg",
        differentiable=True, float_output=False,
        docstring="Minimum across the channel axis determined by `data_format`.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `channels_last` or `channels_first`.\n    keepdims: Keep channel axis.\n\nReturns:\n    Channel-min tensor.",
        ref="np.min(x, axis=-1, keepdims=True)",
        spec="- Dtype: preserved as images.dtype.\n"
             "- Data format: resolves channel axis from data_format and reduces min.",
        code='''def _channel_min_img(images, data_format="channels_last", keepdims=True):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "channel_min_img"):
        return backend.ops.numpy.channel_min_img(images, data_format=data_format, keepdims=keepdims)
    images = backend.ops.convert_to_tensor(images)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(images.shape) >= 3 else 0)
    return backend.ops.numpy.min(images, axis=c_axis, keepdims=keepdims)''',
    ),
    dict(
        name="channel_var_img", module="numpy", signature='images, data_format="channels_last", keepdims=True', arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Variance across the channel axis determined by `data_format`.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `channels_last` or `channels_first`.\n    keepdims: Keep channel axis.\n\nReturns:\n    Channel-variance tensor.",
        ref="np.var(x.astype(np.result_type(x, np.float32)), axis=-1, keepdims=True).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(images).\n"
             "- Data format: resolves channel axis and computes mean(square(images - mean)).",
        code='''def _channel_var_img(images, data_format="channels_last", keepdims=True):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "channel_var_img"):
        return backend.ops.numpy.channel_var_img(images, data_format=data_format, keepdims=keepdims)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(images.shape) >= 3 else 0)
    mu = backend.ops.numpy.mean(images, axis=c_axis, keepdims=True)
    return backend.ops.numpy.mean(backend.ops.numpy.square(backend.ops.numpy.subtract(images, mu)), axis=c_axis, keepdims=keepdims)''',
    ),
    dict(
        name="channel_l2_norm_img", module="numpy", signature='images, data_format="channels_last", keepdims=True', arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="L2 norm across the channel axis determined by `data_format`, with a zero-norm autodiff guard.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `channels_last` or `channels_first`.\n    keepdims: Keep channel axis.\n\nReturns:\n    Channel L2 norm tensor.",
        ref="np.sqrt(np.sum(np.square(x.astype(np.result_type(x, np.float32))), axis=-1, keepdims=True)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(images).\n"
             "- Autodiff: double where masks zero squared norm to 1 before sqrt.",
        code='''def _channel_l2_norm_img(images, data_format="channels_last", keepdims=True):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "channel_l2_norm_img"):
        return backend.ops.numpy.channel_l2_norm_img(images, data_format=data_format, keepdims=keepdims)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(images.shape) >= 3 else 0)
    s2 = backend.ops.numpy.sum(backend.ops.numpy.square(images), axis=c_axis, keepdims=keepdims)
    is_zero = backend.ops.numpy.equal(s2, backend.ops.cast(0.0, dtype))
    safe_s2 = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(s2), s2)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(s2), backend.ops.numpy.sqrt(safe_s2))''',
        naive_code='''def _channel_l2_norm_img(images, data_format="channels_last", keepdims=True):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "channel_l2_norm_img"):
        return backend.ops.numpy.channel_l2_norm_img(images, data_format=data_format, keepdims=keepdims)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(images.shape) >= 3 else 0)
    return backend.ops.numpy.sqrt(backend.ops.numpy.sum(backend.ops.numpy.square(images), axis=c_axis, keepdims=keepdims))''',
    ),
    dict(
        name="channel_l1_norm_img", module="numpy", signature='images, data_format="channels_last", keepdims=True', arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="L1 norm across the channel axis determined by `data_format`.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `channels_last` or `channels_first`.\n    keepdims: Keep channel axis.\n\nReturns:\n    Channel L1 norm tensor.",
        ref="np.sum(np.abs(x.astype(np.result_type(x, np.float32))), axis=-1, keepdims=True).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(images).\n"
             "- Data format: resolves channel axis and reduces sum(abs(images)).",
        code='''def _channel_l1_norm_img(images, data_format="channels_last", keepdims=True):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "channel_l1_norm_img"):
        return backend.ops.numpy.channel_l1_norm_img(images, data_format=data_format, keepdims=keepdims)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(images.shape) >= 3 else 0)
    return backend.ops.numpy.sum(backend.ops.numpy.abs(images), axis=c_axis, keepdims=keepdims)''',
    ),
    dict(
        name="channel_normalize_img", module="numpy", signature='images, data_format="channels_last"', arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="L2-normalize each pixel vector along the channel axis, returning `0` on zero pixels.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `channels_last` or `channels_first`.\n\nReturns:\n    Normalized image tensor.",
        ref="(lambda a: (lambda s2: np.where(s2 == 0, 0.0, a / np.sqrt(np.where(s2 == 0, 1.0, s2))))(np.sum(np.square(a), axis=-1, keepdims=True)))(x.astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(images).\n"
             "- Autodiff: double where guards zero channel norm before sqrt and division.",
        code='''def _channel_normalize_img(images, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "channel_normalize_img"):
        return backend.ops.numpy.channel_normalize_img(images, data_format=data_format)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(images.shape) >= 3 else 0)
    s2 = backend.ops.numpy.sum(backend.ops.numpy.square(images), axis=c_axis, keepdims=True)
    is_zero = backend.ops.numpy.equal(s2, backend.ops.cast(0.0, dtype))
    safe_s2 = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(s2), s2)
    out = backend.ops.numpy.divide(images, backend.ops.numpy.sqrt(safe_s2))
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(out), out)''',
        naive_code='''def _channel_normalize_img(images, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "channel_normalize_img"):
        return backend.ops.numpy.channel_normalize_img(images, data_format=data_format)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(images.shape) >= 3 else 0)
    n = backend.ops.numpy.sqrt(backend.ops.numpy.sum(backend.ops.numpy.square(images), axis=c_axis, keepdims=True))
    return backend.ops.numpy.where(backend.ops.numpy.equal(n, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(images), backend.ops.numpy.divide(images, n))''',
    ),
    dict(
        name="channel_center_img", module="numpy", signature='images, data_format="channels_last"', arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Subtract per-pixel channel mean along the channel axis.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `channels_last` or `channels_first`.\n\nReturns:\n    Centered image tensor.",
        ref="(x.astype(np.result_type(x, np.float32)) - np.mean(x.astype(np.result_type(x, np.float32)), axis=-1, keepdims=True)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(images).\n"
             "- Data format: subtracts mean(images, axis=c_axis, keepdims=True).",
        code='''def _channel_center_img(images, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "channel_center_img"):
        return backend.ops.numpy.channel_center_img(images, data_format=data_format)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(images.shape) >= 3 else 0)
    return backend.ops.numpy.subtract(images, backend.ops.numpy.mean(images, axis=c_axis, keepdims=True))''',
    ),
    dict(
        name="channel_standardize_img", module="numpy", signature='images, data_format="channels_last"', arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Standardize each pixel across channels `(x - mu_c) / std_c`, returning `0` on uniform pixels.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `channels_last` or `channels_first`.\n\nReturns:\n    Standardized image tensor.",
        ref="(lambda a: (lambda mu, v: np.where(v == 0, 0.0, (a - mu) / np.sqrt(np.where(v == 0, 1.0, v))))(np.mean(a, axis=-1, keepdims=True), np.var(a, axis=-1, keepdims=True)))(x.astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(images).\n"
             "- Autodiff: double where masks zero channel variance to 1 before sqrt and division.",
        code='''def _channel_standardize_img(images, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "channel_standardize_img"):
        return backend.ops.numpy.channel_standardize_img(images, data_format=data_format)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(images.shape) >= 3 else 0)
    c = backend.ops.numpy.subtract(images, backend.ops.numpy.mean(images, axis=c_axis, keepdims=True))
    var = backend.ops.numpy.mean(backend.ops.numpy.square(c), axis=c_axis, keepdims=True)
    is_zero = backend.ops.numpy.equal(var, backend.ops.cast(0.0, dtype))
    safe_var = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(var), var)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(c), backend.ops.numpy.divide(c, backend.ops.numpy.sqrt(safe_var)))''',
        naive_code='''def _channel_standardize_img(images, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "channel_standardize_img"):
        return backend.ops.numpy.channel_standardize_img(images, data_format=data_format)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(images.shape) >= 3 else 0)
    c = backend.ops.numpy.subtract(images, backend.ops.numpy.mean(images, axis=c_axis, keepdims=True))
    sd = backend.ops.numpy.std(images, axis=c_axis, keepdims=True)
    return backend.ops.numpy.where(backend.ops.numpy.equal(sd, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(c), backend.ops.numpy.divide(c, sd))''',
    ),
    dict(
        name="channel_reverse_img", module="numpy", signature='images, data_format="channels_last"', arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Reverse channel order (e.g., RGB <-> BGR) along the channel axis.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `channels_last` or `channels_first`.\n\nReturns:\n    Channel-reversed image tensor.",
        ref="np.flip(x, axis=-1)",
        spec="- Dtype: preserved as images.dtype.\n"
             "- Data format: flips along c_axis = -1 (channels_last) or -3/0 (channels_first).",
        code='''def _channel_reverse_img(images, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "channel_reverse_img"):
        return backend.ops.numpy.channel_reverse_img(images, data_format=data_format)
    images = backend.ops.convert_to_tensor(images)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(images.shape) >= 3 else 0)
    return backend.ops.numpy.flip(images, axis=c_axis)''',
    ),
    dict(
        name="channel_roll_img", module="numpy", signature='images, shift=1, data_format="channels_last"', arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Cyclically permute channels by `shift` along the channel axis.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    shift: Channel shift.\n    data_format: `channels_last` or `channels_first`.\n\nReturns:\n    Channel-rolled image tensor.",
        ref="np.roll(x, 1, axis=-1)",
        spec="- Dtype: preserved as images.dtype.\n"
             "- Data format: rolls along resolved channel axis.",
        code='''def _channel_roll_img(images, shift=1, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "channel_roll_img"):
        return backend.ops.numpy.channel_roll_img(images, shift=shift, data_format=data_format)
    images = backend.ops.convert_to_tensor(images)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(images.shape) >= 3 else 0)
    return backend.ops.numpy.roll(images, shift, axis=c_axis)''',
    ),
    dict(
        name="channel_softmax_img", module="numpy", signature='images, data_format="channels_last"', arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Apply numerically stable softmax across the channel axis determined by `data_format`.\n\n"
                  "Arguments:\n    images: Input logits image tensor.\n    data_format: `channels_last` or `channels_first`.\n\nReturns:\n    Per-pixel channel probability tensor.",
        ref="(lambda z: np.exp(z) / np.sum(np.exp(z), axis=-1, keepdims=True))(x.astype(np.result_type(x, np.float32)) - np.max(x.astype(np.result_type(x, np.float32)), axis=-1, keepdims=True)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(images).\n"
             "- Stability: shifts by channel max before exp and divides by channel sum.",
        code='''def _channel_softmax_img(images, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "channel_softmax_img"):
        return backend.ops.numpy.channel_softmax_img(images, data_format=data_format)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(images.shape) >= 3 else 0)
    shifted = backend.ops.numpy.subtract(images, backend.ops.numpy.max(images, axis=c_axis, keepdims=True))
    e = backend.ops.numpy.exp(shifted)
    return backend.ops.numpy.divide(e, backend.ops.numpy.sum(e, axis=c_axis, keepdims=True))''',
    ),
    dict(
        name="channel_energy_img", module="numpy", signature='images, data_format="channels_last", keepdims=True', arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Per-pixel channel energy `sum(images**2, axis=c_axis)`.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `channels_last` or `channels_first`.\n    keepdims: Keep channel axis.\n\nReturns:\n    Energy map tensor.",
        ref="np.sum(np.square(x.astype(np.result_type(x, np.float32))), axis=-1, keepdims=True).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(images).\n"
             "- Data format: reduces sum(square(images)) along resolved channel axis.",
        code='''def _channel_energy_img(images, data_format="channels_last", keepdims=True):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "channel_energy_img"):
        return backend.ops.numpy.channel_energy_img(images, data_format=data_format, keepdims=keepdims)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(images.shape) >= 3 else 0)
    return backend.ops.numpy.sum(backend.ops.numpy.square(images), axis=c_axis, keepdims=keepdims)''',
    ),
    dict(
        name="spatial_mean_img", module="numpy", signature='images, data_format="channels_last", keepdims=False', arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Global average pooling over spatial axes (all non-channel axes for 2D/3D, or axis 0 for 1D).\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `channels_last` or `channels_first`.\n    keepdims: Keep reduced spatial axes.\n\nReturns:\n    Pooled tensor.",
        ref="np.mean(x.astype(np.result_type(x, np.float32)), axis=tuple(range(x.ndim - 1)) if x.ndim >= 2 else 0).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(images).\n"
             "- Data format: resolves spatial axes from len(images.shape) and data_format, then reduces mean.",
        code='''def _spatial_mean_img(images, data_format="channels_last", keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "spatial_mean_img"):
        return backend.ops.numpy.spatial_mean_img(images, data_format=data_format, keepdims=keepdims)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    ndim = len(images.shape)
    if ndim < 2:
        axes = 0
    elif data_format == "channels_last":
        axes = tuple(range(ndim - 1))
    else:
        axes = tuple(range(1, ndim))
    return backend.ops.numpy.mean(images, axis=axes, keepdims=keepdims)''',
    ),
    dict(
        name="spatial_max_img", module="numpy", signature='images, data_format="channels_last", keepdims=False', arity=1, domain="nonneg",
        differentiable=True, float_output=False,
        docstring="Global max pooling over spatial axes according to `data_format`.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `channels_last` or `channels_first`.\n    keepdims: Keep reduced spatial axes.\n\nReturns:\n    Pooled tensor.",
        ref="np.max(x, axis=tuple(range(x.ndim - 1)) if x.ndim >= 2 else 0)",
        spec="- Dtype: preserved as images.dtype.\n"
             "- Data format: resolves spatial axes from len(images.shape) and data_format, then reduces max.",
        code='''def _spatial_max_img(images, data_format="channels_last", keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "spatial_max_img"):
        return backend.ops.numpy.spatial_max_img(images, data_format=data_format, keepdims=keepdims)
    images = backend.ops.convert_to_tensor(images)
    ndim = len(images.shape)
    if ndim < 2:
        axes = 0
    elif data_format == "channels_last":
        axes = tuple(range(ndim - 1))
    else:
        axes = tuple(range(1, ndim))
    return backend.ops.numpy.max(images, axis=axes, keepdims=keepdims)''',
    ),
    dict(
        name="spatial_min_img", module="numpy", signature='images, data_format="channels_last", keepdims=False', arity=1, domain="nonneg",
        differentiable=True, float_output=False,
        docstring="Global min pooling over spatial axes according to `data_format`.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `channels_last` or `channels_first`.\n    keepdims: Keep reduced spatial axes.\n\nReturns:\n    Pooled tensor.",
        ref="np.min(x, axis=tuple(range(x.ndim - 1)) if x.ndim >= 2 else 0)",
        spec="- Dtype: preserved as images.dtype.\n"
             "- Data format: resolves spatial axes and reduces min.",
        code='''def _spatial_min_img(images, data_format="channels_last", keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "spatial_min_img"):
        return backend.ops.numpy.spatial_min_img(images, data_format=data_format, keepdims=keepdims)
    images = backend.ops.convert_to_tensor(images)
    ndim = len(images.shape)
    if ndim < 2:
        axes = 0
    elif data_format == "channels_last":
        axes = tuple(range(ndim - 1))
    else:
        axes = tuple(range(1, ndim))
    return backend.ops.numpy.min(images, axis=axes, keepdims=keepdims)''',
    ),
    dict(
        name="spatial_center_img", module="numpy", signature='images, data_format="channels_last"', arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Subtract per-channel spatial mean from `images` according to `data_format`.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `channels_last` or `channels_first`.\n\nReturns:\n    Spatially centered tensor.",
        ref="(lambda a, ax: a - np.mean(a, axis=ax, keepdims=True))(x.astype(np.result_type(x, np.float32)), tuple(range(x.ndim - 1)) if x.ndim >= 2 else 0).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(images).\n"
             "- Data format: subtracts mean over spatial axes with keepdims=True.",
        code='''def _spatial_center_img(images, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "spatial_center_img"):
        return backend.ops.numpy.spatial_center_img(images, data_format=data_format)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    ndim = len(images.shape)
    if ndim < 2:
        axes = 0
    elif data_format == "channels_last":
        axes = tuple(range(ndim - 1))
    else:
        axes = tuple(range(1, ndim))
    return backend.ops.numpy.subtract(images, backend.ops.numpy.mean(images, axis=axes, keepdims=True))''',
    ),
    dict(
        name="spatial_var_img", module="numpy", signature='images, data_format="channels_last", keepdims=False', arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Per-channel spatial variance according to `data_format`.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `channels_last` or `channels_first`.\n    keepdims: Keep spatial axes.\n\nReturns:\n    Spatial variance tensor.",
        ref="np.var(x.astype(np.result_type(x, np.float32)), axis=tuple(range(x.ndim - 1)) if x.ndim >= 2 else 0).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(images).\n"
             "- Data format: computes spatial variance over resolved spatial axes.",
        code='''def _spatial_var_img(images, data_format="channels_last", keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "spatial_var_img"):
        return backend.ops.numpy.spatial_var_img(images, data_format=data_format, keepdims=keepdims)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    ndim = len(images.shape)
    if ndim < 2:
        axes = 0
    elif data_format == "channels_last":
        axes = tuple(range(ndim - 1))
    else:
        axes = tuple(range(1, ndim))
    mu = backend.ops.numpy.mean(images, axis=axes, keepdims=True)
    return backend.ops.numpy.mean(backend.ops.numpy.square(backend.ops.numpy.subtract(images, mu)), axis=axes, keepdims=keepdims)''',
    ),
    dict(
        name="spatial_flip_width_img", module="numpy", signature='images, data_format="channels_last"', arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Horizontally flip images along the width axis (`-2` for `channels_last`, `-1` for `channels_first`; axis `0` for 1D).\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `channels_last` or `channels_first`.\n\nReturns:\n    Horizontally flipped tensor.",
        ref="np.flip(x, axis=-2 if x.ndim >= 2 else 0)",
        spec="- Dtype: preserved as images.dtype.\n"
             "- Data format: resolves width axis from data_format and len(images.shape), then calls flip.",
        code='''def _spatial_flip_width_img(images, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "spatial_flip_width_img"):
        return backend.ops.numpy.spatial_flip_width_img(images, data_format=data_format)
    images = backend.ops.convert_to_tensor(images)
    if len(images.shape) < 2:
        w_axis = 0
    else:
        w_axis = -2 if data_format == "channels_last" else -1
    return backend.ops.numpy.flip(images, axis=w_axis)''',
    ),
    dict(
        name="image_invert_unit", module="numpy", signature='images, data_format="channels_last"', arity=1, domain="unit",
        differentiable=True, float_output=True,
        docstring="Invert normalized `[0, 1]` images: `1 - images`.\n\n"
                  "Arguments:\n    images: Normalized image tensor in [0, 1].\n    data_format: `channels_last` or `channels_first`.\n\nReturns:\n    Inverted image tensor.",
        ref="(1.0 - x.astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(images).\n"
             "- Composition: subtract(1.0, images).",
        code='''def _image_invert_unit(images, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "image_invert_unit"):
        return backend.ops.numpy.image_invert_unit(images, data_format=data_format)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    return backend.ops.numpy.subtract(backend.ops.cast(1.0, dtype), images)''',
    ),
    dict(
        name="image_gamma_encode", module="numpy", signature='images, gamma=2.2, data_format="channels_last"', arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Apply gamma power transform `images**gamma` for positive image intensities.\n\n"
                  "Arguments:\n    images: Positive image tensor.\n    gamma: Positive exponent.\n    data_format: `channels_last` or `channels_first`.\n\nReturns:\n    Gamma-transformed tensor.",
        ref="np.power(x.astype(np.result_type(x, np.float32)), 2.2).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(images).\n"
             "- Composition: power(images, cast(gamma, dtype)).",
        code='''def _image_gamma_encode(images, gamma=2.2, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "image_gamma_encode"):
        return backend.ops.numpy.image_gamma_encode(images, gamma=gamma, data_format=data_format)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    return backend.ops.numpy.power(images, backend.ops.cast(gamma, dtype))''',
    ),
    dict(
        name="image_contrast_adjust", module="numpy", signature='images, factor=1.5, data_format="channels_last"', arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Adjust image contrast around per-channel spatial mean: `mean + factor * (images - mean)`.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    factor: Contrast scale.\n    data_format: `channels_last` or `channels_first`.\n\nReturns:\n    Contrast-adjusted tensor.",
        ref="(lambda a, ax: np.mean(a, axis=ax, keepdims=True) + 1.5 * (a - np.mean(a, axis=ax, keepdims=True)))(x.astype(np.result_type(x, np.float32)), tuple(range(x.ndim - 1)) if x.ndim >= 2 else 0).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(images).\n"
             "- Data format: computes spatial mean per channel and scales deviations by factor.",
        code='''def _image_contrast_adjust(images, factor=1.5, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "image_contrast_adjust"):
        return backend.ops.numpy.image_contrast_adjust(images, factor=factor, data_format=data_format)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    ndim = len(images.shape)
    if ndim < 2:
        axes = 0
    elif data_format == "channels_last":
        axes = tuple(range(ndim - 1))
    else:
        axes = tuple(range(1, ndim))
    mu = backend.ops.numpy.mean(images, axis=axes, keepdims=True)
    return backend.ops.numpy.add(
        mu,
        backend.ops.numpy.multiply(backend.ops.cast(factor, dtype), backend.ops.numpy.subtract(images, mu)),
    )''',
    ),
    dict(
        name="image_brightness_clip", module="numpy", signature='images, delta=0.2, data_format="channels_last"', arity=1, domain="unit",
        differentiable=True, float_output=True,
        docstring="Shift brightness by `delta` and clip to `[0, 1]`.\n\n"
                  "Arguments:\n    images: Normalized image tensor in [0, 1].\n    delta: Brightness shift.\n    data_format: `channels_last` or `channels_first`.\n\nReturns:\n    Adjusted tensor in [0, 1].",
        ref="np.clip(x.astype(np.result_type(x, np.float32)) + 0.2, 0.0, 1.0).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(images).\n"
             "- Composition: clip(images + delta, 0, 1).",
        code='''def _image_brightness_clip(images, delta=0.2, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "image_brightness_clip"):
        return backend.ops.numpy.image_brightness_clip(images, delta=delta, data_format=data_format)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    shifted = backend.ops.numpy.add(images, backend.ops.cast(delta, dtype))
    return backend.ops.numpy.clip(shifted, backend.ops.cast(0.0, dtype), backend.ops.cast(1.0, dtype))''',
    ),
    dict(
        name="image_solarize_half", module="numpy", signature='images, threshold=0.5, data_format="channels_last"', arity=1, domain="unit",
        differentiable=True, float_output=True,
        docstring="Solarize `[0, 1]` images: invert pixels `>= threshold` (`1 - x`), leaving others unchanged.\n\n"
                  "Arguments:\n    images: Normalized image tensor in [0, 1].\n    threshold: Solarize threshold.\n    data_format: `channels_last` or `channels_first`.\n\nReturns:\n    Solarized image tensor.",
        ref="np.where(x.astype(np.result_type(x, np.float32)) >= 0.5, 1.0 - x.astype(np.result_type(x, np.float32)), x.astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(images).\n"
             "- Composition: where(images >= threshold, 1 - images, images).",
        code='''def _image_solarize_half(images, threshold=0.5, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "image_solarize_half"):
        return backend.ops.numpy.image_solarize_half(images, threshold=threshold, data_format=data_format)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    return backend.ops.numpy.where(
        backend.ops.numpy.greater_equal(images, backend.ops.cast(threshold, dtype)),
        backend.ops.numpy.subtract(backend.ops.cast(1.0, dtype), images),
        images,
    )''',
    ),
    dict(
        name="image_blend_alpha", module="numpy", signature='img1, img2, alpha=0.5, data_format="channels_last"', arity=2, domain="unit",
        differentiable=True, float_output=True,
        docstring="Alpha-blend two images `alpha * img1 + (1 - alpha) * img2`.\n\n"
                  "Arguments:\n    img1: First image tensor.\n    img2: Second image tensor.\n    alpha: Blend weight in [0, 1].\n    data_format: `channels_last` or `channels_first`.\n\nReturns:\n    Blended image tensor.",
        ref="(0.5 * x.astype(np.result_type(x, y, np.float32)) + 0.5 * y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(img1, img2) promoted to float.\n"
             "- Composition: alpha * img1 + (1 - alpha) * img2.",
        code='''def _image_blend_alpha(img1, img2, alpha=0.5, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "image_blend_alpha"):
        return backend.ops.numpy.image_blend_alpha(img1, img2, alpha=alpha, data_format=data_format)
    img1 = backend.ops.convert_to_tensor(img1)
    img2 = backend.ops.convert_to_tensor(img2)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(img1.dtype, img2.dtype))
    img1 = backend.ops.cast(img1, dtype)
    img2 = backend.ops.cast(img2, dtype)
    a = backend.ops.cast(alpha, dtype)
    b = backend.ops.cast(1.0 - alpha, dtype)
    return backend.ops.numpy.add(backend.ops.numpy.multiply(a, img1), backend.ops.numpy.multiply(b, img2))''',
    ),
]
