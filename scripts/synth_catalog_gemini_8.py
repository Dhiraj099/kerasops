"""Curated synthetic Keras 3 backend-agnostic op catalog — Run-2 Batch, Part 2 (60 tasks).

Theme: NumPy-API-shaped utilities with keyword defaults (`axis=None`, `keepdims=False`, `dtype=None`, `k=0`, `ddof=0`, `data_format`).
  - Family C: Reductions with axis=None / keepdims=False / ddof=0 / dtype=None (24 tasks)
  - Family D: Offset / shift / k=0 / axis=-1 utilities (18 tasks)
  - Family E: data_format image utilities (18 tasks)
"""

TASKS = [
    # =========================================================================
    # FAMILY C: Reductions with axis=None, keepdims=False, ddof=0, dtype=None (24 tasks)
    # =========================================================================
    dict(
        name="mean_square_reduce", module="numpy", signature="x, axis=None, keepdims=False, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Compute mean of squared values `mean(x^2, axis=axis, keepdims=keepdims)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis or axes to reduce; `None` reduces all.\n    keepdims: Whether to keep reduced dimensions.\n    dtype: Optional float output dtype.\n\nReturns:\n    Reduced tensor.",
        ref="np.mean(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)) ** 2, axis=None, keepdims=False).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Reduction: mean(square(x), axis=axis, keepdims=keepdims).",
        code='''def _mean_square_reduce(x, axis=None, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mean_square_reduce"):
        return backend.ops.numpy.mean_square_reduce(x, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    return backend.ops.numpy.mean(backend.ops.numpy.square(x), axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="sum_square_reduce", module="numpy", signature="x, axis=None, keepdims=False, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Compute sum of squared values `sum(x^2, axis=axis, keepdims=keepdims)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis or axes to reduce.\n    keepdims: Whether to keep reduced dimensions.\n    dtype: Optional output dtype.\n\nReturns:\n    Reduced tensor.",
        ref="np.sum(x * x, axis=None, keepdims=False).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Reduction: sum(multiply(x, x), axis=axis, keepdims=keepdims).",
        code='''def _sum_square_reduce(x, axis=None, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sum_square_reduce"):
        return backend.ops.numpy.sum_square_reduce(x, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    return backend.ops.cast(backend.ops.numpy.sum(backend.ops.numpy.multiply(x, x), axis=axis, keepdims=keepdims), out_dtype)''',
    ),
    dict(
        name="mean_abs_reduce", module="numpy", signature="x, axis=None, keepdims=False, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Compute mean absolute magnitude `mean(|x|, axis=axis, keepdims=keepdims)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis or axes to reduce.\n    keepdims: Whether to keep reduced dimensions.\n    dtype: Optional float output dtype.\n\nReturns:\n    Reduced tensor.",
        ref="np.mean(np.abs(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))), axis=None, keepdims=False).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Reduction: mean(abs(x), axis=axis, keepdims=keepdims).",
        code='''def _mean_abs_reduce(x, axis=None, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mean_abs_reduce"):
        return backend.ops.numpy.mean_abs_reduce(x, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    return backend.ops.numpy.mean(backend.ops.numpy.abs(x), axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="sum_abs_reduce", module="numpy", signature="x, axis=None, keepdims=False, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Compute L1 sum `sum(|x|, axis=axis, keepdims=keepdims)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis or axes to reduce.\n    keepdims: Whether to keep reduced dimensions.\n    dtype: Optional output dtype.\n\nReturns:\n    Reduced tensor.",
        ref="np.sum(np.abs(x), axis=None, keepdims=False).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Reduction: sum(abs(x), axis=axis, keepdims=keepdims).",
        code='''def _sum_abs_reduce(x, axis=None, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sum_abs_reduce"):
        return backend.ops.numpy.sum_abs_reduce(x, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    return backend.ops.cast(backend.ops.numpy.sum(backend.ops.numpy.abs(x), axis=axis, keepdims=keepdims), out_dtype)''',
    ),
    dict(
        name="rms_reduce", module="numpy", signature="x, axis=None, keepdims=False, dtype=None", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Compute root-mean-square `sqrt(mean(x^2, axis=axis, keepdims=keepdims))`.\n\n"
                  "Arguments:\n    x: Positive input tensor.\n    axis: Axis or axes to reduce.\n    keepdims: Whether to keep reduced dimensions.\n    dtype: Optional float output dtype.\n\nReturns:\n    Reduced RMS tensor.",
        ref="np.sqrt(np.mean(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)) ** 2, axis=None, keepdims=False)).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Reduction: sqrt(mean(square(x), axis=axis, keepdims=keepdims)).",
        code='''def _rms_reduce(x, axis=None, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "rms_reduce"):
        return backend.ops.numpy.rms_reduce(x, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    return backend.ops.numpy.sqrt(backend.ops.numpy.mean(backend.ops.numpy.square(x), axis=axis, keepdims=keepdims))''',
    ),
    dict(
        name="mean_cube_reduce", module="numpy", signature="x, axis=None, keepdims=False, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Compute third raw moment `mean(x^3, axis=axis, keepdims=keepdims)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis or axes to reduce.\n    keepdims: Whether to keep reduced dimensions.\n    dtype: Optional float output dtype.\n\nReturns:\n    Reduced tensor.",
        ref="np.mean(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)) ** 3, axis=None, keepdims=False).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Reduction: mean(x * x * x, axis=axis, keepdims=keepdims).",
        code='''def _mean_cube_reduce(x, axis=None, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mean_cube_reduce"):
        return backend.ops.numpy.mean_cube_reduce(x, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    x3 = backend.ops.numpy.multiply(backend.ops.numpy.multiply(x, x), x)
    return backend.ops.numpy.mean(x3, axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="mean_fourth_reduce", module="numpy", signature="x, axis=None, keepdims=False, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Compute fourth raw moment `mean(x^4, axis=axis, keepdims=keepdims)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis or axes to reduce.\n    keepdims: Whether to keep reduced dimensions.\n    dtype: Optional float output dtype.\n\nReturns:\n    Reduced tensor.",
        ref="np.mean(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)) ** 4, axis=None, keepdims=False).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Reduction: mean(square(square(x)), axis=axis, keepdims=keepdims).",
        code='''def _mean_fourth_reduce(x, axis=None, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mean_fourth_reduce"):
        return backend.ops.numpy.mean_fourth_reduce(x, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    x2 = backend.ops.numpy.square(x)
    return backend.ops.numpy.mean(backend.ops.numpy.square(x2), axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="centered_var_ddof", module="numpy", signature="x, axis=None, ddof=0, keepdims=False, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Compute sample variance with degrees-of-freedom adjustment `ddof`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis or axes to reduce.\n    ddof: Delta degrees of freedom.\n    keepdims: Whether to keep reduced dimensions.\n    dtype: Optional float output dtype.\n\nReturns:\n    Variance tensor.",
        ref="np.var(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)), axis=None, ddof=0, keepdims=False).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Reduction: sum((x - mean)^2) / maximum(count - ddof, 1).",
        code='''def _centered_var_ddof(x, axis=None, ddof=0, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "centered_var_ddof"):
        return backend.ops.numpy.centered_var_ddof(x, axis=axis, ddof=ddof, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    mu = backend.ops.numpy.mean(x, axis=axis, keepdims=True)
    diff = backend.ops.numpy.subtract(x, mu)
    ss = backend.ops.numpy.sum(backend.ops.numpy.square(diff), axis=axis, keepdims=keepdims)
    count = backend.ops.numpy.sum(backend.ops.numpy.ones_like(x), axis=axis, keepdims=keepdims)
    denom = backend.ops.numpy.maximum(
        backend.ops.numpy.subtract(count, backend.ops.cast(ddof, out_dtype)),
        backend.ops.cast(1.0, out_dtype),
    )
    return backend.ops.numpy.divide(ss, denom)''',
    ),
    dict(
        name="centered_mad_reduce", module="numpy", signature="x, axis=None, keepdims=False, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Compute mean absolute deviation from the mean `mean(|x - mean(x)|)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis or axes to reduce.\n    keepdims: Whether to keep reduced dimensions.\n    dtype: Optional float output dtype.\n\nReturns:\n    Reduced tensor.",
        ref="(lambda xf: np.mean(np.abs(xf - np.mean(xf, axis=None, keepdims=True)), axis=None, keepdims=False).astype(xf.dtype))(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Reduction: mean(abs(x - mean(x, keepdims=True)), axis=axis, keepdims=keepdims).",
        code='''def _centered_mad_reduce(x, axis=None, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "centered_mad_reduce"):
        return backend.ops.numpy.centered_mad_reduce(x, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    mu = backend.ops.numpy.mean(x, axis=axis, keepdims=True)
    return backend.ops.numpy.mean(backend.ops.numpy.abs(backend.ops.numpy.subtract(x, mu)), axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="centered_third_moment", module="numpy", signature="x, axis=None, keepdims=False, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Compute third central moment `mean((x - mean(x))^3)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis or axes to reduce.\n    keepdims: Whether to keep reduced dimensions.\n    dtype: Optional float output dtype.\n\nReturns:\n    Reduced tensor.",
        ref="(lambda xf: np.mean((xf - np.mean(xf, axis=None, keepdims=True)) ** 3, axis=None, keepdims=False).astype(xf.dtype))(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Reduction: mean(d * d * d, axis=axis, keepdims=keepdims) where d = x - mean(x).",
        code='''def _centered_third_moment(x, axis=None, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "centered_third_moment"):
        return backend.ops.numpy.centered_third_moment(x, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    d = backend.ops.numpy.subtract(x, backend.ops.numpy.mean(x, axis=axis, keepdims=True))
    d3 = backend.ops.numpy.multiply(backend.ops.numpy.multiply(d, d), d)
    return backend.ops.numpy.mean(d3, axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="centered_fourth_moment", module="numpy", signature="x, axis=None, keepdims=False, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Compute fourth central moment `mean((x - mean(x))^4)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis or axes to reduce.\n    keepdims: Whether to keep reduced dimensions.\n    dtype: Optional float output dtype.\n\nReturns:\n    Reduced tensor.",
        ref="(lambda xf: np.mean((xf - np.mean(xf, axis=None, keepdims=True)) ** 4, axis=None, keepdims=False).astype(xf.dtype))(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Reduction: mean(square(square(x - mean(x))), axis=axis, keepdims=keepdims).",
        code='''def _centered_fourth_moment(x, axis=None, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "centered_fourth_moment"):
        return backend.ops.numpy.centered_fourth_moment(x, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    d = backend.ops.numpy.subtract(x, backend.ops.numpy.mean(x, axis=axis, keepdims=True))
    d2 = backend.ops.numpy.square(d)
    return backend.ops.numpy.mean(backend.ops.numpy.square(d2), axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="sum_sq_dev_reduce", module="numpy", signature="x, axis=None, keepdims=False, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Compute sum of squared deviations `sum((x - mean(x))^2)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis or axes to reduce.\n    keepdims: Whether to keep reduced dimensions.\n    dtype: Optional float output dtype.\n\nReturns:\n    Reduced tensor.",
        ref="(lambda xf: np.sum((xf - np.mean(xf, axis=None, keepdims=True)) ** 2, axis=None, keepdims=False).astype(xf.dtype))(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Reduction: sum(square(x - mean(x, keepdims=True)), axis=axis, keepdims=keepdims).",
        code='''def _sum_sq_dev_reduce(x, axis=None, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sum_sq_dev_reduce"):
        return backend.ops.numpy.sum_sq_dev_reduce(x, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    d = backend.ops.numpy.subtract(x, backend.ops.numpy.mean(x, axis=axis, keepdims=True))
    return backend.ops.numpy.sum(backend.ops.numpy.square(d), axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="sample_cov_ddof", module="numpy", signature="x, y, axis=None, ddof=0, keepdims=False, dtype=None", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Compute scalar/axis sample covariance between `x` and `y` with `ddof`.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    axis: Axis or axes to reduce.\n    ddof: Delta degrees of freedom.\n    keepdims: Whether to keep reduced dimensions.\n    dtype: Optional float output dtype.\n\nReturns:\n    Covariance tensor.",
        ref="(lambda xf, yf: (np.sum((xf - np.mean(xf, axis=None, keepdims=True)) * (yf - np.mean(yf, axis=None, keepdims=True)), axis=None, keepdims=False) / max(xf.size, 1)).astype(xf.dtype))(x.astype((np.result_type(x, y) if np.issubdtype(np.result_type(x, y), np.floating) else np.float32)), y.astype((np.result_type(x, y) if np.issubdtype(np.result_type(x, y), np.floating) else np.float32)))",
        spec="- Dtype: promote_to_float_dtype(result_type(x, y)) when dtype is None.\n"
             "- Reduction: sum((x - mean_x) * (y - mean_y)) / maximum(count - ddof, 1).",
        code='''def _sample_cov_ddof(x, y, axis=None, ddof=0, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sample_cov_ddof"):
        return backend.ops.numpy.sample_cov_ddof(x, y, axis=axis, ddof=ddof, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    out_dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype)) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    y = backend.ops.cast(y, out_dtype)
    dx = backend.ops.numpy.subtract(x, backend.ops.numpy.mean(x, axis=axis, keepdims=True))
    dy = backend.ops.numpy.subtract(y, backend.ops.numpy.mean(y, axis=axis, keepdims=True))
    num = backend.ops.numpy.sum(backend.ops.numpy.multiply(dx, dy), axis=axis, keepdims=keepdims)
    count = backend.ops.numpy.sum(backend.ops.numpy.ones_like(dx), axis=axis, keepdims=keepdims)
    denom = backend.ops.numpy.maximum(
        backend.ops.numpy.subtract(count, backend.ops.cast(ddof, out_dtype)),
        backend.ops.cast(1.0, out_dtype),
    )
    return backend.ops.numpy.divide(num, denom)''',
    ),
    dict(
        name="mse_pair_reduce", module="numpy", signature="x, y, axis=None, keepdims=False, dtype=None", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Compute mean squared difference `mean((x - y)^2, axis=axis, keepdims=keepdims)`.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    axis: Axis or axes to reduce.\n    keepdims: Whether to keep reduced dimensions.\n    dtype: Optional float output dtype.\n\nReturns:\n    Reduced MSE tensor.",
        ref="(lambda d: np.mean(d * d, axis=None, keepdims=False).astype(d.dtype))(x.astype((np.result_type(x, y) if np.issubdtype(np.result_type(x, y), np.floating) else np.float32)) - y.astype((np.result_type(x, y) if np.issubdtype(np.result_type(x, y), np.floating) else np.float32)))",
        spec="- Dtype: promote_to_float_dtype(result_type(x, y)) when dtype is None.\n"
             "- Reduction: mean(square(subtract(x, y)), axis=axis, keepdims=keepdims).",
        code='''def _mse_pair_reduce(x, y, axis=None, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mse_pair_reduce"):
        return backend.ops.numpy.mse_pair_reduce(x, y, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    out_dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype)) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    y = backend.ops.cast(y, out_dtype)
    return backend.ops.numpy.mean(backend.ops.numpy.square(backend.ops.numpy.subtract(x, y)), axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="mae_pair_reduce", module="numpy", signature="x, y, axis=None, keepdims=False, dtype=None", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Compute mean absolute difference `mean(|x - y|, axis=axis, keepdims=keepdims)`.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    axis: Axis or axes to reduce.\n    keepdims: Whether to keep reduced dimensions.\n    dtype: Optional float output dtype.\n\nReturns:\n    Reduced MAE tensor.",
        ref="(lambda d: np.mean(np.abs(d), axis=None, keepdims=False).astype(d.dtype))(x.astype((np.result_type(x, y) if np.issubdtype(np.result_type(x, y), np.floating) else np.float32)) - y.astype((np.result_type(x, y) if np.issubdtype(np.result_type(x, y), np.floating) else np.float32)))",
        spec="- Dtype: promote_to_float_dtype(result_type(x, y)) when dtype is None.\n"
             "- Reduction: mean(abs(subtract(x, y)), axis=axis, keepdims=keepdims).",
        code='''def _mae_pair_reduce(x, y, axis=None, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mae_pair_reduce"):
        return backend.ops.numpy.mae_pair_reduce(x, y, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    out_dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype)) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    y = backend.ops.cast(y, out_dtype)
    return backend.ops.numpy.mean(backend.ops.numpy.abs(backend.ops.numpy.subtract(x, y)), axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="dot_mean_pair_reduce", module="numpy", signature="x, y, axis=None, keepdims=False, dtype=None", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Compute mean elementwise product `mean(x * y, axis=axis, keepdims=keepdims)`.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    axis: Axis or axes to reduce.\n    keepdims: Whether to keep reduced dimensions.\n    dtype: Optional float output dtype.\n\nReturns:\n    Reduced tensor.",
        ref="(lambda xf, yf: np.mean(xf * yf, axis=None, keepdims=False).astype(xf.dtype))(x.astype((np.result_type(x, y) if np.issubdtype(np.result_type(x, y), np.floating) else np.float32)), y.astype((np.result_type(x, y) if np.issubdtype(np.result_type(x, y), np.floating) else np.float32)))",
        spec="- Dtype: promote_to_float_dtype(result_type(x, y)) when dtype is None.\n"
             "- Reduction: mean(multiply(x, y), axis=axis, keepdims=keepdims).",
        code='''def _dot_mean_pair_reduce(x, y, axis=None, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "dot_mean_pair_reduce"):
        return backend.ops.numpy.dot_mean_pair_reduce(x, y, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    out_dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype)) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    y = backend.ops.cast(y, out_dtype)
    return backend.ops.numpy.mean(backend.ops.numpy.multiply(x, y), axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="log_geom_mean_reduce", module="numpy", signature="x, axis=None, keepdims=False, dtype=None", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Compute log geometric mean `mean(log(x), axis=axis, keepdims=keepdims)`.\n\n"
                  "Arguments:\n    x: Positive input tensor.\n    axis: Axis or axes to reduce.\n    keepdims: Whether to keep reduced dimensions.\n    dtype: Optional float output dtype.\n\nReturns:\n    Reduced tensor.",
        ref="np.mean(np.log(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))), axis=None, keepdims=False).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Reduction: mean(log(x), axis=axis, keepdims=keepdims).",
        code='''def _log_geom_mean_reduce(x, axis=None, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "log_geom_mean_reduce"):
        return backend.ops.numpy.log_geom_mean_reduce(x, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    return backend.ops.numpy.mean(backend.ops.numpy.log(x), axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="harmonic_mean_reduce", module="numpy", signature="x, axis=None, keepdims=False, dtype=None", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Compute harmonic mean `1 / mean(1 / x, axis=axis, keepdims=keepdims)`.\n\n"
                  "Arguments:\n    x: Positive input tensor.\n    axis: Axis or axes to reduce.\n    keepdims: Whether to keep reduced dimensions.\n    dtype: Optional float output dtype.\n\nReturns:\n    Reduced harmonic mean tensor.",
        ref="(1.0 / np.mean(1.0 / x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)), axis=None, keepdims=False)).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Reduction: divide(1.0, mean(divide(1.0, x), axis=axis, keepdims=keepdims)).",
        code='''def _harmonic_mean_reduce(x, axis=None, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "harmonic_mean_reduce"):
        return backend.ops.numpy.harmonic_mean_reduce(x, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    one = backend.ops.cast(1.0, out_dtype)
    return backend.ops.numpy.divide(one, backend.ops.numpy.mean(backend.ops.numpy.divide(one, x), axis=axis, keepdims=keepdims))''',
    ),
    dict(
        name="contraharmonic_mean_reduce", module="numpy", signature="x, axis=None, keepdims=False, dtype=None", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Compute contraharmonic mean `sum(x^2) / sum(x)` along `axis`.\n\n"
                  "Arguments:\n    x: Positive input tensor.\n    axis: Axis or axes to reduce.\n    keepdims: Whether to keep reduced dimensions.\n    dtype: Optional float output dtype.\n\nReturns:\n    Reduced tensor.",
        ref="(lambda xf: (np.sum(xf * xf, axis=None, keepdims=False) / np.sum(xf, axis=None, keepdims=False)).astype(xf.dtype))(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Reduction: divide(sum(square(x)), sum(x)).",
        code='''def _contraharmonic_mean_reduce(x, axis=None, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "contraharmonic_mean_reduce"):
        return backend.ops.numpy.contraharmonic_mean_reduce(x, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    num = backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=axis, keepdims=keepdims)
    den = backend.ops.numpy.sum(x, axis=axis, keepdims=keepdims)
    return backend.ops.numpy.divide(num, den)''',
    ),
    dict(
        name="mean_log1p_abs_reduce", module="numpy", signature="x, axis=None, keepdims=False, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Compute `mean(log1p(|x|), axis=axis, keepdims=keepdims)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis or axes to reduce.\n    keepdims: Whether to keep reduced dimensions.\n    dtype: Optional float output dtype.\n\nReturns:\n    Reduced tensor.",
        ref="np.mean(np.log1p(np.abs(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)))), axis=None, keepdims=False).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Reduction: mean(log1p(abs(x)), axis=axis, keepdims=keepdims).",
        code='''def _mean_log1p_abs_reduce(x, axis=None, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mean_log1p_abs_reduce"):
        return backend.ops.numpy.mean_log1p_abs_reduce(x, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    return backend.ops.numpy.mean(backend.ops.numpy.log1p(backend.ops.numpy.abs(x)), axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="positive_fraction_reduce", module="numpy", signature="x, k=0, axis=None, keepdims=False, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Fraction of elements strictly greater than `k` along `axis`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    k: Threshold.\n    axis: Axis or axes to reduce.\n    keepdims: Whether to keep reduced dimensions.\n    dtype: Optional float output dtype.\n\nReturns:\n    Fraction tensor in `[0, 1]`.",
        ref="np.mean((x > 0).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)), axis=None, keepdims=False).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Reduction: mean(cast(greater(x, k), out_dtype), axis=axis, keepdims=keepdims).",
        code='''def _positive_fraction_reduce(x, k=0, axis=None, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "positive_fraction_reduce"):
        return backend.ops.numpy.positive_fraction_reduce(x, k=k, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    mask = backend.ops.cast(backend.ops.numpy.greater(x, backend.ops.cast(k, x.dtype)), out_dtype)
    return backend.ops.numpy.mean(mask, axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="within_band_fraction_reduce", module="numpy", signature="x, k=1, axis=None, keepdims=False, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Fraction of elements satisfying `|x| <= k` along `axis`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    k: Positive half-width.\n    axis: Axis or axes to reduce.\n    keepdims: Whether to keep reduced dimensions.\n    dtype: Optional float output dtype.\n\nReturns:\n    Fraction tensor in `[0, 1]`.",
        ref="np.mean((np.abs(x) <= 1).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)), axis=None, keepdims=False).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Reduction: mean(cast(less_equal(abs(x), k), out_dtype), axis=axis, keepdims=keepdims).",
        code='''def _within_band_fraction_reduce(x, k=1, axis=None, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "within_band_fraction_reduce"):
        return backend.ops.numpy.within_band_fraction_reduce(x, k=k, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    mask = backend.ops.cast(
        backend.ops.numpy.less_equal(backend.ops.numpy.abs(x), backend.ops.cast(k, x.dtype)),
        out_dtype,
    )
    return backend.ops.numpy.mean(mask, axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="mean_shifted_sq_reduce", module="numpy", signature="x, k=1, axis=None, keepdims=False, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Compute `mean((x - k)^2, axis=axis, keepdims=keepdims)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    k: Reference center.\n    axis: Axis or axes to reduce.\n    keepdims: Whether to keep reduced dimensions.\n    dtype: Optional float output dtype.\n\nReturns:\n    Reduced tensor.",
        ref="np.mean((x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)) - 1.0) ** 2, axis=None, keepdims=False).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Reduction: mean(square(subtract(x, k)), axis=axis, keepdims=keepdims).",
        code='''def _mean_shifted_sq_reduce(x, k=1, axis=None, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mean_shifted_sq_reduce"):
        return backend.ops.numpy.mean_shifted_sq_reduce(x, k=k, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    d = backend.ops.numpy.subtract(x, backend.ops.cast(k, out_dtype))
    return backend.ops.numpy.mean(backend.ops.numpy.square(d), axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="relative_l2_err_reduce", module="numpy", signature="x, y, axis=None, keepdims=False, dtype=None", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Compute squared relative L2 error `sum((x - y)^2) / sum(y^2)` along `axis`.\n\n"
                  "Arguments:\n    x: Estimate tensor.\n    y: Positive reference tensor.\n    axis: Axis or axes to reduce.\n    keepdims: Whether to keep reduced dimensions.\n    dtype: Optional float output dtype.\n\nReturns:\n    Relative squared error tensor.",
        ref="(lambda xf, yf: (np.sum((xf - yf) ** 2, axis=None, keepdims=False) / np.sum(yf ** 2, axis=None, keepdims=False)).astype(xf.dtype))(x.astype((np.result_type(x, y) if np.issubdtype(np.result_type(x, y), np.floating) else np.float32)), y.astype((np.result_type(x, y) if np.issubdtype(np.result_type(x, y), np.floating) else np.float32)))",
        spec="- Dtype: promote_to_float_dtype(result_type(x, y)) when dtype is None.\n"
             "- Reduction: divide(sum(square(x - y)), sum(square(y))).",
        code='''def _relative_l2_err_reduce(x, y, axis=None, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "relative_l2_err_reduce"):
        return backend.ops.numpy.relative_l2_err_reduce(x, y, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    out_dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype)) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    y = backend.ops.cast(y, out_dtype)
    num = backend.ops.numpy.sum(backend.ops.numpy.square(backend.ops.numpy.subtract(x, y)), axis=axis, keepdims=keepdims)
    den = backend.ops.numpy.sum(backend.ops.numpy.square(y), axis=axis, keepdims=keepdims)
    return backend.ops.numpy.divide(num, den)''',
    ),

    # =========================================================================
    # FAMILY D: Offset / shift / k=0 / axis=-1 utilities (18 tasks)
    # =========================================================================
    dict(
        name="circular_shift_mean_pair", module="numpy", signature="x, k=1, axis=-1, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Average `x` with its `k`-shifted copy `0.5 * (x + roll(x, k, axis=axis))`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    k: Shift offset.\n    axis: Axis to shift.\n    dtype: Optional float output dtype.\n\nReturns:\n    Averaged tensor.",
        ref="(0.5 * (x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)) + np.roll(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)), 1, axis=-1))).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Composition: multiply(0.5, add(x, roll(x, k, axis=axis))).",
        code='''def _circular_shift_mean_pair(x, k=1, axis=-1, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "circular_shift_mean_pair"):
        return backend.ops.numpy.circular_shift_mean_pair(x, k=k, axis=axis, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    return backend.ops.numpy.multiply(
        backend.ops.cast(0.5, out_dtype),
        backend.ops.numpy.add(x, backend.ops.numpy.roll(x, k, axis=axis)),
    )''',
    ),
    dict(
        name="circular_central_diff_k", module="numpy", signature="x, k=1, axis=-1, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Central circular difference `0.5 * (roll(x, -k, axis=axis) - roll(x, k, axis=axis))`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    k: Step offset.\n    axis: Axis along which to differentiate.\n    dtype: Optional float output dtype.\n\nReturns:\n    Central difference tensor.",
        ref="(0.5 * (np.roll(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)), -1, axis=-1) - np.roll(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)), 1, axis=-1))).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Composition: 0.5 * (roll(x, -k, axis) - roll(x, k, axis)).",
        code='''def _circular_central_diff_k(x, k=1, axis=-1, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "circular_central_diff_k"):
        return backend.ops.numpy.circular_central_diff_k(x, k=k, axis=axis, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    diff = backend.ops.numpy.subtract(
        backend.ops.numpy.roll(x, -k, axis=axis),
        backend.ops.numpy.roll(x, k, axis=axis),
    )
    return backend.ops.numpy.multiply(backend.ops.cast(0.5, out_dtype), diff)''',
    ),
    dict(
        name="circular_laplacian_k", module="numpy", signature="x, k=1, axis=-1, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="1D circular discrete Laplacian `roll(x, -k, axis=axis) - 2 * x + roll(x, k, axis=axis)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    k: Stride offset.\n    axis: Axis to apply operator.\n    dtype: Optional output dtype.\n\nReturns:\n    Laplacian tensor.",
        ref="(np.roll(x, -1, axis=-1) - 2 * x + np.roll(x, 1, axis=-1)).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: roll(x, -k) + roll(x, k) - 2 * x.",
        code='''def _circular_laplacian_k(x, k=1, axis=-1, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "circular_laplacian_k"):
        return backend.ops.numpy.circular_laplacian_k(x, k=k, axis=axis, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    neighbors = backend.ops.numpy.add(
        backend.ops.numpy.roll(x, -k, axis=axis),
        backend.ops.numpy.roll(x, k, axis=axis),
    )
    return backend.ops.numpy.subtract(
        neighbors,
        backend.ops.numpy.multiply(backend.ops.cast(2, out_dtype), x),
    )''',
    ),
    dict(
        name="circular_sq_diff_k", module="numpy", signature="x, k=1, axis=-1, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Squared circular lag difference `(x - roll(x, k, axis=axis))^2`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    k: Lag offset.\n    axis: Axis to shift.\n    dtype: Optional output dtype.\n\nReturns:\n    Output tensor.",
        ref="((x - np.roll(x, 1, axis=-1)) ** 2).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: d = subtract(x, roll(x, k, axis=axis)); multiply(d, d).",
        code='''def _circular_sq_diff_k(x, k=1, axis=-1, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "circular_sq_diff_k"):
        return backend.ops.numpy.circular_sq_diff_k(x, k=k, axis=axis, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    d = backend.ops.numpy.subtract(x, backend.ops.numpy.roll(x, k, axis=axis))
    return backend.ops.numpy.multiply(d, d)''',
    ),
    dict(
        name="circular_abs_diff_k", module="numpy", signature="x, k=1, axis=-1, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Absolute circular lag difference `|x - roll(x, k, axis=axis)|`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    k: Lag offset.\n    axis: Axis to shift.\n    dtype: Optional output dtype.\n\nReturns:\n    Output tensor.",
        ref="np.abs(x - np.roll(x, 1, axis=-1)).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: abs(subtract(x, roll(x, k, axis=axis))).",
        code='''def _circular_abs_diff_k(x, k=1, axis=-1, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "circular_abs_diff_k"):
        return backend.ops.numpy.circular_abs_diff_k(x, k=k, axis=axis, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    return backend.ops.numpy.abs(backend.ops.numpy.subtract(x, backend.ops.numpy.roll(x, k, axis=axis)))''',
    ),
    dict(
        name="circular_tv_reduce_k", module="numpy", signature="x, k=1, axis=-1, keepdims=False, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Mean circular total variation `mean(|x - roll(x, k, axis=axis)|, axis=axis, keepdims=keepdims)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    k: Lag offset.\n    axis: Axis to shift and reduce.\n    keepdims: Whether to keep reduced dimension.\n    dtype: Optional float output dtype.\n\nReturns:\n    Reduced variation tensor.",
        ref="np.mean(np.abs(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)) - np.roll(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)), 1, axis=-1)), axis=-1, keepdims=False).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Composition: mean(abs(x - roll(x, k, axis=axis)), axis=axis, keepdims=keepdims).",
        code='''def _circular_tv_reduce_k(x, k=1, axis=-1, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "circular_tv_reduce_k"):
        return backend.ops.numpy.circular_tv_reduce_k(x, k=k, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    diff = backend.ops.numpy.abs(backend.ops.numpy.subtract(x, backend.ops.numpy.roll(x, k, axis=axis)))
    return backend.ops.numpy.mean(diff, axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="circular_lag_energy_k", module="numpy", signature="x, k=1, axis=-1, keepdims=False, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Mean squared circular lag difference `mean((x - roll(x, k, axis=axis))^2)` along `axis`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    k: Lag offset.\n    axis: Axis to shift and reduce.\n    keepdims: Whether to keep reduced dimension.\n    dtype: Optional float output dtype.\n\nReturns:\n    Reduced energy tensor.",
        ref="np.mean((x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)) - np.roll(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)), 1, axis=-1)) ** 2, axis=-1, keepdims=False).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Composition: mean(square(x - roll(x, k, axis=axis)), axis=axis, keepdims=keepdims).",
        code='''def _circular_lag_energy_k(x, k=1, axis=-1, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "circular_lag_energy_k"):
        return backend.ops.numpy.circular_lag_energy_k(x, k=k, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    diff = backend.ops.numpy.subtract(x, backend.ops.numpy.roll(x, k, axis=axis))
    return backend.ops.numpy.mean(backend.ops.numpy.square(diff), axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="circular_lag_prod_mean_k", module="numpy", signature="x, k=1, axis=-1, keepdims=False, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Mean circular lag product `mean(x * roll(x, k, axis=axis))` along `axis`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    k: Lag offset.\n    axis: Axis to shift and reduce.\n    keepdims: Whether to keep reduced dimension.\n    dtype: Optional float output dtype.\n\nReturns:\n    Reduced tensor.",
        ref="np.mean(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)) * np.roll(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)), 1, axis=-1), axis=-1, keepdims=False).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Composition: mean(multiply(x, roll(x, k, axis=axis)), axis=axis, keepdims=keepdims).",
        code='''def _circular_lag_prod_mean_k(x, k=1, axis=-1, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "circular_lag_prod_mean_k"):
        return backend.ops.numpy.circular_lag_prod_mean_k(x, k=k, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    return backend.ops.numpy.mean(
        backend.ops.numpy.multiply(x, backend.ops.numpy.roll(x, k, axis=axis)),
        axis=axis,
        keepdims=keepdims,
    )''',
    ),
    dict(
        name="circular_cross_lag_sum", module="numpy", signature="x, y, k=1, axis=-1, keepdims=False, dtype=None", arity=2, domain="any",
        differentiable=True, float_output=False,
        docstring="Sum of `x * roll(y, k, axis=axis)` along `axis`.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    k: Shift offset applied to `y`.\n    axis: Axis to shift and reduce.\n    keepdims: Whether to keep reduced dimension.\n    dtype: Optional output dtype.\n\nReturns:\n    Reduced sum tensor.",
        ref="np.sum(x * np.roll(y, 1, axis=-1), axis=-1, keepdims=False).astype(np.result_type(x, y))",
        spec="- Dtype: result_type(x, y) when dtype is None.\n"
             "- Composition: sum(multiply(x, roll(y, k, axis=axis)), axis=axis, keepdims=keepdims).",
        code='''def _circular_cross_lag_sum(x, y, k=1, axis=-1, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "circular_cross_lag_sum"):
        return backend.ops.numpy.circular_cross_lag_sum(x, y, k=k, axis=axis, keepdims=keepdims, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    out_dtype = dtypes.result_type(x.dtype, y.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    y = backend.ops.cast(y, out_dtype)
    return backend.ops.cast(
        backend.ops.numpy.sum(
            backend.ops.numpy.multiply(x, backend.ops.numpy.roll(y, k, axis=axis)),
            axis=axis,
            keepdims=keepdims,
        ),
        out_dtype,
    )''',
    ),
    dict(
        name="circular_max_with_shift_k", module="numpy", signature="x, k=1, axis=-1, dtype=None", arity=1, domain="nonneg",
        differentiable=True, float_output=False,
        docstring="Elementwise `maximum(x, roll(x, k, axis=axis))`.\n\n"
                  "Arguments:\n    x: Non-negative input tensor.\n    k: Shift offset.\n    axis: Axis to roll.\n    dtype: Optional output dtype.\n\nReturns:\n    Output tensor.",
        ref="np.maximum(x, np.roll(x, 1, axis=-1)).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: maximum(x, roll(x, k, axis=axis)).",
        code='''def _circular_max_with_shift_k(x, k=1, axis=-1, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "circular_max_with_shift_k"):
        return backend.ops.numpy.circular_max_with_shift_k(x, k=k, axis=axis, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    return backend.ops.numpy.maximum(x, backend.ops.numpy.roll(x, k, axis=axis))''',
    ),
    dict(
        name="circular_min_with_shift_k", module="numpy", signature="x, k=1, axis=-1, dtype=None", arity=1, domain="nonneg",
        differentiable=True, float_output=False,
        docstring="Elementwise `minimum(x, roll(x, k, axis=axis))`.\n\n"
                  "Arguments:\n    x: Non-negative input tensor.\n    k: Shift offset.\n    axis: Axis to roll.\n    dtype: Optional output dtype.\n\nReturns:\n    Output tensor.",
        ref="np.minimum(x, np.roll(x, 1, axis=-1)).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: minimum(x, roll(x, k, axis=axis)).",
        code='''def _circular_min_with_shift_k(x, k=1, axis=-1, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "circular_min_with_shift_k"):
        return backend.ops.numpy.circular_min_with_shift_k(x, k=k, axis=axis, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    return backend.ops.numpy.minimum(x, backend.ops.numpy.roll(x, k, axis=axis))''',
    ),
    dict(
        name="circular_pair_diff_k", module="numpy", signature="x, y, k=1, axis=-1, dtype=None", arity=2, domain="any",
        differentiable=True, float_output=False,
        docstring="Difference between `x` and `k`-shifted `y`: `x - roll(y, k, axis=axis)`.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    k: Shift offset applied to `y`.\n    axis: Axis to roll.\n    dtype: Optional output dtype.\n\nReturns:\n    Output tensor.",
        ref="(x - np.roll(y, 1, axis=-1)).astype(np.result_type(x, y))",
        spec="- Dtype: result_type(x, y) when dtype is None.\n"
             "- Composition: subtract(x, roll(y, k, axis=axis)).",
        code='''def _circular_pair_diff_k(x, y, k=1, axis=-1, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "circular_pair_diff_k"):
        return backend.ops.numpy.circular_pair_diff_k(x, y, k=k, axis=axis, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    out_dtype = dtypes.result_type(x.dtype, y.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    y = backend.ops.cast(y, out_dtype)
    return backend.ops.numpy.subtract(x, backend.ops.numpy.roll(y, k, axis=axis))''',
    ),
    dict(
        name="circular_symmetric_avg_k", module="numpy", signature="x, k=1, axis=-1, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Average of the `+k` and `-k` circular neighbors `0.5 * (roll(x, k, axis=axis) + roll(x, -k, axis=axis))`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    k: Neighbor offset.\n    axis: Axis to roll.\n    dtype: Optional float output dtype.\n\nReturns:\n    Output tensor.",
        ref="(0.5 * (np.roll(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)), 1, axis=-1) + np.roll(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)), -1, axis=-1))).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Composition: 0.5 * (roll(x, k, axis) + roll(x, -k, axis)).",
        code='''def _circular_symmetric_avg_k(x, k=1, axis=-1, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "circular_symmetric_avg_k"):
        return backend.ops.numpy.circular_symmetric_avg_k(x, k=k, axis=axis, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    return backend.ops.numpy.multiply(
        backend.ops.cast(0.5, out_dtype),
        backend.ops.numpy.add(
            backend.ops.numpy.roll(x, k, axis=axis),
            backend.ops.numpy.roll(x, -k, axis=axis),
        ),
    )''',
    ),
    dict(
        name="circular_highpass_k", module="numpy", signature="x, k=1, axis=-1, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="High-pass residual `x - 0.5 * (roll(x, k, axis=axis) + roll(x, -k, axis=axis))`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    k: Neighbor offset.\n    axis: Axis to roll.\n    dtype: Optional float output dtype.\n\nReturns:\n    Residual tensor.",
        ref="(lambda xf: (xf - 0.5 * (np.roll(xf, 1, axis=-1) + np.roll(xf, -1, axis=-1))).astype(xf.dtype))(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Composition: x - 0.5 * (roll(x, k, axis) + roll(x, -k, axis)).",
        code='''def _circular_highpass_k(x, k=1, axis=-1, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "circular_highpass_k"):
        return backend.ops.numpy.circular_highpass_k(x, k=k, axis=axis, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    avg = backend.ops.numpy.multiply(
        backend.ops.cast(0.5, out_dtype),
        backend.ops.numpy.add(
            backend.ops.numpy.roll(x, k, axis=axis),
            backend.ops.numpy.roll(x, -k, axis=axis),
        ),
    )
    return backend.ops.numpy.subtract(x, avg)''',
    ),
    dict(
        name="axis_centered_shift_k", module="numpy", signature="x, k=1, axis=-1, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Roll `x - mean(x, axis=axis, keepdims=True)` by `k` along `axis`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    k: Shift offset.\n    axis: Target axis.\n    dtype: Optional float output dtype.\n\nReturns:\n    Centered shifted tensor.",
        ref="(lambda xf: np.roll(xf - np.mean(xf, axis=-1, keepdims=True), 1, axis=-1).astype(xf.dtype))(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Composition: roll(subtract(x, mean(x, axis=axis, keepdims=True)), k, axis=axis).",
        code='''def _axis_centered_shift_k(x, k=1, axis=-1, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "axis_centered_shift_k"):
        return backend.ops.numpy.axis_centered_shift_k(x, k=k, axis=axis, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    centered = backend.ops.numpy.subtract(x, backend.ops.numpy.mean(x, axis=axis, keepdims=True))
    return backend.ops.numpy.roll(centered, k, axis=axis)''',
    ),
    dict(
        name="axis_cumsum_shifted_k", module="numpy", signature="x, k=1, axis=-1, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Cumulative sum of `roll(x, k, axis=axis)` along `axis`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    k: Shift offset before cumsum.\n    axis: Target axis.\n    dtype: Optional output dtype.\n\nReturns:\n    Cumulative sum tensor.",
        ref="np.cumsum(np.roll(x, 1, axis=-1), axis=-1).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: cumsum(roll(x, k, axis=axis), axis=axis).",
        code='''def _axis_cumsum_shifted_k(x, k=1, axis=-1, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "axis_cumsum_shifted_k"):
        return backend.ops.numpy.axis_cumsum_shifted_k(x, k=k, axis=axis, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    return backend.ops.cast(backend.ops.numpy.cumsum(backend.ops.numpy.roll(x, k, axis=axis), axis=axis), out_dtype)''',
    ),
    dict(
        name="axis_cumsum_diff_k", module="numpy", signature="x, k=1, axis=-1, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Circular windowed sum difference `cumsum(x) - roll(cumsum(x), k, axis=axis)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    k: Window offset.\n    axis: Target axis.\n    dtype: Optional output dtype.\n\nReturns:\n    Output tensor.",
        ref="(lambda cs: (cs - np.roll(cs, 1, axis=-1)).astype(x.dtype))(np.cumsum(x, axis=-1))",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: cs = cumsum(x, axis=axis); subtract(cs, roll(cs, k, axis=axis)).",
        code='''def _axis_cumsum_diff_k(x, k=1, axis=-1, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "axis_cumsum_diff_k"):
        return backend.ops.numpy.axis_cumsum_diff_k(x, k=k, axis=axis, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    cs = backend.ops.cast(backend.ops.numpy.cumsum(x, axis=axis), out_dtype)
    return backend.ops.numpy.subtract(cs, backend.ops.numpy.roll(cs, k, axis=axis))''',
    ),
    dict(
        name="circular_ratio_shift_k", module="numpy", signature="x, k=1, axis=-1, dtype=None", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Circular lag ratio `x / roll(x, k, axis=axis)` for positive `x`.\n\n"
                  "Arguments:\n    x: Positive input tensor.\n    k: Lag offset.\n    axis: Axis to shift.\n    dtype: Optional float output dtype.\n\nReturns:\n    Ratio tensor.",
        ref="(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)) / np.roll(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)), 1, axis=-1)).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Composition: divide(x, roll(x, k, axis=axis)).",
        code='''def _circular_ratio_shift_k(x, k=1, axis=-1, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "circular_ratio_shift_k"):
        return backend.ops.numpy.circular_ratio_shift_k(x, k=k, axis=axis, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    return backend.ops.numpy.divide(x, backend.ops.numpy.roll(x, k, axis=axis))''',
    ),

    # =========================================================================
    # FAMILY E: data_format image utilities (18 tasks)
    # =========================================================================
    dict(
        name="img_channel_sum_df", module="numpy", signature='images, data_format="channels_last", keepdims=False, dtype=None', arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Sum across the channel axis respecting `data_format`.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `'channels_last'` or `'channels_first'`.\n    keepdims: Whether to keep the channel axis.\n    dtype: Optional output dtype.\n\nReturns:\n    Channel-summed tensor.",
        ref="np.sum(x, axis=-1, keepdims=False).astype(x.dtype)",
        spec="- Dtype: defaults to images.dtype when dtype is None.\n"
             "- Layout: c_axis = -1 for channels_last else (-3 if rank >= 3 else 0).",
        code='''def _img_channel_sum_df(images, data_format="channels_last", keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "img_channel_sum_df"):
        return backend.ops.numpy.img_channel_sum_df(images, data_format=data_format, keepdims=keepdims, dtype=dtype)
    images = backend.ops.convert_to_tensor(images)
    out_dtype = images.dtype if dtype is None else dtype
    images = backend.ops.cast(images, out_dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(backend.ops.shape(images)) >= 3 else 0)
    return backend.ops.cast(backend.ops.numpy.sum(images, axis=c_axis, keepdims=keepdims), out_dtype)''',
    ),
    dict(
        name="img_channel_rms_df", module="numpy", signature='images, data_format="channels_last", keepdims=False, dtype=None', arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Root-mean-square across the channel axis respecting `data_format`.\n\n"
                  "Arguments:\n    images: Positive input image tensor.\n    data_format: `'channels_last'` or `'channels_first'`.\n    keepdims: Whether to keep the channel axis.\n    dtype: Optional float output dtype.\n\nReturns:\n    Channel RMS tensor.",
        ref="np.sqrt(np.mean(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)) ** 2, axis=-1, keepdims=False)).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(images.dtype) when dtype is None.\n"
             "- Layout: c_axis = -1 for channels_last else (-3 if rank >= 3 else 0).",
        code='''def _img_channel_rms_df(images, data_format="channels_last", keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "img_channel_rms_df"):
        return backend.ops.numpy.img_channel_rms_df(images, data_format=data_format, keepdims=keepdims, dtype=dtype)
    images = backend.ops.convert_to_tensor(images)
    out_dtype = dtypes.promote_to_float_dtype(images.dtype) if dtype is None else dtype
    images = backend.ops.cast(images, out_dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(backend.ops.shape(images)) >= 3 else 0)
    return backend.ops.numpy.sqrt(backend.ops.numpy.mean(backend.ops.numpy.square(images), axis=c_axis, keepdims=keepdims))''',
    ),
    dict(
        name="img_channel_center_df", module="numpy", signature='images, data_format="channels_last", dtype=None', arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Subtract the per-pixel channel mean respecting `data_format`.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `'channels_last'` or `'channels_first'`.\n    dtype: Optional float output dtype.\n\nReturns:\n    Channel-centered tensor.",
        ref="(lambda xf: (xf - np.mean(xf, axis=-1, keepdims=True)).astype(xf.dtype))(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)))",
        spec="- Dtype: promote_to_float_dtype(images.dtype) when dtype is None.\n"
             "- Layout: subtracts mean(images, axis=c_axis, keepdims=True).",
        code='''def _img_channel_center_df(images, data_format="channels_last", dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "img_channel_center_df"):
        return backend.ops.numpy.img_channel_center_df(images, data_format=data_format, dtype=dtype)
    images = backend.ops.convert_to_tensor(images)
    out_dtype = dtypes.promote_to_float_dtype(images.dtype) if dtype is None else dtype
    images = backend.ops.cast(images, out_dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(backend.ops.shape(images)) >= 3 else 0)
    return backend.ops.numpy.subtract(images, backend.ops.numpy.mean(images, axis=c_axis, keepdims=True))''',
    ),
    dict(
        name="img_channel_mad_df", module="numpy", signature='images, data_format="channels_last", keepdims=False, dtype=None', arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Mean absolute deviation across channels respecting `data_format`.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `'channels_last'` or `'channels_first'`.\n    keepdims: Whether to keep the channel axis.\n    dtype: Optional float output dtype.\n\nReturns:\n    Reduced tensor.",
        ref="(lambda xf: np.mean(np.abs(xf - np.mean(xf, axis=-1, keepdims=True)), axis=-1, keepdims=False).astype(xf.dtype))(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)))",
        spec="- Dtype: promote_to_float_dtype(images.dtype) when dtype is None.\n"
             "- Layout: mean(abs(images - mean(images, axis=c_axis, keepdims=True)), axis=c_axis, keepdims=keepdims).",
        code='''def _img_channel_mad_df(images, data_format="channels_last", keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "img_channel_mad_df"):
        return backend.ops.numpy.img_channel_mad_df(images, data_format=data_format, keepdims=keepdims, dtype=dtype)
    images = backend.ops.convert_to_tensor(images)
    out_dtype = dtypes.promote_to_float_dtype(images.dtype) if dtype is None else dtype
    images = backend.ops.cast(images, out_dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(backend.ops.shape(images)) >= 3 else 0)
    mu = backend.ops.numpy.mean(images, axis=c_axis, keepdims=True)
    return backend.ops.numpy.mean(backend.ops.numpy.abs(backend.ops.numpy.subtract(images, mu)), axis=c_axis, keepdims=keepdims)''',
    ),
    dict(
        name="img_channel_var_ddof_df", module="numpy", signature='images, data_format="channels_last", ddof=0, keepdims=False, dtype=None', arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Variance across the channel axis with `ddof` respecting `data_format`.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `'channels_last'` or `'channels_first'`.\n    ddof: Delta degrees of freedom.\n    keepdims: Whether to keep the channel axis.\n    dtype: Optional float output dtype.\n\nReturns:\n    Channel variance tensor.",
        ref="np.var(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)), axis=-1, ddof=0, keepdims=False).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(images.dtype) when dtype is None.\n"
             "- Layout: computes centered sum of squares divided by maximum(count - ddof, 1) along c_axis.",
        code='''def _img_channel_var_ddof_df(images, data_format="channels_last", ddof=0, keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "img_channel_var_ddof_df"):
        return backend.ops.numpy.img_channel_var_ddof_df(images, data_format=data_format, ddof=ddof, keepdims=keepdims, dtype=dtype)
    images = backend.ops.convert_to_tensor(images)
    out_dtype = dtypes.promote_to_float_dtype(images.dtype) if dtype is None else dtype
    images = backend.ops.cast(images, out_dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(backend.ops.shape(images)) >= 3 else 0)
    mu = backend.ops.numpy.mean(images, axis=c_axis, keepdims=True)
    ss = backend.ops.numpy.sum(backend.ops.numpy.square(backend.ops.numpy.subtract(images, mu)), axis=c_axis, keepdims=keepdims)
    count = backend.ops.numpy.sum(backend.ops.numpy.ones_like(images), axis=c_axis, keepdims=keepdims)
    denom = backend.ops.numpy.maximum(
        backend.ops.numpy.subtract(count, backend.ops.cast(ddof, out_dtype)),
        backend.ops.cast(1.0, out_dtype),
    )
    return backend.ops.numpy.divide(ss, denom)''',
    ),
    dict(
        name="img_channel_l1_mean_df", module="numpy", signature='images, data_format="channels_last", keepdims=False, dtype=None', arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Mean absolute channel magnitude respecting `data_format`.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `'channels_last'` or `'channels_first'`.\n    keepdims: Whether to keep the channel axis.\n    dtype: Optional float output dtype.\n\nReturns:\n    Reduced tensor.",
        ref="np.mean(np.abs(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))), axis=-1, keepdims=False).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(images.dtype) when dtype is None.\n"
             "- Layout: mean(abs(images), axis=c_axis, keepdims=keepdims).",
        code='''def _img_channel_l1_mean_df(images, data_format="channels_last", keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "img_channel_l1_mean_df"):
        return backend.ops.numpy.img_channel_l1_mean_df(images, data_format=data_format, keepdims=keepdims, dtype=dtype)
    images = backend.ops.convert_to_tensor(images)
    out_dtype = dtypes.promote_to_float_dtype(images.dtype) if dtype is None else dtype
    images = backend.ops.cast(images, out_dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(backend.ops.shape(images)) >= 3 else 0)
    return backend.ops.numpy.mean(backend.ops.numpy.abs(images), axis=c_axis, keepdims=keepdims)''',
    ),
    dict(
        name="img_channel_energy_share_df", module="numpy", signature='images, data_format="channels_last", dtype=None', arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Per-channel squared energy share `x^2 / sum(x^2, axis=c_axis, keepdims=True)`.\n\n"
                  "Arguments:\n    images: Positive input image tensor.\n    data_format: `'channels_last'` or `'channels_first'`.\n    dtype: Optional float output dtype.\n\nReturns:\n    Normalized energy tensor.",
        ref="(lambda xf: (xf * xf / np.sum(xf * xf, axis=-1, keepdims=True)).astype(xf.dtype))(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)))",
        spec="- Dtype: promote_to_float_dtype(images.dtype) when dtype is None.\n"
             "- Layout: divides square(images) by sum(square(images), axis=c_axis, keepdims=True).",
        code='''def _img_channel_energy_share_df(images, data_format="channels_last", dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "img_channel_energy_share_df"):
        return backend.ops.numpy.img_channel_energy_share_df(images, data_format=data_format, dtype=dtype)
    images = backend.ops.convert_to_tensor(images)
    out_dtype = dtypes.promote_to_float_dtype(images.dtype) if dtype is None else dtype
    images = backend.ops.cast(images, out_dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(backend.ops.shape(images)) >= 3 else 0)
    sq = backend.ops.numpy.square(images)
    return backend.ops.numpy.divide(sq, backend.ops.numpy.sum(sq, axis=c_axis, keepdims=True))''',
    ),
    dict(
        name="img_channel_shift_diff_df", module="numpy", signature='images, k=1, data_format="channels_last", dtype=None', arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Circular difference across channels `images - roll(images, k, axis=c_axis)`.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    k: Channel shift offset.\n    data_format: `'channels_last'` or `'channels_first'`.\n    dtype: Optional output dtype.\n\nReturns:\n    Channel-difference tensor.",
        ref="(x - np.roll(x, 1, axis=-1)).astype(x.dtype)",
        spec="- Dtype: defaults to images.dtype when dtype is None.\n"
             "- Layout: rolls along c_axis = -1 (channels_last) or -3/0 (channels_first).",
        code='''def _img_channel_shift_diff_df(images, k=1, data_format="channels_last", dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "img_channel_shift_diff_df"):
        return backend.ops.numpy.img_channel_shift_diff_df(images, k=k, data_format=data_format, dtype=dtype)
    images = backend.ops.convert_to_tensor(images)
    out_dtype = images.dtype if dtype is None else dtype
    images = backend.ops.cast(images, out_dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(backend.ops.shape(images)) >= 3 else 0)
    return backend.ops.numpy.subtract(images, backend.ops.numpy.roll(images, k, axis=c_axis))''',
    ),
    dict(
        name="img_channel_shift_avg_df", module="numpy", signature='images, k=1, data_format="channels_last", dtype=None', arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Average with circularly shifted channel `0.5 * (images + roll(images, k, axis=c_axis))`.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    k: Channel shift offset.\n    data_format: `'channels_last'` or `'channels_first'`.\n    dtype: Optional float output dtype.\n\nReturns:\n    Channel-blended tensor.",
        ref="(0.5 * (x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)) + np.roll(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)), 1, axis=-1))).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(images.dtype) when dtype is None.\n"
             "- Layout: blends images with roll(images, k, axis=c_axis).",
        code='''def _img_channel_shift_avg_df(images, k=1, data_format="channels_last", dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "img_channel_shift_avg_df"):
        return backend.ops.numpy.img_channel_shift_avg_df(images, k=k, data_format=data_format, dtype=dtype)
    images = backend.ops.convert_to_tensor(images)
    out_dtype = dtypes.promote_to_float_dtype(images.dtype) if dtype is None else dtype
    images = backend.ops.cast(images, out_dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(backend.ops.shape(images)) >= 3 else 0)
    return backend.ops.numpy.multiply(
        backend.ops.cast(0.5, out_dtype),
        backend.ops.numpy.add(images, backend.ops.numpy.roll(images, k, axis=c_axis)),
    )''',
    ),
    dict(
        name="img_channel_pair_mse_df", module="numpy", signature='images, target, data_format="channels_last", keepdims=False, dtype=None', arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Per-pixel mean squared error across the channel axis respecting `data_format`.\n\n"
                  "Arguments:\n    images: First image tensor.\n    target: Reference image tensor.\n    data_format: `'channels_last'` or `'channels_first'`.\n    keepdims: Whether to keep the channel axis.\n    dtype: Optional float output dtype.\n\nReturns:\n    Channel MSE map.",
        ref="(lambda d: np.mean(d * d, axis=-1, keepdims=False).astype(d.dtype))(x.astype((np.result_type(x, y) if np.issubdtype(np.result_type(x, y), np.floating) else np.float32)) - y.astype((np.result_type(x, y) if np.issubdtype(np.result_type(x, y), np.floating) else np.float32)))",
        spec="- Dtype: promote_to_float_dtype(result_type(images, target)) when dtype is None.\n"
             "- Layout: mean(square(images - target), axis=c_axis, keepdims=keepdims).",
        code='''def _img_channel_pair_mse_df(images, target, data_format="channels_last", keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "img_channel_pair_mse_df"):
        return backend.ops.numpy.img_channel_pair_mse_df(images, target, data_format=data_format, keepdims=keepdims, dtype=dtype)
    images = backend.ops.convert_to_tensor(images)
    target = backend.ops.convert_to_tensor(target)
    out_dtype = dtypes.promote_to_float_dtype(dtypes.result_type(images.dtype, target.dtype)) if dtype is None else dtype
    images = backend.ops.cast(images, out_dtype)
    target = backend.ops.cast(target, out_dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(backend.ops.shape(images)) >= 3 else 0)
    return backend.ops.numpy.mean(
        backend.ops.numpy.square(backend.ops.numpy.subtract(images, target)),
        axis=c_axis,
        keepdims=keepdims,
    )''',
    ),
    dict(
        name="img_channel_pair_mae_df", module="numpy", signature='images, target, data_format="channels_last", keepdims=False, dtype=None', arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Per-pixel mean absolute error across the channel axis respecting `data_format`.\n\n"
                  "Arguments:\n    images: First image tensor.\n    target: Reference image tensor.\n    data_format: `'channels_last'` or `'channels_first'`.\n    keepdims: Whether to keep the channel axis.\n    dtype: Optional float output dtype.\n\nReturns:\n    Channel MAE map.",
        ref="(lambda d: np.mean(np.abs(d), axis=-1, keepdims=False).astype(d.dtype))(x.astype((np.result_type(x, y) if np.issubdtype(np.result_type(x, y), np.floating) else np.float32)) - y.astype((np.result_type(x, y) if np.issubdtype(np.result_type(x, y), np.floating) else np.float32)))",
        spec="- Dtype: promote_to_float_dtype(result_type(images, target)) when dtype is None.\n"
             "- Layout: mean(abs(images - target), axis=c_axis, keepdims=keepdims).",
        code='''def _img_channel_pair_mae_df(images, target, data_format="channels_last", keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "img_channel_pair_mae_df"):
        return backend.ops.numpy.img_channel_pair_mae_df(images, target, data_format=data_format, keepdims=keepdims, dtype=dtype)
    images = backend.ops.convert_to_tensor(images)
    target = backend.ops.convert_to_tensor(target)
    out_dtype = dtypes.promote_to_float_dtype(dtypes.result_type(images.dtype, target.dtype)) if dtype is None else dtype
    images = backend.ops.cast(images, out_dtype)
    target = backend.ops.cast(target, out_dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(backend.ops.shape(images)) >= 3 else 0)
    return backend.ops.numpy.mean(
        backend.ops.numpy.abs(backend.ops.numpy.subtract(images, target)),
        axis=c_axis,
        keepdims=keepdims,
    )''',
    ),
    dict(
        name="img_channel_dot_df", module="numpy", signature='images, target, data_format="channels_last", keepdims=False, dtype=None', arity=2, domain="any",
        differentiable=True, float_output=False,
        docstring="Per-pixel channel inner product `sum(images * target, axis=c_axis, keepdims=keepdims)`.\n\n"
                  "Arguments:\n    images: First image tensor.\n    target: Second image tensor.\n    data_format: `'channels_last'` or `'channels_first'`.\n    keepdims: Whether to keep the channel axis.\n    dtype: Optional output dtype.\n\nReturns:\n    Inner-product map.",
        ref="np.sum(x * y, axis=-1, keepdims=False).astype(np.result_type(x, y))",
        spec="- Dtype: result_type(images, target) when dtype is None.\n"
             "- Layout: sum(multiply(images, target), axis=c_axis, keepdims=keepdims).",
        code='''def _img_channel_dot_df(images, target, data_format="channels_last", keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "img_channel_dot_df"):
        return backend.ops.numpy.img_channel_dot_df(images, target, data_format=data_format, keepdims=keepdims, dtype=dtype)
    images = backend.ops.convert_to_tensor(images)
    target = backend.ops.convert_to_tensor(target)
    out_dtype = dtypes.result_type(images.dtype, target.dtype) if dtype is None else dtype
    images = backend.ops.cast(images, out_dtype)
    target = backend.ops.cast(target, out_dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(backend.ops.shape(images)) >= 3 else 0)
    return backend.ops.cast(backend.ops.numpy.sum(backend.ops.numpy.multiply(images, target), axis=c_axis, keepdims=keepdims), out_dtype)''',
    ),
    dict(
        name="img_channel_scale_bias_df", module="numpy", signature='images, scale=1.5, bias=0.25, data_format="channels_last", dtype=None', arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Center each pixel across channels, scale by `scale`, and add `bias`.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    scale: Contrast multiplier.\n    bias: Additive bias.\n    data_format: `'channels_last'` or `'channels_first'`.\n    dtype: Optional float output dtype.\n\nReturns:\n    Adjusted image tensor.",
        ref="(lambda xf: (1.5 * (xf - np.mean(xf, axis=-1, keepdims=True)) + 0.25).astype(xf.dtype))(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)))",
        spec="- Dtype: promote_to_float_dtype(images.dtype) when dtype is None.\n"
             "- Layout: scale * (images - mean(images, axis=c_axis, keepdims=True)) + bias.",
        code='''def _img_channel_scale_bias_df(images, scale=1.5, bias=0.25, data_format="channels_last", dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "img_channel_scale_bias_df"):
        return backend.ops.numpy.img_channel_scale_bias_df(images, scale=scale, bias=bias, data_format=data_format, dtype=dtype)
    images = backend.ops.convert_to_tensor(images)
    out_dtype = dtypes.promote_to_float_dtype(images.dtype) if dtype is None else dtype
    images = backend.ops.cast(images, out_dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(backend.ops.shape(images)) >= 3 else 0)
    centered = backend.ops.numpy.subtract(images, backend.ops.numpy.mean(images, axis=c_axis, keepdims=True))
    return backend.ops.numpy.add(
        backend.ops.numpy.multiply(backend.ops.cast(scale, out_dtype), centered),
        backend.ops.cast(bias, out_dtype),
    )''',
    ),
    dict(
        name="img_channel_blend_mean_df", module="numpy", signature='images, alpha=0.5, data_format="channels_last", dtype=None', arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Interpolate between `images` and its per-pixel channel mean with weight `alpha`.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    alpha: Blend weight on original tensor.\n    data_format: `'channels_last'` or `'channels_first'`.\n    dtype: Optional float output dtype.\n\nReturns:\n    Blended image tensor.",
        ref="(lambda xf: (0.5 * xf + 0.5 * np.mean(xf, axis=-1, keepdims=True)).astype(xf.dtype))(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)))",
        spec="- Dtype: promote_to_float_dtype(images.dtype) when dtype is None.\n"
             "- Layout: alpha * images + (1 - alpha) * mean(images, axis=c_axis, keepdims=True).",
        code='''def _img_channel_blend_mean_df(images, alpha=0.5, data_format="channels_last", dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "img_channel_blend_mean_df"):
        return backend.ops.numpy.img_channel_blend_mean_df(images, alpha=alpha, data_format=data_format, dtype=dtype)
    images = backend.ops.convert_to_tensor(images)
    out_dtype = dtypes.promote_to_float_dtype(images.dtype) if dtype is None else dtype
    images = backend.ops.cast(images, out_dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(backend.ops.shape(images)) >= 3 else 0)
    mu = backend.ops.numpy.mean(images, axis=c_axis, keepdims=True)
    return backend.ops.numpy.add(
        backend.ops.numpy.multiply(backend.ops.cast(alpha, out_dtype), images),
        backend.ops.numpy.multiply(backend.ops.cast(1.0 - alpha, out_dtype), mu),
    )''',
    ),
    dict(
        name="img_channel_cumsum_df", module="numpy", signature='images, data_format="channels_last", dtype=None', arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Cumulative sum along the channel axis respecting `data_format`.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `'channels_last'` or `'channels_first'`.\n    dtype: Optional output dtype.\n\nReturns:\n    Cumulative channel-sum tensor.",
        ref="np.cumsum(x, axis=-1).astype(x.dtype)",
        spec="- Dtype: defaults to images.dtype when dtype is None.\n"
             "- Layout: cumsum(images, axis=c_axis).",
        code='''def _img_channel_cumsum_df(images, data_format="channels_last", dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "img_channel_cumsum_df"):
        return backend.ops.numpy.img_channel_cumsum_df(images, data_format=data_format, dtype=dtype)
    images = backend.ops.convert_to_tensor(images)
    out_dtype = images.dtype if dtype is None else dtype
    images = backend.ops.cast(images, out_dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(backend.ops.shape(images)) >= 3 else 0)
    return backend.ops.cast(backend.ops.numpy.cumsum(images, axis=c_axis), out_dtype)''',
    ),
    dict(
        name="img_channel_harmonic_df", module="numpy", signature='images, data_format="channels_last", keepdims=False, dtype=None', arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Harmonic mean across the channel axis for positive images respecting `data_format`.\n\n"
                  "Arguments:\n    images: Positive input image tensor.\n    data_format: `'channels_last'` or `'channels_first'`.\n    keepdims: Whether to keep the channel axis.\n    dtype: Optional float output dtype.\n\nReturns:\n    Harmonic mean map.",
        ref="(1.0 / np.mean(1.0 / x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)), axis=-1, keepdims=False)).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(images.dtype) when dtype is None.\n"
             "- Layout: 1 / mean(1 / images, axis=c_axis, keepdims=keepdims).",
        code='''def _img_channel_harmonic_df(images, data_format="channels_last", keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "img_channel_harmonic_df"):
        return backend.ops.numpy.img_channel_harmonic_df(images, data_format=data_format, keepdims=keepdims, dtype=dtype)
    images = backend.ops.convert_to_tensor(images)
    out_dtype = dtypes.promote_to_float_dtype(images.dtype) if dtype is None else dtype
    images = backend.ops.cast(images, out_dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(backend.ops.shape(images)) >= 3 else 0)
    one = backend.ops.cast(1.0, out_dtype)
    return backend.ops.numpy.divide(
        one,
        backend.ops.numpy.mean(backend.ops.numpy.divide(one, images), axis=c_axis, keepdims=keepdims),
    )''',
    ),
    dict(
        name="img_channel_geom_mean_df", module="numpy", signature='images, data_format="channels_last", keepdims=False, dtype=None', arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Geometric mean across the channel axis for positive images respecting `data_format`.\n\n"
                  "Arguments:\n    images: Positive input image tensor.\n    data_format: `'channels_last'` or `'channels_first'`.\n    keepdims: Whether to keep the channel axis.\n    dtype: Optional float output dtype.\n\nReturns:\n    Geometric mean map.",
        ref="np.exp(np.mean(np.log(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))), axis=-1, keepdims=False)).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(images.dtype) when dtype is None.\n"
             "- Layout: exp(mean(log(images), axis=c_axis, keepdims=keepdims)).",
        code='''def _img_channel_geom_mean_df(images, data_format="channels_last", keepdims=False, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "img_channel_geom_mean_df"):
        return backend.ops.numpy.img_channel_geom_mean_df(images, data_format=data_format, keepdims=keepdims, dtype=dtype)
    images = backend.ops.convert_to_tensor(images)
    out_dtype = dtypes.promote_to_float_dtype(images.dtype) if dtype is None else dtype
    images = backend.ops.cast(images, out_dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(backend.ops.shape(images)) >= 3 else 0)
    return backend.ops.numpy.exp(backend.ops.numpy.mean(backend.ops.numpy.log(images), axis=c_axis, keepdims=keepdims))''',
    ),
    dict(
        name="img_channel_ratio_mean_df", module="numpy", signature='images, data_format="channels_last", dtype=None', arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Divide each channel by the per-pixel channel mean respecting `data_format`.\n\n"
                  "Arguments:\n    images: Positive input image tensor.\n    data_format: `'channels_last'` or `'channels_first'`.\n    dtype: Optional float output dtype.\n\nReturns:\n    Mean-normalized image tensor.",
        ref="(lambda xf: (xf / np.mean(xf, axis=-1, keepdims=True)).astype(xf.dtype))(x.astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)))",
        spec="- Dtype: promote_to_float_dtype(images.dtype) when dtype is None.\n"
             "- Layout: divide(images, mean(images, axis=c_axis, keepdims=True)).",
        code='''def _img_channel_ratio_mean_df(images, data_format="channels_last", dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "img_channel_ratio_mean_df"):
        return backend.ops.numpy.img_channel_ratio_mean_df(images, data_format=data_format, dtype=dtype)
    images = backend.ops.convert_to_tensor(images)
    out_dtype = dtypes.promote_to_float_dtype(images.dtype) if dtype is None else dtype
    images = backend.ops.cast(images, out_dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(backend.ops.shape(images)) >= 3 else 0)
    return backend.ops.numpy.divide(images, backend.ops.numpy.mean(images, axis=c_axis, keepdims=True))''',
    ),
]
