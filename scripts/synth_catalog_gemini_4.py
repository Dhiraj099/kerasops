"""Curated synthetic Keras 3 backend-agnostic op catalog — Batch 2, Part 1 (50 tasks).

Targets eval gaps:
  - Family A: Array creation from integer sizes with `dtype` keyword arg (25 tasks;
    no tri, window functions, or log/geom spacing)
  - Family B: Integer-safe arithmetic preserving dtype (25 tasks; no gcd/lcm)
"""

TASKS = [
    # =========================================================================
    # FAMILY A: Array Creation from Integer Sizes with dtype kwarg (25 tasks)
    # =========================================================================
    dict(
        name="arange_like_last", module="numpy", signature="x, start=0, step=1, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create a 1D index range `[start, start + step, ...]` with length matching `shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    start: Starting value.\n    step: Step increment.\n    dtype: Optional output dtype.\n\nReturns:\n    1D tensor of length `shape(x)[-1]`.",
        ref="np.arange(0, x.shape[-1], 1, dtype=x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None; otherwise casts via dtype.\n"
             "- Shapes: reads trailing size n = backend.ops.shape(x)[-1] and builds arange(0, n) * step + start.",
        code='''def _arange_like_last(x, start=0, step=1, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "arange_like_last"):
        return backend.ops.numpy.arange_like_last(x, start=start, step=step, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype=out_dtype)
    return backend.ops.numpy.add(
        backend.ops.numpy.multiply(idx, backend.ops.cast(step, out_dtype)),
        backend.ops.cast(start, out_dtype),
    )''',
    ),
    dict(
        name="unit_grid_like_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Create a uniform 1D grid in `[0, 1]` of length `n = shape(x)[-1]` (`arange(n) / max(n - 1, 1)`).\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional float output dtype.\n\nReturns:\n    1D grid tensor.",
        ref="(np.arange(x.shape[-1], dtype=np.result_type(x, np.float32)) / max(x.shape[-1] - 1, 1)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Shapes: reads n = backend.ops.shape(x)[-1] and guards n == 1 via maximum(n - 1, 1).",
        code='''def _unit_grid_like_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "unit_grid_like_last"):
        return backend.ops.numpy.unit_grid_like_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype=out_dtype)
    denom = backend.ops.numpy.maximum(backend.ops.cast(n - 1, out_dtype), backend.ops.cast(1.0, out_dtype))
    return backend.ops.numpy.divide(idx, denom)''',
    ),
    dict(
        name="centered_grid_like_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Create a symmetric 1D grid in `[-1, 1]` of length `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional float output dtype.\n\nReturns:\n    1D grid tensor in [-1, 1].",
        ref="(2.0 * np.arange(x.shape[-1], dtype=np.result_type(x, np.float32)) / max(x.shape[-1] - 1, 1) - 1.0).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Shapes: reads n = backend.ops.shape(x)[-1], scales [0, 1] grid to [-1, 1].",
        code='''def _centered_grid_like_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "centered_grid_like_last"):
        return backend.ops.numpy.centered_grid_like_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype=out_dtype)
    denom = backend.ops.numpy.maximum(backend.ops.cast(n - 1, out_dtype), backend.ops.cast(1.0, out_dtype))
    unit = backend.ops.numpy.divide(idx, denom)
    return backend.ops.numpy.subtract(
        backend.ops.numpy.multiply(backend.ops.cast(2.0, out_dtype), unit),
        backend.ops.cast(1.0, out_dtype),
    )''',
    ),
    dict(
        name="eye_from_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create an `(n, n)` identity matrix where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    2D identity matrix `(n, n)`.",
        ref="np.eye(x.shape[-1], dtype=x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Shapes: builds identity via equal(arange(n)[:, None], arange(n)[None, :]) cast to out_dtype.",
        code='''def _eye_from_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "eye_from_last"):
        return backend.ops.numpy.eye_from_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype="int32")
    mask = backend.ops.numpy.equal(
        backend.ops.numpy.expand_dims(idx, axis=1),
        backend.ops.numpy.expand_dims(idx, axis=0),
    )
    return backend.ops.cast(mask, out_dtype)''',
    ),
    dict(
        name="anti_eye_from_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create an `(n, n)` anti-diagonal identity matrix where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    2D anti-identity matrix `(n, n)`.",
        ref="np.fliplr(np.eye(x.shape[-1], dtype=x.dtype))",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Shapes: builds (i + j == n - 1) over arange(n) and casts to out_dtype.",
        code='''def _anti_eye_from_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "anti_eye_from_last"):
        return backend.ops.numpy.anti_eye_from_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype="int32")
    s = backend.ops.numpy.add(
        backend.ops.numpy.expand_dims(idx, axis=1),
        backend.ops.numpy.expand_dims(idx, axis=0),
    )
    return backend.ops.cast(backend.ops.numpy.equal(s, backend.ops.cast(n - 1, "int32")), out_dtype)''',
    ),
    dict(
        name="strict_upper_mask_last", module="numpy", signature="x, k=1, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create an `(n, n)` upper-triangular mask `(j - i >= k)` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    k: Diagonal offset.\n    dtype: Optional output dtype.\n\nReturns:\n    2D mask tensor `(n, n)`.",
        ref="(np.arange(x.shape[-1])[None, :] - np.arange(x.shape[-1])[:, None] >= 1).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Shapes: uses outer index difference j - i >= k over arange(n) and casts to out_dtype.",
        code='''def _strict_upper_mask_last(x, k=1, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "strict_upper_mask_last"):
        return backend.ops.numpy.strict_upper_mask_last(x, k=k, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype="int32")
    diff = backend.ops.numpy.subtract(
        backend.ops.numpy.expand_dims(idx, axis=0),
        backend.ops.numpy.expand_dims(idx, axis=1),
    )
    return backend.ops.cast(backend.ops.numpy.greater_equal(diff, backend.ops.cast(k, "int32")), out_dtype)''',
    ),
    dict(
        name="band_mask_from_last", module="numpy", signature="x, width=1, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create an `(n, n)` banded matrix mask `(|i - j| <= width)` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    width: Half-bandwidth.\n    dtype: Optional output dtype.\n\nReturns:\n    2D band mask `(n, n)`.",
        ref="(np.abs(np.arange(x.shape[-1])[:, None] - np.arange(x.shape[-1])[None, :]) <= 1).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Shapes: compares abs(i - j) <= width over arange(n) and casts to out_dtype.",
        code='''def _band_mask_from_last(x, width=1, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "band_mask_from_last"):
        return backend.ops.numpy.band_mask_from_last(x, width=width, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype="int32")
    dist = backend.ops.numpy.abs(
        backend.ops.numpy.subtract(
            backend.ops.numpy.expand_dims(idx, axis=1),
            backend.ops.numpy.expand_dims(idx, axis=0),
        )
    )
    return backend.ops.cast(backend.ops.numpy.less_equal(dist, backend.ops.cast(width, "int32")), out_dtype)''',
    ),
    dict(
        name="off_diag_mask_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create an `(n, n)` off-diagonal mask (`1` where `i != j`, `0` on diagonal) where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    2D off-diagonal mask `(n, n)`.",
        ref="(np.arange(x.shape[-1])[:, None] != np.arange(x.shape[-1])[None, :]).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Shapes: not_equal(i, j) over arange(n) cast to out_dtype.",
        code='''def _off_diag_mask_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "off_diag_mask_last"):
        return backend.ops.numpy.off_diag_mask_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype="int32")
    mask = backend.ops.numpy.not_equal(
        backend.ops.numpy.expand_dims(idx, axis=1),
        backend.ops.numpy.expand_dims(idx, axis=0),
    )
    return backend.ops.cast(mask, out_dtype)''',
    ),
    dict(
        name="checkerboard_from_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create an `(n, n)` checkerboard pattern `(i + j) % 2` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    2D checkerboard tensor `(n, n)`.",
        ref="((np.arange(x.shape[-1])[:, None] + np.arange(x.shape[-1])[None, :]) % 2).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Shapes: computes mod(i + j, 2) over arange(n) and casts to out_dtype.",
        code='''def _checkerboard_from_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "checkerboard_from_last"):
        return backend.ops.numpy.checkerboard_from_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype="int32")
    s = backend.ops.numpy.add(
        backend.ops.numpy.expand_dims(idx, axis=1),
        backend.ops.numpy.expand_dims(idx, axis=0),
    )
    return backend.ops.cast(backend.ops.numpy.mod(s, backend.ops.cast(2, "int32")), out_dtype)''',
    ),
    dict(
        name="toeplitz_abs_grid", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create an `(n, n)` Toeplitz index-distance matrix `|i - j|` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    2D matrix `(n, n)`.",
        ref="np.abs(np.arange(x.shape[-1])[:, None] - np.arange(x.shape[-1])[None, :]).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Shapes: abs(i - j) over arange(n) cast to out_dtype.",
        code='''def _toeplitz_abs_grid(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "toeplitz_abs_grid"):
        return backend.ops.numpy.toeplitz_abs_grid(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype="int32")
    grid = backend.ops.numpy.abs(
        backend.ops.numpy.subtract(
            backend.ops.numpy.expand_dims(idx, axis=1),
            backend.ops.numpy.expand_dims(idx, axis=0),
        )
    )
    return backend.ops.cast(grid, out_dtype)''',
    ),
    dict(
        name="hankel_sum_grid", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create an `(n, n)` Hankel index-sum matrix `i + j` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    2D matrix `(n, n)`.",
        ref="(np.arange(x.shape[-1])[:, None] + np.arange(x.shape[-1])[None, :]).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Shapes: outer sum i + j over arange(n) cast to out_dtype.",
        code='''def _hankel_sum_grid(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "hankel_sum_grid"):
        return backend.ops.numpy.hankel_sum_grid(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype="int32")
    grid = backend.ops.numpy.add(
        backend.ops.numpy.expand_dims(idx, axis=1),
        backend.ops.numpy.expand_dims(idx, axis=0),
    )
    return backend.ops.cast(grid, out_dtype)''',
    ),
    dict(
        name="hilbert_matrix_like", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Create an `(n, n)` Hilbert matrix `1 / (i + j + 1)` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional float output dtype.\n\nReturns:\n    2D Hilbert matrix `(n, n)`.",
        ref="(1.0 / (np.arange(x.shape[-1])[:, None] + np.arange(x.shape[-1])[None, :] + 1.0)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Shapes: computes 1 / (i + j + 1) over arange(n, dtype=out_dtype).",
        code='''def _hilbert_matrix_like(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "hilbert_matrix_like"):
        return backend.ops.numpy.hilbert_matrix_like(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype=out_dtype)
    one = backend.ops.cast(1.0, out_dtype)
    denom = backend.ops.numpy.add(
        backend.ops.numpy.add(
            backend.ops.numpy.expand_dims(idx, axis=1),
            backend.ops.numpy.expand_dims(idx, axis=0),
        ),
        one,
    )
    return backend.ops.numpy.divide(one, denom)''',
    ),
    dict(
        name="lehmer_matrix_like", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Create an `(n, n)` Lehmer matrix `min(i+1, j+1) / max(i+1, j+1)` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional float output dtype.\n\nReturns:\n    2D Lehmer matrix `(n, n)`.",
        ref="(np.minimum(np.arange(1, x.shape[-1] + 1)[:, None], np.arange(1, x.shape[-1] + 1)[None, :]) / np.maximum(np.arange(1, x.shape[-1] + 1)[:, None], np.arange(1, x.shape[-1] + 1)[None, :])).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Shapes: builds 1..n indices and computes minimum(i, j) / maximum(i, j).",
        code='''def _lehmer_matrix_like(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "lehmer_matrix_like"):
        return backend.ops.numpy.lehmer_matrix_like(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(1, n + 1, dtype=out_dtype)
    row = backend.ops.numpy.expand_dims(idx, axis=1)
    col = backend.ops.numpy.expand_dims(idx, axis=0)
    return backend.ops.numpy.divide(
        backend.ops.numpy.minimum(row, col), backend.ops.numpy.maximum(row, col)
    )''',
    ),
    dict(
        name="minij_matrix_like", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create an `(n, n)` MINIJ matrix `min(i + 1, j + 1)` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    2D matrix `(n, n)`.",
        ref="np.minimum(np.arange(1, x.shape[-1] + 1)[:, None], np.arange(1, x.shape[-1] + 1)[None, :]).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Shapes: minimum(row, col) over 1..n cast to out_dtype.",
        code='''def _minij_matrix_like(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "minij_matrix_like"):
        return backend.ops.numpy.minij_matrix_like(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(1, n + 1, dtype="int32")
    grid = backend.ops.numpy.minimum(
        backend.ops.numpy.expand_dims(idx, axis=1),
        backend.ops.numpy.expand_dims(idx, axis=0),
    )
    return backend.ops.cast(grid, out_dtype)''',
    ),
    dict(
        name="maxij_matrix_like", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create an `(n, n)` MAXIJ matrix `max(i + 1, j + 1)` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    2D matrix `(n, n)`.",
        ref="np.maximum(np.arange(1, x.shape[-1] + 1)[:, None], np.arange(1, x.shape[-1] + 1)[None, :]).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Shapes: maximum(row, col) over 1..n cast to out_dtype.",
        code='''def _maxij_matrix_like(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "maxij_matrix_like"):
        return backend.ops.numpy.maxij_matrix_like(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(1, n + 1, dtype="int32")
    grid = backend.ops.numpy.maximum(
        backend.ops.numpy.expand_dims(idx, axis=1),
        backend.ops.numpy.expand_dims(idx, axis=0),
    )
    return backend.ops.cast(grid, out_dtype)''',
    ),
    dict(
        name="exp_decay_weights_last", module="numpy", signature="x, rate=0.5, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Create 1D exponential decay weights `exp(-rate * i)` for `i = 0..n-1` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    rate: Positive decay rate.\n    dtype: Optional float output dtype.\n\nReturns:\n    1D weight tensor.",
        ref="np.exp(-0.5 * np.arange(x.shape[-1], dtype=np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Shapes: exp(-rate * arange(n, dtype=out_dtype)).",
        code='''def _exp_decay_weights_last(x, rate=0.5, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "exp_decay_weights_last"):
        return backend.ops.numpy.exp_decay_weights_last(x, rate=rate, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype=out_dtype)
    return backend.ops.numpy.exp(backend.ops.numpy.multiply(backend.ops.cast(-rate, out_dtype), idx))''',
    ),
    dict(
        name="harmonic_weights_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Create 1D harmonic weights `1 / (i + 1)` for `i = 0..n-1` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional float output dtype.\n\nReturns:\n    1D weight tensor.",
        ref="(1.0 / np.arange(1, x.shape[-1] + 1, dtype=np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Shapes: 1 / arange(1, n + 1, dtype=out_dtype).",
        code='''def _harmonic_weights_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "harmonic_weights_last"):
        return backend.ops.numpy.harmonic_weights_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    return backend.ops.numpy.divide(
        backend.ops.cast(1.0, out_dtype),
        backend.ops.numpy.arange(1, n + 1, dtype=out_dtype),
    )''',
    ),
    dict(
        name="inverse_sq_weights_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Create 1D inverse-square weights `1 / (i + 1)**2` for `i = 0..n-1` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional float output dtype.\n\nReturns:\n    1D weight tensor.",
        ref="(1.0 / np.square(np.arange(1, x.shape[-1] + 1, dtype=np.result_type(x, np.float32)))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Shapes: 1 / square(arange(1, n + 1, dtype=out_dtype)).",
        code='''def _inverse_sq_weights_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "inverse_sq_weights_last"):
        return backend.ops.numpy.inverse_sq_weights_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    return backend.ops.numpy.divide(
        backend.ops.cast(1.0, out_dtype),
        backend.ops.numpy.square(backend.ops.numpy.arange(1, n + 1, dtype=out_dtype)),
    )''',
    ),
    dict(
        name="alternating_signs_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create 1D alternating sign sequence `[1, -1, 1, -1, ...]` of length `shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    1D tensor of +/-1.",
        ref="(1 - 2 * (np.arange(x.shape[-1]) % 2)).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Shapes: 1 - 2 * mod(arange(n), 2) cast to out_dtype.",
        code='''def _alternating_signs_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "alternating_signs_last"):
        return backend.ops.numpy.alternating_signs_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype="int32")
    parity = backend.ops.numpy.mod(idx, backend.ops.cast(2, "int32"))
    signs = backend.ops.numpy.subtract(
        backend.ops.cast(1, "int32"),
        backend.ops.numpy.multiply(backend.ops.cast(2, "int32"), parity),
    )
    return backend.ops.cast(signs, out_dtype)''',
    ),
    dict(
        name="sin_pos_basis_last", module="numpy", signature="x, freq=1.0, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Create 1D sinusoidal positional basis `sin(2 * pi * freq * i / n)` for `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    freq: Frequency multiplier.\n    dtype: Optional float output dtype.\n\nReturns:\n    1D basis tensor.",
        ref="np.sin(2.0 * np.pi * np.arange(x.shape[-1], dtype=np.result_type(x, np.float32)) / x.shape[-1]).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Shapes: sin(2 * pi * freq * arange(n) / n).",
        code='''def _sin_pos_basis_last(x, freq=1.0, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sin_pos_basis_last"):
        return backend.ops.numpy.sin_pos_basis_last(x, freq=freq, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype=out_dtype)
    angle = backend.ops.numpy.divide(
        backend.ops.numpy.multiply(backend.ops.cast(2.0 * python_math.pi * freq, out_dtype), idx),
        backend.ops.cast(n, out_dtype),
    )
    return backend.ops.numpy.sin(angle)''',
    ),
    dict(
        name="cos_pos_basis_last", module="numpy", signature="x, freq=1.0, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Create 1D cosine positional basis `cos(2 * pi * freq * i / n)` for `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    freq: Frequency multiplier.\n    dtype: Optional float output dtype.\n\nReturns:\n    1D basis tensor.",
        ref="np.cos(2.0 * np.pi * np.arange(x.shape[-1], dtype=np.result_type(x, np.float32)) / x.shape[-1]).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Shapes: cos(2 * pi * freq * arange(n) / n).",
        code='''def _cos_pos_basis_last(x, freq=1.0, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "cos_pos_basis_last"):
        return backend.ops.numpy.cos_pos_basis_last(x, freq=freq, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype=out_dtype)
    angle = backend.ops.numpy.divide(
        backend.ops.numpy.multiply(backend.ops.cast(2.0 * python_math.pi * freq, out_dtype), idx),
        backend.ops.cast(n, out_dtype),
    )
    return backend.ops.numpy.cos(angle)''',
    ),
    dict(
        name="chebyshev_nodes_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Create `n = shape(x)[-1]` Chebyshev nodes of the first kind: `cos((2*i + 1) * pi / (2*n))`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional float output dtype.\n\nReturns:\n    1D tensor of Chebyshev nodes in (-1, 1).",
        ref="np.cos((2.0 * np.arange(x.shape[-1], dtype=np.result_type(x, np.float32)) + 1.0) * np.pi / (2.0 * x.shape[-1])).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Shapes: cos((2 * arange(n) + 1) * pi / (2 * n)).",
        code='''def _chebyshev_nodes_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "chebyshev_nodes_last"):
        return backend.ops.numpy.chebyshev_nodes_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype=out_dtype)
    num = backend.ops.numpy.multiply(
        backend.ops.numpy.add(backend.ops.numpy.multiply(backend.ops.cast(2.0, out_dtype), idx), backend.ops.cast(1.0, out_dtype)),
        backend.ops.cast(python_math.pi, out_dtype),
    )
    return backend.ops.numpy.cos(backend.ops.numpy.divide(num, backend.ops.cast(2 * n, out_dtype)))''',
    ),
    dict(
        name="tridiag_laplacian_1d", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create an `(n, n)` 1D discrete Laplacian matrix (`2` on main diag, `-1` on sub/super diagonals) where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    2D tridiagonal matrix `(n, n)`.",
        ref="(2 * (np.arange(x.shape[-1])[:, None] == np.arange(x.shape[-1])[None, :]) - (np.abs(np.arange(x.shape[-1])[:, None] - np.arange(x.shape[-1])[None, :]) == 1)).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Shapes: 2 * (dist == 0) - (dist == 1) where dist = abs(i - j), cast to out_dtype.",
        code='''def _tridiag_laplacian_1d(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "tridiag_laplacian_1d"):
        return backend.ops.numpy.tridiag_laplacian_1d(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype="int32")
    dist = backend.ops.numpy.abs(
        backend.ops.numpy.subtract(
            backend.ops.numpy.expand_dims(idx, axis=1),
            backend.ops.numpy.expand_dims(idx, axis=0),
        )
    )
    main = backend.ops.numpy.multiply(backend.ops.cast(2, "int32"), backend.ops.cast(backend.ops.numpy.equal(dist, 0), "int32"))
    off = backend.ops.cast(backend.ops.numpy.equal(dist, 1), "int32")
    return backend.ops.cast(backend.ops.numpy.subtract(main, off), out_dtype)''',
    ),
    dict(
        name="exchange_shift_matrix", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create an `(n, n)` cyclic shift-up matrix (`1` where `j == (i + 1) % n`) where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    2D permutation matrix `(n, n)`.",
        ref="(np.arange(x.shape[-1])[None, :] == ((np.arange(x.shape[-1])[:, None] + 1) % x.shape[-1])).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Shapes: compares col == mod(row + 1, n) over arange(n) and casts to out_dtype.",
        code='''def _exchange_shift_matrix(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "exchange_shift_matrix"):
        return backend.ops.numpy.exchange_shift_matrix(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype="int32")
    nxt = backend.ops.numpy.mod(backend.ops.numpy.add(backend.ops.numpy.expand_dims(idx, axis=1), backend.ops.cast(1, "int32")), backend.ops.cast(n, "int32"))
    return backend.ops.cast(backend.ops.numpy.equal(backend.ops.numpy.expand_dims(idx, axis=0), nxt), out_dtype)''',
    ),
    dict(
        name="uniform_prob_like_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Create a 1D uniform probability vector `[1/n, ..., 1/n]` of length `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional float output dtype.\n\nReturns:\n    1D probability vector summing to 1.",
        ref="np.full((x.shape[-1],), 1.0 / x.shape[-1], dtype=np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Shapes: ones((n,), dtype=out_dtype) / n.",
        code='''def _uniform_prob_like_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "uniform_prob_like_last"):
        return backend.ops.numpy.uniform_prob_like_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    return backend.ops.numpy.divide(
        backend.ops.numpy.ones((n,), dtype=out_dtype),
        backend.ops.cast(n, out_dtype),
    )''',
    ),

    # =========================================================================
    # FAMILY B: Integer-Safe Arithmetic (25 tasks; preserves dtype, no gcd/lcm)
    # =========================================================================
    dict(
        name="ceil_div_pos", module="numpy", signature="x, y", arity=2, domain="positive",
        differentiable=False, float_output=False,
        docstring="Ceiling division `ceil(x / y)` for positive inputs, preserving integer dtypes via `(x + y - 1) // y`.\n\n"
                  "Arguments:\n    x: Positive numerator tensor.\n    y: Positive denominator tensor.\n\nReturns:\n    Ceiling quotient tensor.",
        ref="np.ceil(x / y).astype(np.result_type(x, y))",
        spec="- Dtype: result_type(x, y); uses integer formula (x + y - 1) // y for integer dtypes and ceil(x / y) for floats.",
        code='''def _ceil_div_pos(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "ceil_div_pos"):
        return backend.ops.numpy.ceil_div_pos(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.result_type(x.dtype, y.dtype)
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    if "float" in standardize_dtype(dtype):
        return backend.ops.numpy.ceil(backend.ops.numpy.divide(x, y))
    one = backend.ops.cast(1, dtype)
    return backend.ops.numpy.floor_divide(backend.ops.numpy.subtract(backend.ops.numpy.add(x, y), one), y)''',
    ),
    dict(
        name="floor_div_safe", module="numpy", signature="x, y", arity=2, domain="nonneg",
        differentiable=False, float_output=False,
        docstring="Safe floor division `floor(x / y)` returning `0` where `y == 0`.\n\n"
                  "Arguments:\n    x: Non-negative numerator.\n    y: Non-negative denominator.\n\nReturns:\n    Quotient tensor.",
        ref="np.where(y == 0, 0, np.floor_divide(x, np.where(y == 0, 1, y))).astype(np.result_type(x, y))",
        spec="- Dtype: result_type(x, y) preserved.\n"
             "- Edges: double where masks y == 0 to 1 before floor_divide and returns 0 where y == 0.",
        code='''def _floor_div_safe(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "floor_div_safe"):
        return backend.ops.numpy.floor_div_safe(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.result_type(x.dtype, y.dtype)
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    is_zero = backend.ops.numpy.equal(y, backend.ops.cast(0, dtype))
    safe_y = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(y), y)
    q = backend.ops.numpy.floor_divide(x, safe_y)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(q), q)''',
        naive_code='''def _floor_div_safe(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "floor_div_safe"):
        return backend.ops.numpy.floor_div_safe(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.result_type(x.dtype, y.dtype)
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    return backend.ops.numpy.floor_divide(x, y)''',
    ),
    dict(
        name="mod_positive", module="numpy", signature="x, m=5", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Euclidean non-negative remainder `((x % m) + m) % m` in `[0, m)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    m: Positive modulus.\n\nReturns:\n    Remainder tensor.",
        ref="np.mod(x, 5).astype(x.dtype)",
        spec="- Dtype: preserved as x.dtype.\n"
             "- Composition: mod(add(mod(x, m), m), m) guarantees non-negative remainder across backends.",
        code='''def _mod_positive(x, m=5):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mod_positive"):
        return backend.ops.numpy.mod_positive(x, m=m)
    x = backend.ops.convert_to_tensor(x)
    mt = backend.ops.cast(m, x.dtype)
    return backend.ops.numpy.mod(backend.ops.numpy.add(backend.ops.numpy.mod(x, mt), mt), mt)''',
    ),
    dict(
        name="snap_down_multiple", module="numpy", signature="x, step=4", arity=1, domain="nonneg",
        differentiable=False, float_output=False,
        docstring="Round `x` down to the nearest multiple of `step`: `floor(x / step) * step`.\n\n"
                  "Arguments:\n    x: Non-negative input tensor.\n    step: Positive step size.\n\nReturns:\n    Quantized tensor.",
        ref="(np.floor_divide(x, 4) * 4).astype(x.dtype)",
        spec="- Dtype: preserved as x.dtype.\n"
             "- Composition: floor_divide(x, step) * step.",
        code='''def _snap_down_multiple(x, step=4):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "snap_down_multiple"):
        return backend.ops.numpy.snap_down_multiple(x, step=step)
    x = backend.ops.convert_to_tensor(x)
    st = backend.ops.cast(step, x.dtype)
    return backend.ops.numpy.multiply(backend.ops.numpy.floor_divide(x, st), st)''',
    ),
    dict(
        name="snap_up_multiple", module="numpy", signature="x, step=4", arity=1, domain="nonneg",
        differentiable=False, float_output=False,
        docstring="Round non-negative `x` up to the nearest multiple of `step`.\n\n"
                  "Arguments:\n    x: Non-negative input tensor.\n    step: Positive step size.\n\nReturns:\n    Aligned tensor.",
        ref="(np.ceil(x / 4.0) * 4.0).astype(x.dtype) if np.issubdtype(x.dtype, np.floating) else (((x + 3) // 4) * 4).astype(x.dtype)",
        spec="- Dtype: preserved as x.dtype; uses integer ((x + step - 1) // step) * step for ints and ceil(x / step) * step for floats.",
        code='''def _snap_up_multiple(x, step=4):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "snap_up_multiple"):
        return backend.ops.numpy.snap_up_multiple(x, step=step)
    x = backend.ops.convert_to_tensor(x)
    st = backend.ops.cast(step, x.dtype)
    if "float" in standardize_dtype(x.dtype):
        return backend.ops.numpy.multiply(backend.ops.numpy.ceil(backend.ops.numpy.divide(x, st)), st)
    sm1 = backend.ops.cast(step - 1, x.dtype)
    return backend.ops.numpy.multiply(backend.ops.numpy.floor_divide(backend.ops.numpy.add(x, sm1), st), st)''',
    ),
    dict(
        name="triangular_number", module="numpy", signature="n", arity=1, domain="nonneg",
        differentiable=False, float_output=False,
        docstring="Triangular number `n * (n + 1) // 2` (exact for integers, `0.5 * n * (n + 1)` for floats).\n\n"
                  "Arguments:\n    n: Non-negative tensor.\n\nReturns:\n    Triangular number tensor.",
        ref="(x * (x + 1) // 2).astype(x.dtype) if np.issubdtype(x.dtype, np.integer) else (0.5 * x * (x + 1.0)).astype(x.dtype)",
        spec="- Dtype: preserved as n.dtype; integer floor_divide by 2 avoids float promotion on int inputs.",
        code='''def _triangular_number(n):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "triangular_number"):
        return backend.ops.numpy.triangular_number(n)
    n = backend.ops.convert_to_tensor(n)
    one = backend.ops.cast(1, n.dtype)
    prod = backend.ops.numpy.multiply(n, backend.ops.numpy.add(n, one))
    if "float" in standardize_dtype(n.dtype):
        return backend.ops.numpy.multiply(prod, backend.ops.cast(0.5, n.dtype))
    return backend.ops.numpy.floor_divide(prod, backend.ops.cast(2, n.dtype))''',
    ),
    dict(
        name="pentagonal_number", module="numpy", signature="n", arity=1, domain="nonneg",
        differentiable=False, float_output=False,
        docstring="Pentagonal number `n * (3 * n - 1) // 2`.\n\n"
                  "Arguments:\n    n: Non-negative tensor.\n\nReturns:\n    Pentagonal number tensor.",
        ref="(x * (3 * x - 1) // 2).astype(x.dtype) if np.issubdtype(x.dtype, np.integer) else (0.5 * x * (3.0 * x - 1.0)).astype(x.dtype)",
        spec="- Dtype: preserved as n.dtype.",
        code='''def _pentagonal_number(n):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "pentagonal_number"):
        return backend.ops.numpy.pentagonal_number(n)
    n = backend.ops.convert_to_tensor(n)
    prod = backend.ops.numpy.multiply(
        n, backend.ops.numpy.subtract(backend.ops.numpy.multiply(backend.ops.cast(3, n.dtype), n), backend.ops.cast(1, n.dtype))
    )
    if "float" in standardize_dtype(n.dtype):
        return backend.ops.numpy.multiply(prod, backend.ops.cast(0.5, n.dtype))
    return backend.ops.numpy.floor_divide(prod, backend.ops.cast(2, n.dtype))''',
    ),
    dict(
        name="hexagonal_number", module="numpy", signature="n", arity=1, domain="nonneg",
        differentiable=True, float_output=False,
        docstring="Hexagonal number `n * (2 * n - 1)`.\n\n"
                  "Arguments:\n    n: Non-negative tensor.\n\nReturns:\n    Hexagonal number tensor.",
        ref="(x * (2 * x - 1)).astype(x.dtype)",
        spec="- Dtype: preserved as n.dtype.\n"
             "- Composition: n * (2 * n - 1).",
        code='''def _hexagonal_number(n):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "hexagonal_number"):
        return backend.ops.numpy.hexagonal_number(n)
    n = backend.ops.convert_to_tensor(n)
    return backend.ops.numpy.multiply(
        n, backend.ops.numpy.subtract(backend.ops.numpy.multiply(backend.ops.cast(2, n.dtype), n), backend.ops.cast(1, n.dtype))
    )''',
    ),
    dict(
        name="pronic_number", module="numpy", signature="n", arity=1, domain="nonneg",
        differentiable=True, float_output=False,
        docstring="Pronic (oblong) number `n * (n + 1)`.\n\n"
                  "Arguments:\n    n: Non-negative tensor.\n\nReturns:\n    Pronic number tensor.",
        ref="(x * (x + 1)).astype(x.dtype)",
        spec="- Dtype: preserved as n.dtype.\n"
             "- Composition: n * (n + 1).",
        code='''def _pronic_number(n):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "pronic_number"):
        return backend.ops.numpy.pronic_number(n)
    n = backend.ops.convert_to_tensor(n)
    return backend.ops.numpy.multiply(n, backend.ops.numpy.add(n, backend.ops.cast(1, n.dtype)))''',
    ),
    dict(
        name="centered_square_num", module="numpy", signature="n", arity=1, domain="nonneg",
        differentiable=True, float_output=False,
        docstring="Centered square number `n**2 + (n - 1)**2`.\n\n"
                  "Arguments:\n    n: Non-negative tensor.\n\nReturns:\n    Centered square number tensor.",
        ref="(x * x + (x - 1) * (x - 1)).astype(x.dtype)",
        spec="- Dtype: preserved as n.dtype.\n"
             "- Composition: square(n) + square(n - 1).",
        code='''def _centered_square_num(n):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "centered_square_num"):
        return backend.ops.numpy.centered_square_num(n)
    n = backend.ops.convert_to_tensor(n)
    nm1 = backend.ops.numpy.subtract(n, backend.ops.cast(1, n.dtype))
    return backend.ops.numpy.add(backend.ops.numpy.square(n), backend.ops.numpy.square(nm1))''',
    ),
    dict(
        name="sum_first_n_squares", module="numpy", signature="n", arity=1, domain="nonneg",
        differentiable=False, float_output=False,
        docstring="Sum of first `n` squares `n * (n + 1) * (2 * n + 1) // 6`.\n\n"
                  "Arguments:\n    n: Non-negative tensor.\n\nReturns:\n    Sum-of-squares tensor.",
        ref="(x * (x + 1) * (2 * x + 1) // 6).astype(x.dtype) if np.issubdtype(x.dtype, np.integer) else (x * (x + 1.0) * (2.0 * x + 1.0) / 6.0).astype(x.dtype)",
        spec="- Dtype: preserved as n.dtype.",
        code='''def _sum_first_n_squares(n):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sum_first_n_squares"):
        return backend.ops.numpy.sum_first_n_squares(n)
    n = backend.ops.convert_to_tensor(n)
    one = backend.ops.cast(1, n.dtype)
    two = backend.ops.cast(2, n.dtype)
    num = backend.ops.numpy.multiply(
        backend.ops.numpy.multiply(n, backend.ops.numpy.add(n, one)),
        backend.ops.numpy.add(backend.ops.numpy.multiply(two, n), one),
    )
    six = backend.ops.cast(6, n.dtype)
    if "float" in standardize_dtype(n.dtype):
        return backend.ops.numpy.divide(num, six)
    return backend.ops.numpy.floor_divide(num, six)''',
    ),
    dict(
        name="diff_of_squares", module="numpy", signature="x, y", arity=2, domain="any",
        differentiable=True, float_output=False,
        docstring="Factored difference of squares `(x - y) * (x + y)`.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n\nReturns:\n    Output tensor.",
        ref="((x - y) * (x + y)).astype(np.result_type(x, y))",
        spec="- Dtype: result_type(x, y) preserved.\n"
             "- Stability: (x - y) * (x + y) reduces cancellation compared to x**2 - y**2.",
        code='''def _diff_of_squares(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "diff_of_squares"):
        return backend.ops.numpy.diff_of_squares(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.result_type(x.dtype, y.dtype)
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    return backend.ops.numpy.multiply(backend.ops.numpy.subtract(x, y), backend.ops.numpy.add(x, y))''',
    ),
    dict(
        name="abs_diff_elem", module="numpy", signature="x, y", arity=2, domain="any",
        differentiable=True, float_output=False,
        docstring="Absolute difference `|x - y|` preserving input dtype.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n\nReturns:\n    Non-negative difference tensor.",
        ref="np.abs(x - y).astype(np.result_type(x, y))",
        spec="- Dtype: result_type(x, y) preserved.\n"
             "- Composition: abs(subtract(x, y)).",
        code='''def _abs_diff_elem(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "abs_diff_elem"):
        return backend.ops.numpy.abs_diff_elem(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.result_type(x.dtype, y.dtype)
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    return backend.ops.numpy.abs(backend.ops.numpy.subtract(x, y))''',
    ),
    dict(
        name="midpoint_floor", module="numpy", signature="x, y", arity=2, domain="any",
        differentiable=False, float_output=False,
        docstring="Overflow-safe midpoint `x + (y - x) // 2` (or `x + 0.5 * (y - x)` for floats).\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n\nReturns:\n    Midpoint tensor.",
        ref="(x + (y - x) // 2).astype(np.result_type(x, y)) if np.issubdtype(np.result_type(x, y), np.integer) else (x + 0.5 * (y - x)).astype(np.result_type(x, y))",
        spec="- Dtype: result_type(x, y) preserved.\n"
             "- Stability: x + (y - x) // 2 avoids x + y integer overflow.",
        code='''def _midpoint_floor(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "midpoint_floor"):
        return backend.ops.numpy.midpoint_floor(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.result_type(x.dtype, y.dtype)
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    diff = backend.ops.numpy.subtract(y, x)
    if "float" in standardize_dtype(dtype):
        return backend.ops.numpy.add(x, backend.ops.numpy.multiply(backend.ops.cast(0.5, dtype), diff))
    return backend.ops.numpy.add(x, backend.ops.numpy.floor_divide(diff, backend.ops.cast(2, dtype)))''',
    ),
    dict(
        name="saturating_add_cap", module="numpy", signature="x, y, cap=5", arity=2, domain="nonneg",
        differentiable=True, float_output=False,
        docstring="Saturating addition `min(x + y, cap)` for non-negative inputs.\n\n"
                  "Arguments:\n    x: First non-negative tensor.\n    y: Second non-negative tensor.\n    cap: Upper saturation bound.\n\nReturns:\n    Capped sum tensor.",
        ref="np.minimum(x + y, 5).astype(np.result_type(x, y))",
        spec="- Dtype: result_type(x, y) preserved.\n"
             "- Composition: minimum(add(x, y), cast(cap, dtype)).",
        code='''def _saturating_add_cap(x, y, cap=5):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "saturating_add_cap"):
        return backend.ops.numpy.saturating_add_cap(x, y, cap=cap)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.result_type(x.dtype, y.dtype)
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    return backend.ops.numpy.minimum(backend.ops.numpy.add(x, y), backend.ops.cast(cap, dtype))''',
    ),
    dict(
        name="saturating_sub_zero", module="numpy", signature="x, y", arity=2, domain="nonneg",
        differentiable=True, float_output=False,
        docstring="Saturating non-negative subtraction `max(x - y, 0)`.\n\n"
                  "Arguments:\n    x: First non-negative tensor.\n    y: Second non-negative tensor.\n\nReturns:\n    Clamped difference tensor.",
        ref="np.maximum(x - y, 0).astype(np.result_type(x, y))",
        spec="- Dtype: result_type(x, y) preserved.\n"
             "- Composition: maximum(subtract(x, y), 0).",
        code='''def _saturating_sub_zero(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "saturating_sub_zero"):
        return backend.ops.numpy.saturating_sub_zero(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.result_type(x.dtype, y.dtype)
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    return backend.ops.numpy.maximum(backend.ops.numpy.subtract(x, y), backend.ops.cast(0, dtype))''',
    ),
    dict(
        name="wrap_index_mod", module="numpy", signature="idx, size=7", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Wrap indices into `[0, size)` via `mod(mod(idx, size) + size, size)`.\n\n"
                  "Arguments:\n    idx: Index tensor.\n    size: Positive wrap size.\n\nReturns:\n    Wrapped index tensor.",
        ref="np.mod(x, 7).astype(x.dtype)",
        spec="- Dtype: preserved as idx.dtype.\n"
             "- Composition: double mod handles negative indices consistently across backends.",
        code='''def _wrap_index_mod(idx, size=7):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "wrap_index_mod"):
        return backend.ops.numpy.wrap_index_mod(idx, size=size)
    idx = backend.ops.convert_to_tensor(idx)
    s = backend.ops.cast(size, idx.dtype)
    return backend.ops.numpy.mod(backend.ops.numpy.add(backend.ops.numpy.mod(idx, s), s), s)''',
    ),
    dict(
        name="step_indicator_zero", module="numpy", signature="x", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Heaviside step indicator: `1` where `x >= 0`, else `0`, in `x.dtype`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    0/1 indicator tensor.",
        ref="(x >= 0).astype(x.dtype)",
        spec="- Dtype: preserved as x.dtype.\n"
             "- Composition: cast(greater_equal(x, 0), x.dtype).",
        code='''def _step_indicator_zero(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "step_indicator_zero"):
        return backend.ops.numpy.step_indicator_zero(x)
    x = backend.ops.convert_to_tensor(x)
    return backend.ops.cast(backend.ops.numpy.greater_equal(x, backend.ops.cast(0, x.dtype)), x.dtype)''',
    ),
    dict(
        name="band_indicator_unit", module="numpy", signature="x, low=-1, high=1", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Boxcar indicator: `1` where `low <= x <= high`, else `0`, in `x.dtype`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    low: Lower bound.\n    high: Upper bound.\n\nReturns:\n    0/1 indicator tensor.",
        ref="((x >= -1) & (x <= 1)).astype(x.dtype)",
        spec="- Dtype: preserved as x.dtype.\n"
             "- Composition: cast(logical_and(x >= low, x <= high), x.dtype).",
        code='''def _band_indicator_unit(x, low=-1, high=1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "band_indicator_unit"):
        return backend.ops.numpy.band_indicator_unit(x, low=low, high=high)
    x = backend.ops.convert_to_tensor(x)
    mask = backend.ops.numpy.logical_and(
        backend.ops.numpy.greater_equal(x, backend.ops.cast(low, x.dtype)),
        backend.ops.numpy.less_equal(x, backend.ops.cast(high, x.dtype)),
    )
    return backend.ops.cast(mask, x.dtype)''',
    ),
    dict(
        name="quotient_rem_sum", module="numpy", signature="x, d=3", arity=1, domain="nonneg",
        differentiable=False, float_output=False,
        docstring="Sum of quotient and remainder `(x // d) + (x % d)` for non-negative `x`.\n\n"
                  "Arguments:\n    x: Non-negative tensor.\n    d: Positive divisor.\n\nReturns:\n    Output tensor.",
        ref="(np.floor_divide(x, 3) + np.mod(x, 3)).astype(x.dtype)",
        spec="- Dtype: preserved as x.dtype.\n"
             "- Composition: add(floor_divide(x, d), mod(x, d)).",
        code='''def _quotient_rem_sum(x, d=3):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "quotient_rem_sum"):
        return backend.ops.numpy.quotient_rem_sum(x, d=d)
    x = backend.ops.convert_to_tensor(x)
    dt = backend.ops.cast(d, x.dtype)
    return backend.ops.numpy.add(backend.ops.numpy.floor_divide(x, dt), backend.ops.numpy.mod(x, dt))''',
    ),
    dict(
        name="is_even_indicator", module="numpy", signature="x", arity=1, domain="nonneg",
        differentiable=False, float_output=False,
        docstring="Return `1` where `floor(x) % 2 == 0`, else `0`, in `x.dtype`.\n\n"
                  "Arguments:\n    x: Non-negative tensor.\n\nReturns:\n    0/1 indicator tensor.",
        ref="(np.mod(np.floor(x), 2) == 0).astype(x.dtype)",
        spec="- Dtype: preserved as x.dtype.\n"
             "- Composition: equal(mod(floor(x), 2), 0) cast to x.dtype.",
        code='''def _is_even_indicator(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "is_even_indicator"):
        return backend.ops.numpy.is_even_indicator(x)
    x = backend.ops.convert_to_tensor(x)
    fx = backend.ops.numpy.floor(x) if "float" in standardize_dtype(x.dtype) else x
    rem = backend.ops.numpy.mod(fx, backend.ops.cast(2, x.dtype))
    return backend.ops.cast(backend.ops.numpy.equal(rem, backend.ops.cast(0, x.dtype)), x.dtype)''',
    ),
    dict(
        name="is_divisible_by_3", module="numpy", signature="x", arity=1, domain="nonneg",
        differentiable=False, float_output=False,
        docstring="Return `1` where `floor(x) % 3 == 0`, else `0`, in `x.dtype`.\n\n"
                  "Arguments:\n    x: Non-negative tensor.\n\nReturns:\n    0/1 indicator tensor.",
        ref="(np.mod(np.floor(x), 3) == 0).astype(x.dtype)",
        spec="- Dtype: preserved as x.dtype.\n"
             "- Composition: equal(mod(floor(x), 3), 0) cast to x.dtype.",
        code='''def _is_divisible_by_3(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "is_divisible_by_3"):
        return backend.ops.numpy.is_divisible_by_3(x)
    x = backend.ops.convert_to_tensor(x)
    fx = backend.ops.numpy.floor(x) if "float" in standardize_dtype(x.dtype) else x
    rem = backend.ops.numpy.mod(fx, backend.ops.cast(3, x.dtype))
    return backend.ops.cast(backend.ops.numpy.equal(rem, backend.ops.cast(0, x.dtype)), x.dtype)''',
    ),
    dict(
        name="clamp_symmetric_int", module="numpy", signature="x, bound=2", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Clamp `x` symmetrically into `[-bound, bound]` preserving `x.dtype`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    bound: Positive bound.\n\nReturns:\n    Clamped tensor.",
        ref="np.clip(x, -2, 2).astype(x.dtype)",
        spec="- Dtype: preserved as x.dtype.\n"
             "- Composition: clip(x, -bound, bound) with dtype-cast bounds.",
        code='''def _clamp_symmetric_int(x, bound=2):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "clamp_symmetric_int"):
        return backend.ops.numpy.clamp_symmetric_int(x, bound=bound)
    x = backend.ops.convert_to_tensor(x)
    return backend.ops.numpy.clip(x, backend.ops.cast(-bound, x.dtype), backend.ops.cast(bound, x.dtype))''',
    ),
    dict(
        name="deadzone_quantize", module="numpy", signature="x, step=2", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Deadzone uniform quantizer `sign(x) * floor(|x| / step) * step`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    step: Positive quantization step.\n\nReturns:\n    Quantized tensor.",
        ref="(np.sign(x) * np.floor_divide(np.abs(x), 2) * 2).astype(x.dtype)",
        spec="- Dtype: preserved as x.dtype.\n"
             "- Composition: sign(x) * floor_divide(abs(x), step) * step.",
        code='''def _deadzone_quantize(x, step=2):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "deadzone_quantize"):
        return backend.ops.numpy.deadzone_quantize(x, step=step)
    x = backend.ops.convert_to_tensor(x)
    st = backend.ops.cast(step, x.dtype)
    q = backend.ops.numpy.multiply(backend.ops.numpy.floor_divide(backend.ops.numpy.abs(x), st), st)
    return backend.ops.numpy.multiply(backend.ops.numpy.sign(x), q)''',
    ),
    dict(
        name="poly_horner_quad", module="numpy", signature="x, a=2, b=-3, c=1", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Evaluate quadratic polynomial `a * x**2 + b * x + c` via Horner's method `(a * x + b) * x + c`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    a: Quadratic coefficient.\n    b: Linear coefficient.\n    c: Constant term.\n\nReturns:\n    Evaluated tensor.",
        ref="((2 * x - 3) * x + 1).astype(x.dtype)",
        spec="- Dtype: preserved as x.dtype.\n"
             "- Composition: Horner evaluation (a * x + b) * x + c.",
        code='''def _poly_horner_quad(x, a=2, b=-3, c=1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "poly_horner_quad"):
        return backend.ops.numpy.poly_horner_quad(x, a=a, b=b, c=c)
    x = backend.ops.convert_to_tensor(x)
    at = backend.ops.cast(a, x.dtype)
    bt = backend.ops.cast(b, x.dtype)
    ct = backend.ops.cast(c, x.dtype)
    return backend.ops.numpy.add(
        backend.ops.numpy.multiply(backend.ops.numpy.add(backend.ops.numpy.multiply(at, x), bt), x),
        ct,
    )''',
    ),
]
