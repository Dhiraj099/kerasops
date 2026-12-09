"""Curated synthetic Keras 3 backend-agnostic op catalog — Run-2 Batch, Part 1 (60 tasks).

Theme: NumPy-API-shaped utilities with keyword defaults (`dtype=None`, `k=0`, `step=1`, etc.).
  - Family A: Array creation from input size with `dtype=None` (30 tasks)
  - Family B: Integer-safe arithmetic with keyword defaults (30 tasks)
"""

TASKS = [
    # =========================================================================
    # FAMILY A: Array creation from input size with dtype=None (30 tasks)
    # =========================================================================
    dict(
        name="zeros_from_last_dim", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create a 1D tensor of zeros with length `shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    1D tensor of zeros.",
        ref="np.zeros((x.shape[-1],), dtype=x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Shapes: reads n = backend.ops.shape(x)[-1] and builds zeros((n,), dtype=out_dtype).",
        code='''def _zeros_from_last_dim(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "zeros_from_last_dim"):
        return backend.ops.numpy.zeros_from_last_dim(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    return backend.ops.numpy.zeros((n,), dtype=out_dtype)''',
    ),
    dict(
        name="ones_from_last_dim", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create a 1D tensor of ones with length `shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    1D tensor of ones.",
        ref="np.ones((x.shape[-1],), dtype=x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Shapes: reads n = backend.ops.shape(x)[-1] and builds ones((n,), dtype=out_dtype).",
        code='''def _ones_from_last_dim(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "ones_from_last_dim"):
        return backend.ops.numpy.ones_from_last_dim(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    return backend.ops.numpy.ones((n,), dtype=out_dtype)''',
    ),
    dict(
        name="full_from_last_dim", module="numpy", signature="x, fill_value=2, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create a 1D tensor of length `shape(x)[-1]` filled with `fill_value`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    fill_value: Scalar fill value.\n    dtype: Optional output dtype.\n\nReturns:\n    1D constant tensor.",
        ref="np.full((x.shape[-1],), 2, dtype=x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Shapes: multiplies ones((n,)) by cast(fill_value, out_dtype).",
        code='''def _full_from_last_dim(x, fill_value=2, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "full_from_last_dim"):
        return backend.ops.numpy.full_from_last_dim(x, fill_value=fill_value, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    return backend.ops.numpy.multiply(
        backend.ops.numpy.ones((n,), dtype=out_dtype),
        backend.ops.cast(fill_value, out_dtype),
    )''',
    ),
    dict(
        name="zeros_square_from_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create a 2D square tensor of zeros with shape `(n, n)` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    2D tensor of zeros.",
        ref="np.zeros((x.shape[-1], x.shape[-1]), dtype=x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Shapes: reads n = backend.ops.shape(x)[-1] and builds zeros((n, n)).",
        code='''def _zeros_square_from_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "zeros_square_from_last"):
        return backend.ops.numpy.zeros_square_from_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    return backend.ops.numpy.zeros((n, n), dtype=out_dtype)''',
    ),
    dict(
        name="ones_square_from_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create a 2D square tensor of ones with shape `(n, n)` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    2D tensor of ones.",
        ref="np.ones((x.shape[-1], x.shape[-1]), dtype=x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Shapes: reads n = backend.ops.shape(x)[-1] and builds ones((n, n)).",
        code='''def _ones_square_from_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "ones_square_from_last"):
        return backend.ops.numpy.ones_square_from_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    return backend.ops.numpy.ones((n, n), dtype=out_dtype)''',
    ),
    dict(
        name="reverse_index_from_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create a descending 1D index sequence `[n - 1, n - 2, ..., 0]` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    1D descending index tensor.",
        ref="np.arange(x.shape[-1] - 1, -1, -1, dtype=x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: subtract(n - 1, arange(n)).",
        code='''def _reverse_index_from_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "reverse_index_from_last"):
        return backend.ops.numpy.reverse_index_from_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype=out_dtype)
    return backend.ops.numpy.subtract(backend.ops.cast(n - 1, out_dtype), idx)''',
    ),
    dict(
        name="one_based_index_from_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create a 1-based index vector `[1, 2, ..., n]` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    1D tensor.",
        ref="np.arange(1, x.shape[-1] + 1, dtype=x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: add(arange(n), 1).",
        code='''def _one_based_index_from_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "one_based_index_from_last"):
        return backend.ops.numpy.one_based_index_from_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    return backend.ops.numpy.add(
        backend.ops.numpy.arange(n, dtype=out_dtype),
        backend.ops.cast(1, out_dtype),
    )''',
    ),
    dict(
        name="even_index_from_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create the first `n = shape(x)[-1]` non-negative even numbers `[0, 2, 4, ...]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    1D tensor.",
        ref="(2 * np.arange(x.shape[-1])).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: multiply(arange(n), 2).",
        code='''def _even_index_from_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "even_index_from_last"):
        return backend.ops.numpy.even_index_from_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    return backend.ops.numpy.multiply(
        backend.ops.numpy.arange(n, dtype=out_dtype),
        backend.ops.cast(2, out_dtype),
    )''',
    ),
    dict(
        name="odd_index_from_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create the first `n = shape(x)[-1]` positive odd numbers `[1, 3, 5, ...]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    1D tensor.",
        ref="(2 * np.arange(x.shape[-1]) + 1).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: add(multiply(arange(n), 2), 1).",
        code='''def _odd_index_from_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "odd_index_from_last"):
        return backend.ops.numpy.odd_index_from_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype=out_dtype)
    return backend.ops.numpy.add(
        backend.ops.numpy.multiply(idx, backend.ops.cast(2, out_dtype)),
        backend.ops.cast(1, out_dtype),
    )''',
    ),
    dict(
        name="square_index_from_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create `[0, 1, 4, ..., (n - 1)^2]` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    1D tensor of squared indices.",
        ref="(np.arange(x.shape[-1]) ** 2).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: square(arange(n)).",
        code='''def _square_index_from_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "square_index_from_last"):
        return backend.ops.numpy.square_index_from_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype=out_dtype)
    return backend.ops.numpy.multiply(idx, idx)''',
    ),
    dict(
        name="alternating_signs_from_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create `[1, -1, 1, -1, ...]` of length `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    1D alternating sign tensor.",
        ref="(1 - 2 * (np.arange(x.shape[-1]) % 2)).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: 1 - 2 * (arange(n) % 2) using int32 parity then cast.",
        code='''def _alternating_signs_from_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "alternating_signs_from_last"):
        return backend.ops.numpy.alternating_signs_from_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    parity = backend.ops.numpy.mod(backend.ops.numpy.arange(n, dtype="int32"), 2)
    signs = backend.ops.numpy.subtract(1, backend.ops.numpy.multiply(2, parity))
    return backend.ops.cast(signs, out_dtype)''',
    ),
    dict(
        name="cyclic_mod_from_last", module="numpy", signature="x, period=3, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create `[0, 1, ..., period - 1, 0, ...]` of length `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    period: Positive integer cycle length.\n    dtype: Optional output dtype.\n\nReturns:\n    1D cyclic index tensor.",
        ref="(np.arange(x.shape[-1]) % 3).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: mod(arange(n, int32), period) cast to out_dtype.",
        code='''def _cyclic_mod_from_last(x, period=3, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "cyclic_mod_from_last"):
        return backend.ops.numpy.cyclic_mod_from_last(x, period=period, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    cyc = backend.ops.numpy.mod(backend.ops.numpy.arange(n, dtype="int32"), period)
    return backend.ops.cast(cyc, out_dtype)''',
    ),
    dict(
        name="midpoint_grid_from_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Create bin midpoints `(arange(n) + 0.5) / n` in `(0, 1)` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional float output dtype.\n\nReturns:\n    1D midpoint grid tensor.",
        ref="((np.arange(x.shape[-1], dtype=(x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)) + 0.5) / x.shape[-1]).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Composition: (arange(n) + 0.5) / n.",
        code='''def _midpoint_grid_from_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "midpoint_grid_from_last"):
        return backend.ops.numpy.midpoint_grid_from_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype=out_dtype)
    num = backend.ops.numpy.add(idx, backend.ops.cast(0.5, out_dtype))
    return backend.ops.numpy.divide(num, backend.ops.cast(n, out_dtype))''',
    ),
    dict(
        name="reciprocal_index_from_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Create harmonic reciprocals `[1/1, 1/2, ..., 1/n]` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional float output dtype.\n\nReturns:\n    1D harmonic sequence tensor.",
        ref="(1.0 / (np.arange(x.shape[-1], dtype=(x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)) + 1.0)).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Composition: divide(1.0, add(arange(n), 1.0)).",
        code='''def _reciprocal_index_from_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "reciprocal_index_from_last"):
        return backend.ops.numpy.reciprocal_index_from_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.add(
        backend.ops.numpy.arange(n, dtype=out_dtype),
        backend.ops.cast(1.0, out_dtype),
    )
    return backend.ops.numpy.divide(backend.ops.cast(1.0, out_dtype), idx)''',
    ),
    dict(
        name="harmonic_prefix_from_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Create partial harmonic sums `H_k = sum_{j=1..k} 1/j` for `k = 1..n` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional float output dtype.\n\nReturns:\n    1D tensor of harmonic numbers.",
        ref="np.cumsum(1.0 / (np.arange(x.shape[-1], dtype=(x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)) + 1.0)).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Composition: cumsum(1 / (arange(n) + 1)).",
        code='''def _harmonic_prefix_from_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "harmonic_prefix_from_last"):
        return backend.ops.numpy.harmonic_prefix_from_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    denom = backend.ops.numpy.add(
        backend.ops.numpy.arange(n, dtype=out_dtype),
        backend.ops.cast(1.0, out_dtype),
    )
    return backend.ops.numpy.cumsum(backend.ops.numpy.divide(backend.ops.cast(1.0, out_dtype), denom), axis=0)''',
    ),
    dict(
        name="triangular_seq_from_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create the first `n = shape(x)[-1]` triangular numbers `[1, 3, 6, ...]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    1D tensor of triangular numbers.",
        ref="np.cumsum(np.arange(1, x.shape[-1] + 1, dtype=x.dtype)).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: cumsum(arange(n) + 1).",
        code='''def _triangular_seq_from_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "triangular_seq_from_last"):
        return backend.ops.numpy.triangular_seq_from_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    seq = backend.ops.numpy.add(
        backend.ops.numpy.arange(n, dtype=out_dtype),
        backend.ops.cast(1, out_dtype),
    )
    return backend.ops.cast(backend.ops.numpy.cumsum(seq, axis=0), out_dtype)''',
    ),
    dict(
        name="exp_decay_weights_from_last", module="numpy", signature="x, rate=0.5, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Create normalized exponential decay weights `exp(-rate * i) / sum(exp(-rate * j))` of length `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    rate: Positive decay rate.\n    dtype: Optional float output dtype.\n\nReturns:\n    1D normalized weight vector.",
        ref="(lambda w: (w / np.sum(w)).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)))(np.exp(-0.5 * np.arange(x.shape[-1], dtype=(x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Composition: w = exp(-rate * arange(n)), normalized by sum(w).",
        code='''def _exp_decay_weights_from_last(x, rate=0.5, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "exp_decay_weights_from_last"):
        return backend.ops.numpy.exp_decay_weights_from_last(x, rate=rate, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype=out_dtype)
    w = backend.ops.numpy.exp(backend.ops.numpy.multiply(backend.ops.cast(-rate, out_dtype), idx))
    return backend.ops.numpy.divide(w, backend.ops.numpy.sum(w))''',
    ),
    dict(
        name="uniform_prob_from_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Create a uniform probability vector of length `n = shape(x)[-1]` with entries `1 / n`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional float output dtype.\n\nReturns:\n    1D uniform probability vector.",
        ref="np.full((x.shape[-1],), 1.0 / x.shape[-1], dtype=(x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Composition: divide(ones((n,)), cast(n, out_dtype)).",
        code='''def _uniform_prob_from_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "uniform_prob_from_last"):
        return backend.ops.numpy.uniform_prob_from_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    return backend.ops.numpy.divide(
        backend.ops.numpy.ones((n,), dtype=out_dtype),
        backend.ops.cast(n, out_dtype),
    )''',
    ),
    dict(
        name="linear_ramp_weights_from_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Create normalized linear ramp weights `(i + 1) / sum(j + 1)` of length `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional float output dtype.\n\nReturns:\n    1D normalized ramp weight vector.",
        ref="(lambda w: (w / np.sum(w)).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)))(np.arange(1, x.shape[-1] + 1, dtype=(x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32)))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Composition: w = arange(n) + 1; return w / sum(w).",
        code='''def _linear_ramp_weights_from_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "linear_ramp_weights_from_last"):
        return backend.ops.numpy.linear_ramp_weights_from_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    w = backend.ops.numpy.add(
        backend.ops.numpy.arange(n, dtype=out_dtype),
        backend.ops.cast(1.0, out_dtype),
    )
    return backend.ops.numpy.divide(w, backend.ops.numpy.sum(w))''',
    ),
    dict(
        name="one_hot_index_from_last", module="numpy", signature="x, k=0, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create a 1D indicator vector of length `n = shape(x)[-1]` with 1 at position `k % n` and 0 elsewhere.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    k: Target index (wrapped modulo `n`).\n    dtype: Optional output dtype.\n\nReturns:\n    1D indicator tensor.",
        ref="(np.arange(x.shape[-1]) == (0 % x.shape[-1])).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: equal(arange(n, int32), mod(k, n)) cast to out_dtype.",
        code='''def _one_hot_index_from_last(x, k=0, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "one_hot_index_from_last"):
        return backend.ops.numpy.one_hot_index_from_last(x, k=k, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype="int32")
    target = backend.ops.numpy.mod(backend.ops.cast(k, "int32"), backend.ops.cast(n, "int32"))
    return backend.ops.cast(backend.ops.numpy.equal(idx, target), out_dtype)''',
    ),
    dict(
        name="mod_sum_grid_from_last", module="numpy", signature="x, period=3, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create an `(n, n)` modular sum matrix `(i + j) % period` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    period: Positive integer modulus.\n    dtype: Optional output dtype.\n\nReturns:\n    2D modular sum tensor.",
        ref="((np.arange(x.shape[-1])[:, None] + np.arange(x.shape[-1])[None, :]) % 3).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: mod(expand_dims(idx, 1) + expand_dims(idx, 0), period).",
        code='''def _mod_sum_grid_from_last(x, period=3, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mod_sum_grid_from_last"):
        return backend.ops.numpy.mod_sum_grid_from_last(x, period=period, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype="int32")
    s = backend.ops.numpy.add(
        backend.ops.numpy.expand_dims(idx, axis=1),
        backend.ops.numpy.expand_dims(idx, axis=0),
    )
    return backend.ops.cast(backend.ops.numpy.mod(s, period), out_dtype)''',
    ),
    dict(
        name="manhattan_grid_from_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create an `(n, n)` matrix of Manhattan distances `|i - j|` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    2D distance matrix.",
        ref="np.abs(np.arange(x.shape[-1])[:, None] - np.arange(x.shape[-1])[None, :]).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: abs(expand_dims(idx, 1) - expand_dims(idx, 0)).",
        code='''def _manhattan_grid_from_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "manhattan_grid_from_last"):
        return backend.ops.numpy.manhattan_grid_from_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype="int32")
    diff = backend.ops.numpy.subtract(
        backend.ops.numpy.expand_dims(idx, axis=1),
        backend.ops.numpy.expand_dims(idx, axis=0),
    )
    return backend.ops.cast(backend.ops.numpy.abs(diff), out_dtype)''',
    ),
    dict(
        name="sq_dist_grid_from_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create an `(n, n)` matrix of squared index distances `(i - j)^2` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    2D squared distance matrix.",
        ref="((np.arange(x.shape[-1])[:, None] - np.arange(x.shape[-1])[None, :]) ** 2).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: square(expand_dims(idx, 1) - expand_dims(idx, 0)).",
        code='''def _sq_dist_grid_from_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sq_dist_grid_from_last"):
        return backend.ops.numpy.sq_dist_grid_from_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype="int32")
    diff = backend.ops.numpy.subtract(
        backend.ops.numpy.expand_dims(idx, axis=1),
        backend.ops.numpy.expand_dims(idx, axis=0),
    )
    return backend.ops.cast(backend.ops.numpy.multiply(diff, diff), out_dtype)''',
    ),
    dict(
        name="mul_table_from_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create an `(n, n)` multiplication table `(i + 1) * (j + 1)` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    2D multiplication table tensor.",
        ref="((np.arange(1, x.shape[-1] + 1)[:, None]) * (np.arange(1, x.shape[-1] + 1)[None, :])).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: multiply(expand_dims(idx, 1), expand_dims(idx, 0)).",
        code='''def _mul_table_from_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mul_table_from_last"):
        return backend.ops.numpy.mul_table_from_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.add(backend.ops.numpy.arange(n, dtype="int32"), 1)
    prod = backend.ops.numpy.multiply(
        backend.ops.numpy.expand_dims(idx, axis=1),
        backend.ops.numpy.expand_dims(idx, axis=0),
    )
    return backend.ops.cast(prod, out_dtype)''',
    ),
    dict(
        name="hilbert_matrix_from_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Create an `(n, n)` Hilbert matrix `1 / (i + j + 1)` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional float output dtype.\n\nReturns:\n    2D Hilbert matrix.",
        ref="(1.0 / (np.arange(x.shape[-1], dtype=(x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))[:, None] + np.arange(x.shape[-1], dtype=(x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))[None, :] + 1.0)).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Composition: divide(1.0, expand_dims(idx, 1) + expand_dims(idx, 0) + 1.0).",
        code='''def _hilbert_matrix_from_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "hilbert_matrix_from_last"):
        return backend.ops.numpy.hilbert_matrix_from_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype=out_dtype)
    denom = backend.ops.numpy.add(
        backend.ops.numpy.add(
            backend.ops.numpy.expand_dims(idx, axis=1),
            backend.ops.numpy.expand_dims(idx, axis=0),
        ),
        backend.ops.cast(1.0, out_dtype),
    )
    return backend.ops.numpy.divide(backend.ops.cast(1.0, out_dtype), denom)''',
    ),
    dict(
        name="cauchy_index_matrix_from_last", module="numpy", signature="x, shift=1.0, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Create an `(n, n)` symmetric matrix `1 / (1 + shift * |i - j|)` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    shift: Positive scale on index distance.\n    dtype: Optional float output dtype.\n\nReturns:\n    2D tensor.",
        ref="(1.0 / (1.0 + 1.0 * np.abs(np.arange(x.shape[-1], dtype=(x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))[:, None] - np.arange(x.shape[-1], dtype=(x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))[None, :]))).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Composition: 1 / (1 + shift * abs(i - j)).",
        code='''def _cauchy_index_matrix_from_last(x, shift=1.0, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "cauchy_index_matrix_from_last"):
        return backend.ops.numpy.cauchy_index_matrix_from_last(x, shift=shift, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype=out_dtype)
    dist = backend.ops.numpy.abs(
        backend.ops.numpy.subtract(
            backend.ops.numpy.expand_dims(idx, axis=1),
            backend.ops.numpy.expand_dims(idx, axis=0),
        )
    )
    denom = backend.ops.numpy.add(
        backend.ops.cast(1.0, out_dtype),
        backend.ops.numpy.multiply(backend.ops.cast(shift, out_dtype), dist),
    )
    return backend.ops.numpy.divide(backend.ops.cast(1.0, out_dtype), denom)''',
    ),
    dict(
        name="exp_toeplitz_from_last", module="numpy", signature="x, rate=0.5, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Create an `(n, n)` exponential Toeplitz matrix `exp(-rate * |i - j|)` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    rate: Decay rate.\n    dtype: Optional float output dtype.\n\nReturns:\n    2D Toeplitz tensor.",
        ref="np.exp(-0.5 * np.abs(np.arange(x.shape[-1], dtype=(x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))[:, None] - np.arange(x.shape[-1], dtype=(x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))[None, :])).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Composition: exp(-rate * abs(i - j)).",
        code='''def _exp_toeplitz_from_last(x, rate=0.5, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "exp_toeplitz_from_last"):
        return backend.ops.numpy.exp_toeplitz_from_last(x, rate=rate, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype=out_dtype)
    dist = backend.ops.numpy.abs(
        backend.ops.numpy.subtract(
            backend.ops.numpy.expand_dims(idx, axis=1),
            backend.ops.numpy.expand_dims(idx, axis=0),
        )
    )
    return backend.ops.numpy.exp(backend.ops.numpy.multiply(backend.ops.cast(-rate, out_dtype), dist))''',
    ),
    dict(
        name="lehmer_matrix_from_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Create an `(n, n)` Lehmer matrix `min(i + 1, j + 1) / max(i + 1, j + 1)` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional float output dtype.\n\nReturns:\n    2D Lehmer matrix.",
        ref="(np.minimum(np.arange(1, x.shape[-1] + 1)[:, None], np.arange(1, x.shape[-1] + 1)[None, :]) / np.maximum(np.arange(1, x.shape[-1] + 1)[:, None], np.arange(1, x.shape[-1] + 1)[None, :])).astype((x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Composition: divide(minimum(i, j), maximum(i, j)) for 1-based indices.",
        code='''def _lehmer_matrix_from_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "lehmer_matrix_from_last"):
        return backend.ops.numpy.lehmer_matrix_from_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.add(
        backend.ops.numpy.arange(n, dtype=out_dtype),
        backend.ops.cast(1.0, out_dtype),
    )
    row = backend.ops.numpy.expand_dims(idx, axis=1)
    col = backend.ops.numpy.expand_dims(idx, axis=0)
    return backend.ops.numpy.divide(
        backend.ops.numpy.minimum(row, col),
        backend.ops.numpy.maximum(row, col),
    )''',
    ),
    dict(
        name="row_index_matrix_from_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create an `(n, n)` matrix whose entry `(i, j)` equals row index `i` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    2D row-index matrix.",
        ref="np.broadcast_to(np.arange(x.shape[-1], dtype=x.dtype)[:, None], (x.shape[-1], x.shape[-1])).copy()",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: add(expand_dims(arange(n), 1), zeros((1, n))).",
        code='''def _row_index_matrix_from_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "row_index_matrix_from_last"):
        return backend.ops.numpy.row_index_matrix_from_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype=out_dtype)
    return backend.ops.numpy.add(
        backend.ops.numpy.expand_dims(idx, axis=1),
        backend.ops.numpy.zeros((1, n), dtype=out_dtype),
    )''',
    ),
    dict(
        name="col_index_matrix_from_last", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create an `(n, n)` matrix whose entry `(i, j)` equals column index `j` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    2D column-index matrix.",
        ref="np.broadcast_to(np.arange(x.shape[-1], dtype=x.dtype)[None, :], (x.shape[-1], x.shape[-1])).copy()",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: add(zeros((n, 1)), expand_dims(arange(n), 0)).",
        code='''def _col_index_matrix_from_last(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "col_index_matrix_from_last"):
        return backend.ops.numpy.col_index_matrix_from_last(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype=out_dtype)
    return backend.ops.numpy.add(
        backend.ops.numpy.zeros((n, 1), dtype=out_dtype),
        backend.ops.numpy.expand_dims(idx, axis=0),
    )''',
    ),

    # =========================================================================
    # FAMILY B: Integer-safe arithmetic with keyword defaults (30 tasks)
    # =========================================================================
    dict(
        name="add_scaled_int", module="numpy", signature="x, y, k=2, dtype=None", arity=2, domain="any",
        differentiable=True, float_output=False,
        docstring="Compute `x + k * y` preserving result dtype unless `dtype` is given.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    k: Scalar multiplier for `y`.\n    dtype: Optional output dtype.\n\nReturns:\n    Output tensor.",
        ref="(x + 2 * y).astype(np.result_type(x, y))",
        spec="- Dtype: result_type(x, y) when dtype is None.\n"
             "- Composition: add(x, multiply(k, y)).",
        code='''def _add_scaled_int(x, y, k=2, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "add_scaled_int"):
        return backend.ops.numpy.add_scaled_int(x, y, k=k, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    out_dtype = dtypes.result_type(x.dtype, y.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    y = backend.ops.cast(y, out_dtype)
    return backend.ops.numpy.add(x, backend.ops.numpy.multiply(backend.ops.cast(k, out_dtype), y))''',
    ),
    dict(
        name="sub_scaled_int", module="numpy", signature="x, y, k=2, dtype=None", arity=2, domain="any",
        differentiable=True, float_output=False,
        docstring="Compute `x - k * y` preserving result dtype unless `dtype` is given.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    k: Scalar multiplier for `y`.\n    dtype: Optional output dtype.\n\nReturns:\n    Output tensor.",
        ref="(x - 2 * y).astype(np.result_type(x, y))",
        spec="- Dtype: result_type(x, y) when dtype is None.\n"
             "- Composition: subtract(x, multiply(k, y)).",
        code='''def _sub_scaled_int(x, y, k=2, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sub_scaled_int"):
        return backend.ops.numpy.sub_scaled_int(x, y, k=k, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    out_dtype = dtypes.result_type(x.dtype, y.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    y = backend.ops.cast(y, out_dtype)
    return backend.ops.numpy.subtract(x, backend.ops.numpy.multiply(backend.ops.cast(k, out_dtype), y))''',
    ),
    dict(
        name="affine_step_int", module="numpy", signature="x, scale=3, offset=1, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Compute `scale * x + offset` preserving `x.dtype` unless `dtype` is specified.\n\n"
                  "Arguments:\n    x: Input tensor.\n    scale: Multiplier.\n    offset: Additive offset.\n    dtype: Optional output dtype.\n\nReturns:\n    Output tensor.",
        ref="(3 * x + 1).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: add(multiply(x, scale), offset).",
        code='''def _affine_step_int(x, scale=3, offset=1, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "affine_step_int"):
        return backend.ops.numpy.affine_step_int(x, scale=scale, offset=offset, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    return backend.ops.numpy.add(
        backend.ops.numpy.multiply(x, backend.ops.cast(scale, out_dtype)),
        backend.ops.cast(offset, out_dtype),
    )''',
    ),
    dict(
        name="mod_distance_ring", module="numpy", signature="x, y, period=7, dtype=None", arity=2, domain="positive",
        differentiable=False, float_output=False,
        docstring="Circular modular distance `min((x - y) % period, (y - x) % period)` on a ring of size `period`.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    period: Positive modulus.\n    dtype: Optional output dtype.\n\nReturns:\n    Output tensor.",
        ref="np.minimum(np.mod(x - y, 7), np.mod(y - x, 7)).astype(np.result_type(x, y))",
        spec="- Dtype: result_type(x, y) when dtype is None.\n"
             "- Composition: minimum(mod(x - y, period), mod(y - x, period)).",
        code='''def _mod_distance_ring(x, y, period=7, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mod_distance_ring"):
        return backend.ops.numpy.mod_distance_ring(x, y, period=period, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    out_dtype = dtypes.result_type(x.dtype, y.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    y = backend.ops.cast(y, out_dtype)
    p = backend.ops.cast(period, out_dtype)
    d1 = backend.ops.numpy.mod(backend.ops.numpy.subtract(x, y), p)
    d2 = backend.ops.numpy.mod(backend.ops.numpy.subtract(y, x), p)
    return backend.ops.numpy.minimum(d1, d2)''',
    ),
    dict(
        name="mod_add_period", module="numpy", signature="x, y, period=5, dtype=None", arity=2, domain="positive",
        differentiable=False, float_output=False,
        docstring="Modular addition `(x + y) % period`.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    period: Positive modulus.\n    dtype: Optional output dtype.\n\nReturns:\n    Output tensor.",
        ref="np.mod(x + y, 5).astype(np.result_type(x, y))",
        spec="- Dtype: result_type(x, y) when dtype is None.\n"
             "- Composition: mod(add(x, y), period).",
        code='''def _mod_add_period(x, y, period=5, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mod_add_period"):
        return backend.ops.numpy.mod_add_period(x, y, period=period, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    out_dtype = dtypes.result_type(x.dtype, y.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    y = backend.ops.cast(y, out_dtype)
    return backend.ops.numpy.mod(backend.ops.numpy.add(x, y), backend.ops.cast(period, out_dtype))''',
    ),
    dict(
        name="mod_mul_period", module="numpy", signature="x, y, period=5, dtype=None", arity=2, domain="positive",
        differentiable=False, float_output=False,
        docstring="Modular product `(x * y) % period`.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    period: Positive modulus.\n    dtype: Optional output dtype.\n\nReturns:\n    Output tensor.",
        ref="np.mod(x * y, 5).astype(np.result_type(x, y))",
        spec="- Dtype: result_type(x, y) when dtype is None.\n"
             "- Composition: mod(multiply(x, y), period).",
        code='''def _mod_mul_period(x, y, period=5, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mod_mul_period"):
        return backend.ops.numpy.mod_mul_period(x, y, period=period, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    out_dtype = dtypes.result_type(x.dtype, y.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    y = backend.ops.cast(y, out_dtype)
    return backend.ops.numpy.mod(backend.ops.numpy.multiply(x, y), backend.ops.cast(period, out_dtype))''',
    ),
    dict(
        name="remainder_complement", module="numpy", signature="x, step=4, dtype=None", arity=1, domain="positive",
        differentiable=False, float_output=False,
        docstring="Distance up to the next multiple of `step`: `(step - (x % step)) % step`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    step: Positive step size.\n    dtype: Optional output dtype.\n\nReturns:\n    Output tensor.",
        ref="np.mod(4 - np.mod(x, 4), 4).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: mod(subtract(step, mod(x, step)), step).",
        code='''def _remainder_complement(x, step=4, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "remainder_complement"):
        return backend.ops.numpy.remainder_complement(x, step=step, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    s = backend.ops.cast(step, out_dtype)
    return backend.ops.numpy.mod(backend.ops.numpy.subtract(s, backend.ops.numpy.mod(x, s)), s)''',
    ),
    dict(
        name="floor_div_by_const", module="numpy", signature="x, divisor=3, dtype=None", arity=1, domain="positive",
        differentiable=False, float_output=False,
        docstring="Floor-divide `x` by positive constant `divisor`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    divisor: Positive divisor.\n    dtype: Optional output dtype.\n\nReturns:\n    Quotient tensor.",
        ref="np.floor_divide(x, 3).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: floor_divide(x, cast(divisor, out_dtype)).",
        code='''def _floor_div_by_const(x, divisor=3, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "floor_div_by_const"):
        return backend.ops.numpy.floor_div_by_const(x, divisor=divisor, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    return backend.ops.numpy.floor_divide(x, backend.ops.cast(divisor, out_dtype))''',
    ),
    dict(
        name="quotient_diff_rem", module="numpy", signature="x, divisor=4, dtype=None", arity=1, domain="positive",
        differentiable=False, float_output=False,
        docstring="Compute `floor_divide(x, divisor) - mod(x, divisor)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    divisor: Positive divisor.\n    dtype: Optional output dtype.\n\nReturns:\n    Output tensor.",
        ref="(np.floor_divide(x, 4) - np.mod(x, 4)).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: subtract(floor_divide(x, d), mod(x, d)).",
        code='''def _quotient_diff_rem(x, divisor=4, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "quotient_diff_rem"):
        return backend.ops.numpy.quotient_diff_rem(x, divisor=divisor, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    d = backend.ops.cast(divisor, out_dtype)
    return backend.ops.numpy.subtract(
        backend.ops.numpy.floor_divide(x, d),
        backend.ops.numpy.mod(x, d),
    )''',
    ),
    dict(
        name="divisible_indicator_k", module="numpy", signature="x, k=4, dtype=None", arity=1, domain="positive",
        differentiable=False, float_output=False,
        docstring="Return `1` where `x % k == 0` and `0` otherwise.\n\n"
                  "Arguments:\n    x: Input tensor.\n    k: Positive divisor.\n    dtype: Optional output dtype.\n\nReturns:\n    Indicator tensor.",
        ref="(np.mod(x, 4) == 0).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: cast(equal(mod(x, k), 0), out_dtype).",
        code='''def _divisible_indicator_k(x, k=4, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "divisible_indicator_k"):
        return backend.ops.numpy.divisible_indicator_k(x, k=k, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    rem = backend.ops.numpy.mod(x, backend.ops.cast(k, x.dtype))
    return backend.ops.cast(backend.ops.numpy.equal(rem, backend.ops.cast(0, x.dtype)), out_dtype)''',
    ),
    dict(
        name="is_odd_indicator", module="numpy", signature="x, dtype=None", arity=1, domain="positive",
        differentiable=False, float_output=False,
        docstring="Return `1` where `x % 2 == 1` and `0` otherwise.\n\n"
                  "Arguments:\n    x: Input tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    Indicator tensor.",
        ref="(np.mod(x, 2) == 1).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: cast(equal(mod(x, 2), 1), out_dtype).",
        code='''def _is_odd_indicator(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "is_odd_indicator"):
        return backend.ops.numpy.is_odd_indicator(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    rem = backend.ops.numpy.mod(x, backend.ops.cast(2, x.dtype))
    return backend.ops.cast(backend.ops.numpy.equal(rem, backend.ops.cast(1, x.dtype)), out_dtype)''',
    ),
    dict(
        name="centered_poly_quad", module="numpy", signature="x, k=1, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Evaluate `(x - k)^2 + 2 * (x - k) + 1` preserving dtype unless `dtype` is set.\n\n"
                  "Arguments:\n    x: Input tensor.\n    k: Center shift.\n    dtype: Optional output dtype.\n\nReturns:\n    Output tensor.",
        ref="((x - 1) ** 2 + 2 * (x - 1) + 1).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: d = x - k; return d * d + 2 * d + 1.",
        code='''def _centered_poly_quad(x, k=1, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "centered_poly_quad"):
        return backend.ops.numpy.centered_poly_quad(x, k=k, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    d = backend.ops.numpy.subtract(x, backend.ops.cast(k, out_dtype))
    return backend.ops.numpy.add(
        backend.ops.numpy.add(
            backend.ops.numpy.multiply(d, d),
            backend.ops.numpy.multiply(backend.ops.cast(2, out_dtype), d),
        ),
        backend.ops.cast(1, out_dtype),
    )''',
    ),
    dict(
        name="cubic_shifted_int", module="numpy", signature="x, k=1, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Evaluate `x^3 - k * x` preserving dtype unless `dtype` is given.\n\n"
                  "Arguments:\n    x: Input tensor.\n    k: Linear term coefficient.\n    dtype: Optional output dtype.\n\nReturns:\n    Output tensor.",
        ref="(x * x * x - 1 * x).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: subtract(multiply(multiply(x, x), x), multiply(k, x)).",
        code='''def _cubic_shifted_int(x, k=1, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "cubic_shifted_int"):
        return backend.ops.numpy.cubic_shifted_int(x, k=k, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    x3 = backend.ops.numpy.multiply(backend.ops.numpy.multiply(x, x), x)
    return backend.ops.numpy.subtract(x3, backend.ops.numpy.multiply(backend.ops.cast(k, out_dtype), x))''',
    ),
    dict(
        name="octagonal_number", module="numpy", signature="x, dtype=None", arity=1, domain="nonneg",
        differentiable=True, float_output=False,
        docstring="Compute the octagonal number `x * (3 * x - 2)`.\n\n"
                  "Arguments:\n    x: Non-negative input tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    Output tensor.",
        ref="(x * (3 * x - 2)).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: multiply(x, subtract(multiply(3, x), 2)).",
        code='''def _octagonal_number(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "octagonal_number"):
        return backend.ops.numpy.octagonal_number(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    inner = backend.ops.numpy.subtract(
        backend.ops.numpy.multiply(backend.ops.cast(3, out_dtype), x),
        backend.ops.cast(2, out_dtype),
    )
    return backend.ops.numpy.multiply(x, inner)''',
    ),
    dict(
        name="centered_square_number", module="numpy", signature="x, dtype=None", arity=1, domain="nonneg",
        differentiable=True, float_output=False,
        docstring="Compute the centered square number `x^2 + (x - 1)^2`.\n\n"
                  "Arguments:\n    x: Non-negative input tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    Output tensor.",
        ref="(x * x + (x - 1) * (x - 1)).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: add(x * x, (x - 1) * (x - 1)).",
        code='''def _centered_square_number(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "centered_square_number"):
        return backend.ops.numpy.centered_square_number(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    xm1 = backend.ops.numpy.subtract(x, backend.ops.cast(1, out_dtype))
    return backend.ops.numpy.add(
        backend.ops.numpy.multiply(x, x),
        backend.ops.numpy.multiply(xm1, xm1),
    )''',
    ),
    dict(
        name="oblong_number", module="numpy", signature="x, dtype=None", arity=1, domain="nonneg",
        differentiable=True, float_output=False,
        docstring="Compute the pronic (oblong) number `x * (x + 1)`.\n\n"
                  "Arguments:\n    x: Non-negative input tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    Output tensor.",
        ref="(x * (x + 1)).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: multiply(x, add(x, 1)).",
        code='''def _oblong_number(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "oblong_number"):
        return backend.ops.numpy.oblong_number(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    return backend.ops.numpy.multiply(x, backend.ops.numpy.add(x, backend.ops.cast(1, out_dtype)))''',
    ),
    dict(
        name="clamp_range_int", module="numpy", signature="x, low=0, high=5, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Clamp `x` elementwise to `[low, high]` preserving dtype unless `dtype` is set.\n\n"
                  "Arguments:\n    x: Input tensor.\n    low: Lower bound.\n    high: Upper bound.\n    dtype: Optional output dtype.\n\nReturns:\n    Clamped tensor.",
        ref="np.clip(x, 0, 5).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: minimum(maximum(x, low), high).",
        code='''def _clamp_range_int(x, low=0, high=5, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "clamp_range_int"):
        return backend.ops.numpy.clamp_range_int(x, low=low, high=high, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    return backend.ops.numpy.minimum(
        backend.ops.numpy.maximum(x, backend.ops.cast(low, out_dtype)),
        backend.ops.cast(high, out_dtype),
    )''',
    ),
    dict(
        name="abs_sum_pair_int", module="numpy", signature="x, y, dtype=None", arity=2, domain="any",
        differentiable=True, float_output=False,
        docstring="Compute `|x| + |y|` preserving result dtype unless `dtype` is set.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    Output tensor.",
        ref="(np.abs(x) + np.abs(y)).astype(np.result_type(x, y))",
        spec="- Dtype: result_type(x, y) when dtype is None.\n"
             "- Composition: add(abs(x), abs(y)).",
        code='''def _abs_sum_pair_int(x, y, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "abs_sum_pair_int"):
        return backend.ops.numpy.abs_sum_pair_int(x, y, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    out_dtype = dtypes.result_type(x.dtype, y.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    y = backend.ops.cast(y, out_dtype)
    return backend.ops.numpy.add(backend.ops.numpy.abs(x), backend.ops.numpy.abs(y))''',
    ),
    dict(
        name="sq_diff_pair_int", module="numpy", signature="x, y, dtype=None", arity=2, domain="any",
        differentiable=True, float_output=False,
        docstring="Compute `(x - y)^2` preserving result dtype unless `dtype` is set.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    Output tensor.",
        ref="((x - y) * (x - y)).astype(np.result_type(x, y))",
        spec="- Dtype: result_type(x, y) when dtype is None.\n"
             "- Composition: d = subtract(x, y); multiply(d, d).",
        code='''def _sq_diff_pair_int(x, y, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sq_diff_pair_int"):
        return backend.ops.numpy.sq_diff_pair_int(x, y, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    out_dtype = dtypes.result_type(x.dtype, y.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    y = backend.ops.cast(y, out_dtype)
    d = backend.ops.numpy.subtract(x, y)
    return backend.ops.numpy.multiply(d, d)''',
    ),
    dict(
        name="diff_of_squares_int", module="numpy", signature="x, y, dtype=None", arity=2, domain="any",
        differentiable=True, float_output=False,
        docstring="Compute `(x - y) * (x + y)` preserving result dtype unless `dtype` is set.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    Output tensor.",
        ref="((x - y) * (x + y)).astype(np.result_type(x, y))",
        spec="- Dtype: result_type(x, y) when dtype is None.\n"
             "- Composition: multiply(subtract(x, y), add(x, y)).",
        code='''def _diff_of_squares_int(x, y, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "diff_of_squares_int"):
        return backend.ops.numpy.diff_of_squares_int(x, y, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    out_dtype = dtypes.result_type(x.dtype, y.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    y = backend.ops.cast(y, out_dtype)
    return backend.ops.numpy.multiply(
        backend.ops.numpy.subtract(x, y),
        backend.ops.numpy.add(x, y),
    )''',
    ),
    dict(
        name="sum_of_squares_pair_int", module="numpy", signature="x, y, dtype=None", arity=2, domain="any",
        differentiable=True, float_output=False,
        docstring="Compute `x^2 + y^2` preserving result dtype unless `dtype` is set.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    Output tensor.",
        ref="(x * x + y * y).astype(np.result_type(x, y))",
        spec="- Dtype: result_type(x, y) when dtype is None.\n"
             "- Composition: add(multiply(x, x), multiply(y, y)).",
        code='''def _sum_of_squares_pair_int(x, y, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sum_of_squares_pair_int"):
        return backend.ops.numpy.sum_of_squares_pair_int(x, y, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    out_dtype = dtypes.result_type(x.dtype, y.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    y = backend.ops.cast(y, out_dtype)
    return backend.ops.numpy.add(
        backend.ops.numpy.multiply(x, x),
        backend.ops.numpy.multiply(y, y),
    )''',
    ),
    dict(
        name="max_minus_min_pair", module="numpy", signature="x, y, dtype=None", arity=2, domain="any",
        differentiable=True, float_output=False,
        docstring="Compute elementwise `maximum(x, y) - minimum(x, y)`.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    Elementwise spread tensor.",
        ref="(np.maximum(x, y) - np.minimum(x, y)).astype(np.result_type(x, y))",
        spec="- Dtype: result_type(x, y) when dtype is None.\n"
             "- Composition: subtract(maximum(x, y), minimum(x, y)).",
        code='''def _max_minus_min_pair(x, y, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "max_minus_min_pair"):
        return backend.ops.numpy.max_minus_min_pair(x, y, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    out_dtype = dtypes.result_type(x.dtype, y.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    y = backend.ops.cast(y, out_dtype)
    return backend.ops.numpy.subtract(
        backend.ops.numpy.maximum(x, y),
        backend.ops.numpy.minimum(x, y),
    )''',
    ),
    dict(
        name="positive_part_shifted", module="numpy", signature="x, k=1, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Compute `maximum(x - k, 0)` preserving dtype unless `dtype` is set.\n\n"
                  "Arguments:\n    x: Input tensor.\n    k: Threshold shift.\n    dtype: Optional output dtype.\n\nReturns:\n    Output tensor.",
        ref="np.maximum(x - 1, 0).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: maximum(subtract(x, k), 0).",
        code='''def _positive_part_shifted(x, k=1, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "positive_part_shifted"):
        return backend.ops.numpy.positive_part_shifted(x, k=k, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    return backend.ops.numpy.maximum(
        backend.ops.numpy.subtract(x, backend.ops.cast(k, out_dtype)),
        backend.ops.cast(0, out_dtype),
    )''',
    ),
    dict(
        name="negative_part_mag", module="numpy", signature="x, k=0, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Compute `maximum(k - x, 0)` preserving dtype unless `dtype` is set.\n\n"
                  "Arguments:\n    x: Input tensor.\n    k: Threshold shift.\n    dtype: Optional output dtype.\n\nReturns:\n    Output tensor.",
        ref="np.maximum(0 - x, 0).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: maximum(subtract(k, x), 0).",
        code='''def _negative_part_mag(x, k=0, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "negative_part_mag"):
        return backend.ops.numpy.negative_part_mag(x, k=k, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    return backend.ops.numpy.maximum(
        backend.ops.numpy.subtract(backend.ops.cast(k, out_dtype), x),
        backend.ops.cast(0, out_dtype),
    )''',
    ),
    dict(
        name="sign_agreement_pair", module="numpy", signature="x, y, dtype=None", arity=2, domain="any",
        differentiable=False, float_output=False,
        docstring="Return `1` where `x * y > 0` and `0` otherwise.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    Indicator tensor.",
        ref="((x * y) > 0).astype(np.result_type(x, y))",
        spec="- Dtype: result_type(x, y) when dtype is None.\n"
             "- Composition: cast(greater(multiply(x, y), 0), out_dtype).",
        code='''def _sign_agreement_pair(x, y, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sign_agreement_pair"):
        return backend.ops.numpy.sign_agreement_pair(x, y, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    out_dtype = dtypes.result_type(x.dtype, y.dtype) if dtype is None else dtype
    prod = backend.ops.numpy.multiply(backend.ops.cast(x, out_dtype), backend.ops.cast(y, out_dtype))
    return backend.ops.cast(backend.ops.numpy.greater(prod, backend.ops.cast(0, out_dtype)), out_dtype)''',
    ),
    dict(
        name="strict_order_indicator", module="numpy", signature="x, y, k=0, dtype=None", arity=2, domain="any",
        differentiable=False, float_output=False,
        docstring="Return `1` where `x - y > k` and `0` otherwise.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    k: Margin offset.\n    dtype: Optional output dtype.\n\nReturns:\n    Indicator tensor.",
        ref="((x - y) > 0).astype(np.result_type(x, y))",
        spec="- Dtype: result_type(x, y) when dtype is None.\n"
             "- Composition: cast(greater(subtract(x, y), k), out_dtype).",
        code='''def _strict_order_indicator(x, y, k=0, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "strict_order_indicator"):
        return backend.ops.numpy.strict_order_indicator(x, y, k=k, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    out_dtype = dtypes.result_type(x.dtype, y.dtype) if dtype is None else dtype
    diff = backend.ops.numpy.subtract(backend.ops.cast(x, out_dtype), backend.ops.cast(y, out_dtype))
    return backend.ops.cast(backend.ops.numpy.greater(diff, backend.ops.cast(k, out_dtype)), out_dtype)''',
    ),
    dict(
        name="deadzone_shrink_int", module="numpy", signature="x, k=1, dtype=None", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Soft-thresholding `sign(x) * maximum(|x| - k, 0)` preserving dtype unless `dtype` is set.\n\n"
                  "Arguments:\n    x: Input tensor.\n    k: Non-negative deadzone radius.\n    dtype: Optional output dtype.\n\nReturns:\n    Shrunk tensor.",
        ref="(np.sign(x) * np.maximum(np.abs(x) - 1, 0)).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: multiply(sign(x), maximum(subtract(abs(x), k), 0)).",
        code='''def _deadzone_shrink_int(x, k=1, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "deadzone_shrink_int"):
        return backend.ops.numpy.deadzone_shrink_int(x, k=k, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    mag = backend.ops.numpy.maximum(
        backend.ops.numpy.subtract(backend.ops.numpy.abs(x), backend.ops.cast(k, out_dtype)),
        backend.ops.cast(0, out_dtype),
    )
    return backend.ops.numpy.multiply(backend.ops.numpy.sign(x), mag)''',
    ),
    dict(
        name="reflect_into_interval", module="numpy", signature="x, period=6, dtype=None", arity=1, domain="nonneg",
        differentiable=False, float_output=False,
        docstring="Triangle-wave reflection into `[0, period]`: `period - |x % (2 * period) - period|`.\n\n"
                  "Arguments:\n    x: Non-negative input tensor.\n    period: Positive half-period.\n    dtype: Optional output dtype.\n\nReturns:\n    Reflected tensor.",
        ref="(6 - np.abs(np.mod(x, 12) - 6)).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Composition: period - abs(mod(x, 2 * period) - period).",
        code='''def _reflect_into_interval(x, period=6, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "reflect_into_interval"):
        return backend.ops.numpy.reflect_into_interval(x, period=period, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    p = backend.ops.cast(period, out_dtype)
    two_p = backend.ops.cast(2 * period, out_dtype)
    r = backend.ops.numpy.mod(x, two_p)
    return backend.ops.numpy.subtract(p, backend.ops.numpy.abs(backend.ops.numpy.subtract(r, p)))''',
    ),
    dict(
        name="weighted_pair_sum_int", module="numpy", signature="x, y, wx=2, wy=3, dtype=None", arity=2, domain="any",
        differentiable=True, float_output=False,
        docstring="Compute `wx * x + wy * y` preserving result dtype unless `dtype` is given.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    wx: Weight on `x`.\n    wy: Weight on `y`.\n    dtype: Optional output dtype.\n\nReturns:\n    Weighted sum tensor.",
        ref="(2 * x + 3 * y).astype(np.result_type(x, y))",
        spec="- Dtype: result_type(x, y) when dtype is None.\n"
             "- Composition: add(multiply(wx, x), multiply(wy, y)).",
        code='''def _weighted_pair_sum_int(x, y, wx=2, wy=3, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "weighted_pair_sum_int"):
        return backend.ops.numpy.weighted_pair_sum_int(x, y, wx=wx, wy=wy, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    out_dtype = dtypes.result_type(x.dtype, y.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    y = backend.ops.cast(y, out_dtype)
    return backend.ops.numpy.add(
        backend.ops.numpy.multiply(backend.ops.cast(wx, out_dtype), x),
        backend.ops.numpy.multiply(backend.ops.cast(wy, out_dtype), y),
    )''',
    ),
    dict(
        name="floor_half_sum_pair", module="numpy", signature="x, y, dtype=None", arity=2, domain="positive",
        differentiable=False, float_output=False,
        docstring="Compute integer midpoint `floor_divide(x + y, 2)` preserving result dtype unless `dtype` is given.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    Midpoint tensor.",
        ref="np.floor_divide(x + y, 2).astype(np.result_type(x, y))",
        spec="- Dtype: result_type(x, y) when dtype is None.\n"
             "- Composition: floor_divide(add(x, y), 2).",
        code='''def _floor_half_sum_pair(x, y, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "floor_half_sum_pair"):
        return backend.ops.numpy.floor_half_sum_pair(x, y, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    out_dtype = dtypes.result_type(x.dtype, y.dtype) if dtype is None else dtype
    x = backend.ops.cast(x, out_dtype)
    y = backend.ops.cast(y, out_dtype)
    return backend.ops.numpy.floor_divide(
        backend.ops.numpy.add(x, y),
        backend.ops.cast(2, out_dtype),
    )''',
    ),
]
