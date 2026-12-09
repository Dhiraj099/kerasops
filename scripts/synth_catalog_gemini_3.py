"""Curated synthetic Keras 3 backend-agnostic op catalog — Part 3 (50 tasks).

Contains:
  - Family 3 (Part B): Shape & layout ops (12 tasks)
  - Family 4: NN math — activations & losses with module="nn" (38 tasks)
"""

TASKS = [
    # =========================================================================
    # FAMILY 3 (Part B): Shape & Layout Ops (12 tasks)
    # =========================================================================
    dict(
        name="stack_pair_last", module="numpy", signature="x, y", arity=2, domain="any",
        differentiable=True, float_output=False,
        docstring="Stack two same-shape tensors `x` and `y` along a new trailing axis.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n\nReturns:\n    Stacked tensor with trailing dim 2.",
        ref="np.stack([x, y], axis=-1)",
        spec="- Dtype: result_type(x, y), preserving integer and float dtypes.\n"
             "- Composition: casts both inputs to common dtype and stacks along axis=-1.",
        code='''def _stack_pair_last(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "stack_pair_last"):
        return backend.ops.numpy.stack_pair_last(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.result_type(x.dtype, y.dtype)
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    return backend.ops.numpy.stack([x, y], axis=-1)''',
    ),
    dict(
        name="stack_pair_first", module="numpy", signature="x, y", arity=2, domain="any",
        differentiable=True, float_output=False,
        docstring="Stack two same-shape tensors `x` and `y` along a new leading axis 0.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n\nReturns:\n    Stacked tensor with leading dim 2.",
        ref="np.stack([x, y], axis=0)",
        spec="- Dtype: result_type(x, y), preserving integer and float dtypes.\n"
             "- Composition: casts both inputs to common dtype and stacks along axis=0.",
        code='''def _stack_pair_first(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "stack_pair_first"):
        return backend.ops.numpy.stack_pair_first(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.result_type(x.dtype, y.dtype)
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    return backend.ops.numpy.stack([x, y], axis=0)''',
    ),
    dict(
        name="prepend_zeros_last", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Prepend a column of zeros along the last axis (`[0, x]`).\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Tensor with last dim increased by 1.",
        ref="np.concatenate([np.zeros(x.shape[:-1] + (1,), dtype=x.dtype), x], axis=-1)",
        spec="- Dtype: matches x.dtype via zeros_like(x[..., :1]).\n"
             "- Shapes: symbolic-safe via zeros_like(x[..., :1]) + concatenate.",
        code='''def _prepend_zeros_last(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "prepend_zeros_last"):
        return backend.ops.numpy.prepend_zeros_last(x)
    x = backend.ops.convert_to_tensor(x)
    zeros_col = backend.ops.numpy.zeros_like(x[..., :1])
    return backend.ops.numpy.concatenate([zeros_col, x], axis=-1)''',
    ),
    dict(
        name="append_zeros_last", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Append a column of zeros along the last axis (`[x, 0]`).\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Tensor with last dim increased by 1.",
        ref="np.concatenate([x, np.zeros(x.shape[:-1] + (1,), dtype=x.dtype)], axis=-1)",
        spec="- Dtype: matches x.dtype via zeros_like(x[..., :1]).\n"
             "- Shapes: symbolic-safe via zeros_like(x[..., :1]) + concatenate.",
        code='''def _append_zeros_last(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "append_zeros_last"):
        return backend.ops.numpy.append_zeros_last(x)
    x = backend.ops.convert_to_tensor(x)
    zeros_col = backend.ops.numpy.zeros_like(x[..., :1])
    return backend.ops.numpy.concatenate([x, zeros_col], axis=-1)''',
    ),
    dict(
        name="pad_mirror_last_1", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Symmetric-mirror pad the last axis by 1 element on each side (`[x[1], x..., x[-2]]`).\n\n"
                  "Arguments:\n    x: Input tensor with last dim >= 2.\n\nReturns:\n    Mirror-padded tensor.",
        ref="np.concatenate([x[..., 1:2], x, x[..., -2:-1]], axis=-1)",
        spec="- Dtype: preserved directly by concatenate.\n"
             "- Shapes: slices x[..., 1:2] and x[..., -2:-1] and concatenates along axis=-1.",
        code='''def _pad_mirror_last_1(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "pad_mirror_last_1"):
        return backend.ops.numpy.pad_mirror_last_1(x)
    x = backend.ops.convert_to_tensor(x)
    return backend.ops.numpy.concatenate([x[..., 1:2], x, x[..., -2:-1]], axis=-1)''',
    ),
    dict(
        name="circular_pad_last_1", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Wrap/circular pad the last axis by 1 element on each side (`[x[-1], x..., x[0]]`).\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Circularly padded tensor.",
        ref="np.concatenate([x[..., -1:], x, x[..., :1]], axis=-1)",
        spec="- Dtype: preserved directly by concatenate.\n"
             "- Shapes: concatenates x[..., -1:], x, x[..., :1] along axis=-1.",
        code='''def _circular_pad_last_1(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "circular_pad_last_1"):
        return backend.ops.numpy.circular_pad_last_1(x)
    x = backend.ops.convert_to_tensor(x)
    return backend.ops.numpy.concatenate([x[..., -1:], x, x[..., :1]], axis=-1)''',
    ),
    dict(
        name="reverse_first_axis", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Reverse elements along axis 0.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Reversed tensor.",
        ref="np.flip(x, axis=0)",
        spec="- Dtype: preserved directly by flip.\n"
             "- Composition: delegates to backend.ops.numpy.flip(x, axis=0).",
        code='''def _reverse_first_axis(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "reverse_first_axis"):
        return backend.ops.numpy.reverse_first_axis(x)
    x = backend.ops.convert_to_tensor(x)
    return backend.ops.numpy.flip(x, axis=0)''',
    ),
    dict(
        name="row_linf_normalize", module="numpy", signature="x, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="L-infinity normalize slices along `axis` (`x / max(|x|)`), returning `0` on zero slices.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to normalize.\n\nReturns:\n    Normalized tensor in [-1, 1].",
        ref="(lambda a: (lambda m: np.where(m == 0, 0.0, a / np.where(m == 0, 1.0, m)))(np.max(np.abs(a), axis=-1, keepdims=True)))(x.astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: double where masks zero max-abs norm to 1 before dividing, returning 0 on zero slices.",
        code='''def _row_linf_normalize(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "row_linf_normalize"):
        return backend.ops.numpy.row_linf_normalize(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    m = backend.ops.numpy.max(backend.ops.numpy.abs(x), axis=axis, keepdims=True)
    is_zero = backend.ops.numpy.equal(m, backend.ops.cast(0.0, dtype))
    safe_m = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(m), m)
    out = backend.ops.numpy.divide(x, safe_m)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(out), out)''',
        naive_code='''def _row_linf_normalize(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "row_linf_normalize"):
        return backend.ops.numpy.row_linf_normalize(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    m = backend.ops.numpy.max(backend.ops.numpy.abs(x), axis=axis, keepdims=True)
    return backend.ops.numpy.where(backend.ops.numpy.equal(m, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(x), backend.ops.numpy.divide(x, m))''',
    ),
    dict(
        name="row_rms_normalize", module="numpy", signature="x, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="RMS-normalize slices along `axis` (`x / sqrt(mean(x**2))`), returning `0` on zero slices.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to normalize.\n\nReturns:\n    RMS-normalized tensor.",
        ref="(lambda a: (lambda ms: np.where(ms == 0, 0.0, a / np.sqrt(np.where(ms == 0, 1.0, ms))))(np.mean(np.square(a), axis=-1, keepdims=True)))(x.astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: double where masks zero mean-square to 1 before sqrt and division, returning 0 on zero slices.",
        code='''def _row_rms_normalize(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "row_rms_normalize"):
        return backend.ops.numpy.row_rms_normalize(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    ms = backend.ops.numpy.mean(backend.ops.numpy.square(x), axis=axis, keepdims=True)
    is_zero = backend.ops.numpy.equal(ms, backend.ops.cast(0.0, dtype))
    safe_ms = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(ms), ms)
    out = backend.ops.numpy.divide(x, backend.ops.numpy.sqrt(safe_ms))
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(out), out)''',
        naive_code='''def _row_rms_normalize(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "row_rms_normalize"):
        return backend.ops.numpy.row_rms_normalize(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    r = backend.ops.numpy.sqrt(backend.ops.numpy.mean(backend.ops.numpy.square(x), axis=axis, keepdims=True))
    return backend.ops.numpy.where(backend.ops.numpy.equal(r, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(x), backend.ops.numpy.divide(x, r))''',
    ),
    dict(
        name="row_prob_normalize", module="numpy", signature="x, axis=-1", arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Normalize non-negative slices along `axis` to sum to 1, returning `0` on all-zero slices.\n\n"
                  "Arguments:\n    x: Non-negative tensor.\n    axis: Axis to normalize.\n\nReturns:\n    Normalized tensor.",
        ref="(lambda a: (lambda s: np.where(s == 0, 0.0, a / np.where(s == 0, 1.0, s)))(np.sum(a, axis=-1, keepdims=True)))(x.astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: double where masks zero sum to 1 before dividing, returning 0 on all-zero slices.",
        code='''def _row_prob_normalize(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "row_prob_normalize"):
        return backend.ops.numpy.row_prob_normalize(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    s = backend.ops.numpy.sum(x, axis=axis, keepdims=True)
    is_zero = backend.ops.numpy.equal(s, backend.ops.cast(0.0, dtype))
    safe_s = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(s), s)
    out = backend.ops.numpy.divide(x, safe_s)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(out), out)''',
        naive_code='''def _row_prob_normalize(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "row_prob_normalize"):
        return backend.ops.numpy.row_prob_normalize(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    s = backend.ops.numpy.sum(x, axis=axis, keepdims=True)
    return backend.ops.numpy.where(backend.ops.numpy.equal(s, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(x), backend.ops.numpy.divide(x, s))''',
    ),
    dict(
        name="outer_prod_last", module="numpy", signature="x, y", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Batched outer product along the last axis: `out[..., i, j] = x[..., i] * y[..., j]`.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n\nReturns:\n    Tensor with trailing shape `(..., n, m)`.",
        ref="(x.astype(np.result_type(x, y, np.float32))[..., :, None] * y.astype(np.result_type(x, y, np.float32))[..., None, :]).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Shapes: expand_dims(x, -1) * expand_dims(y, -2) works on any rank >= 1.",
        code='''def _outer_prod_last(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "outer_prod_last"):
        return backend.ops.numpy.outer_prod_last(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    return backend.ops.numpy.multiply(
        backend.ops.numpy.expand_dims(x, axis=-1),
        backend.ops.numpy.expand_dims(y, axis=-2),
    )''',
    ),
    dict(
        name="project_onto_axis", module="numpy", signature="x, y, axis=-1", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Orthogonal projection of `x` onto `y` along `axis`: `(dot(x, y) / dot(y, y)) * y`, returning `0` when `y == 0`.\n\n"
                  "Arguments:\n    x: Vector tensor to project.\n    y: Target direction tensor.\n    axis: Axis to project along.\n\nReturns:\n    Projected tensor.",
        ref="(lambda a, b: (lambda yy, xy: np.where(yy == 0, 0.0, (xy / np.where(yy == 0, 1.0, yy)) * b))(np.sum(b * b, axis=-1, keepdims=True), np.sum(a * b, axis=-1, keepdims=True)))(x.astype(np.result_type(x, y, np.float32)), y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Autodiff: double where guards dot(y, y) == 0 before dividing, returning 0 on zero direction slices.",
        code='''def _project_onto_axis(x, y, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "project_onto_axis"):
        return backend.ops.numpy.project_onto_axis(x, y, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    xy = backend.ops.numpy.sum(backend.ops.numpy.multiply(x, y), axis=axis, keepdims=True)
    yy = backend.ops.numpy.sum(backend.ops.numpy.square(y), axis=axis, keepdims=True)
    is_zero = backend.ops.numpy.equal(yy, backend.ops.cast(0.0, dtype))
    safe_yy = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(yy), yy)
    proj = backend.ops.numpy.multiply(backend.ops.numpy.divide(xy, safe_yy), y)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(proj), proj)''',
        naive_code='''def _project_onto_axis(x, y, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "project_onto_axis"):
        return backend.ops.numpy.project_onto_axis(x, y, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    xy = backend.ops.numpy.sum(backend.ops.numpy.multiply(x, y), axis=axis, keepdims=True)
    yy = backend.ops.numpy.sum(backend.ops.numpy.square(y), axis=axis, keepdims=True)
    return backend.ops.numpy.where(backend.ops.numpy.equal(yy, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(y), backend.ops.numpy.multiply(backend.ops.numpy.divide(xy, yy), y))''',
    ),

    # =========================================================================
    # FAMILY 4: NN Math — Activations & Losses with module="nn" (38 tasks)
    # =========================================================================
    dict(
        name="bent_identity", module="nn", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Bent Identity activation `(sqrt(x**2 + 1) - 1) / 2 + x`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Activated tensor.",
        ref="(0.5 * (np.sqrt(np.square(x.astype(np.result_type(x, np.float32))) + 1.0) - 1.0) + x.astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: 0.5 * (sqrt(x**2 + 1) - 1) + x, smooth everywhere.",
        code='''def _bent_identity(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "bent_identity"):
        return backend.ops.nn.bent_identity(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    one = backend.ops.cast(1.0, dtype)
    half = backend.ops.cast(0.5, dtype)
    rad = backend.ops.numpy.sqrt(backend.ops.numpy.add(backend.ops.numpy.square(x), one))
    return backend.ops.numpy.add(backend.ops.numpy.multiply(half, backend.ops.numpy.subtract(rad, one)), x)''',
    ),
    dict(
        name="isru_act", module="nn", signature="x, alpha=1.0", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Inverse Square Root Unit (ISRU) activation `x / sqrt(1 + alpha * x**2)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    alpha: Positive scale.\n\nReturns:\n    Activated tensor in (-1/sqrt(alpha), 1/sqrt(alpha)).",
        ref="np.where(np.isinf(x), np.sign(x), x / np.sqrt(1.0 + np.square(x))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Edges: guards +/-inf with double where so inf / inf does not produce NaN.",
        code='''def _isru_act(x, alpha=1.0):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "isru_act"):
        return backend.ops.nn.isru_act(x, alpha=alpha)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    a = backend.ops.cast(alpha, dtype)
    one = backend.ops.cast(1.0, dtype)
    inf_mask = backend.ops.numpy.isinf(x)
    safe_x = backend.ops.numpy.where(inf_mask, backend.ops.numpy.zeros_like(x), x)
    val = backend.ops.numpy.divide(
        safe_x, backend.ops.numpy.sqrt(backend.ops.numpy.add(one, backend.ops.numpy.multiply(a, backend.ops.numpy.square(safe_x))))
    )
    lim = backend.ops.numpy.divide(backend.ops.numpy.sign(x), backend.ops.numpy.sqrt(a))
    return backend.ops.numpy.where(inf_mask, lim, val)''',
        naive_code='''def _isru_act(x, alpha=1.0):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "isru_act"):
        return backend.ops.nn.isru_act(x, alpha=alpha)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    a = backend.ops.cast(alpha, dtype)
    return backend.ops.numpy.divide(x, backend.ops.numpy.sqrt(backend.ops.numpy.add(backend.ops.cast(1.0, dtype), backend.ops.numpy.multiply(a, backend.ops.numpy.square(x)))))''',
    ),
    dict(
        name="isrlu_act", module="nn", signature="x, alpha=1.0", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Inverse Square Root Linear Unit (ISRLU): `x` for `x >= 0`, else `x / sqrt(1 + alpha * x**2)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    alpha: Positive scale.\n\nReturns:\n    Activated tensor.",
        ref="np.where(x >= 0, x, np.where(np.isinf(x), -1.0, x / np.sqrt(1.0 + np.square(np.where(np.isinf(x), 0.0, x))))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Edges: guards -inf in negative branch with double where to return -1/sqrt(alpha) without NaN.",
        code='''def _isrlu_act(x, alpha=1.0):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "isrlu_act"):
        return backend.ops.nn.isrlu_act(x, alpha=alpha)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    zero = backend.ops.cast(0.0, dtype)
    one = backend.ops.cast(1.0, dtype)
    a = backend.ops.cast(alpha, dtype)
    neg_inf = backend.ops.numpy.isneginf(x)
    safe_x = backend.ops.numpy.where(neg_inf, backend.ops.numpy.zeros_like(x), x)
    neg_branch = backend.ops.numpy.divide(
        safe_x, backend.ops.numpy.sqrt(backend.ops.numpy.add(one, backend.ops.numpy.multiply(a, backend.ops.numpy.square(safe_x))))
    )
    neg_branch = backend.ops.numpy.where(neg_inf, backend.ops.numpy.negative(backend.ops.numpy.divide(one, backend.ops.numpy.sqrt(a))), neg_branch)
    return backend.ops.numpy.where(backend.ops.numpy.greater_equal(x, zero), x, neg_branch)''',
        naive_code='''def _isrlu_act(x, alpha=1.0):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "isrlu_act"):
        return backend.ops.nn.isrlu_act(x, alpha=alpha)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    neg = backend.ops.numpy.divide(x, backend.ops.numpy.sqrt(backend.ops.numpy.add(backend.ops.cast(1.0, dtype), backend.ops.numpy.multiply(backend.ops.cast(alpha, dtype), backend.ops.numpy.square(x)))))
    return backend.ops.numpy.where(backend.ops.numpy.greater_equal(x, backend.ops.cast(0.0, dtype)), x, neg)''',
    ),
    dict(
        name="tanhexp_act", module="nn", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="TanhExp activation `x * tanh(exp(x))`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Activated tensor.",
        ref="np.where(np.isneginf(x), 0.0, x * np.tanh(np.exp(np.minimum(x, 20.0)))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Edges: clamps exponent at 20 (where tanh(exp(20)) == 1 in float32) and guards -inf * 0 -> 0 with double where.",
        code='''def _tanhexp_act(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "tanhexp_act"):
        return backend.ops.nn.tanhexp_act(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    neg_inf = backend.ops.numpy.isneginf(x)
    safe_x = backend.ops.numpy.where(neg_inf, backend.ops.numpy.zeros_like(x), x)
    clamped = backend.ops.numpy.minimum(safe_x, backend.ops.cast(20.0, dtype))
    val = backend.ops.numpy.multiply(safe_x, backend.ops.numpy.tanh(backend.ops.numpy.exp(clamped)))
    return backend.ops.numpy.where(neg_inf, backend.ops.numpy.zeros_like(val), val)''',
        naive_code='''def _tanhexp_act(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "tanhexp_act"):
        return backend.ops.nn.tanhexp_act(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.multiply(x, backend.ops.numpy.tanh(backend.ops.numpy.exp(x)))''',
    ),
    dict(
        name="serf_act", module="nn", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Smooth non-monotonic activation `x * tanh(log1p(exp(x)))` (Mish/SERF-style using stable softplus).\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Activated tensor.",
        ref="np.where(np.isneginf(x), 0.0, x * np.tanh(np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x))))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Stability: uses overflow-safe softplus max(x, 0) + log1p(exp(-|x|)) and guards -inf * 0 -> 0 with double where.",
        code='''def _serf_act(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "serf_act"):
        return backend.ops.nn.serf_act(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    zero = backend.ops.cast(0.0, dtype)
    neg_inf = backend.ops.numpy.isneginf(x)
    safe_x = backend.ops.numpy.where(neg_inf, backend.ops.numpy.zeros_like(x), x)
    sp_x = backend.ops.numpy.add(
        backend.ops.numpy.maximum(safe_x, zero),
        backend.ops.numpy.log1p(backend.ops.numpy.exp(backend.ops.numpy.negative(backend.ops.numpy.abs(safe_x)))),
    )
    val = backend.ops.numpy.multiply(safe_x, backend.ops.numpy.tanh(sp_x))
    return backend.ops.numpy.where(neg_inf, backend.ops.numpy.zeros_like(val), val)''',
        naive_code='''def _serf_act(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "serf_act"):
        return backend.ops.nn.serf_act(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.multiply(x, backend.ops.numpy.tanh(backend.ops.numpy.log1p(backend.ops.numpy.exp(x))))''',
    ),
    dict(
        name="lisht_act", module="nn", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="LiSHT (Linearly Scaled Hyperbolic Tangent) activation `x * tanh(x)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Non-negative activated tensor.",
        ref="(x.astype(np.result_type(x, np.float32)) * np.tanh(x.astype(np.result_type(x, np.float32)))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: elementwise x * tanh(x).",
        code='''def _lisht_act(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "lisht_act"):
        return backend.ops.nn.lisht_act(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.multiply(x, backend.ops.numpy.tanh(x))''',
    ),
    dict(
        name="elliott_act", module="nn", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Elliott symmetric sigmoid `x / (1 + |x|)` (softsign) shifted to `(0, 1)`: `0.5 * x / (1 + |x|) + 0.5`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Activated tensor in [0, 1].",
        ref="np.where(np.isinf(x), np.where(x > 0, 1.0, 0.0), 0.5 * x / (1.0 + np.abs(x)) + 0.5).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Edges: guards +/-inf with double where so inf / inf does not produce NaN.",
        code='''def _elliott_act(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "elliott_act"):
        return backend.ops.nn.elliott_act(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    half = backend.ops.cast(0.5, dtype)
    one = backend.ops.cast(1.0, dtype)
    zero = backend.ops.cast(0.0, dtype)
    inf_mask = backend.ops.numpy.isinf(x)
    safe_x = backend.ops.numpy.where(inf_mask, backend.ops.numpy.zeros_like(x), x)
    val = backend.ops.numpy.add(
        backend.ops.numpy.divide(backend.ops.numpy.multiply(half, safe_x), backend.ops.numpy.add(one, backend.ops.numpy.abs(safe_x))),
        half,
    )
    inf_val = backend.ops.numpy.where(backend.ops.numpy.greater(x, zero), backend.ops.numpy.ones_like(val), backend.ops.numpy.zeros_like(val))
    return backend.ops.numpy.where(inf_mask, inf_val, val)''',
        naive_code='''def _elliott_act(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "elliott_act"):
        return backend.ops.nn.elliott_act(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    half = backend.ops.cast(0.5, dtype)
    return backend.ops.numpy.add(backend.ops.numpy.divide(backend.ops.numpy.multiply(half, x), backend.ops.numpy.add(backend.ops.cast(1.0, dtype), backend.ops.numpy.abs(x))), half)''',
    ),
    dict(
        name="lecun_tanh_act", module="nn", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="LeCun scaled tanh activation `1.7159 * tanh((2/3) * x)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Activated tensor.",
        ref="(1.7159 * np.tanh((2.0 / 3.0) * x.astype(np.result_type(x, np.float32)))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: 1.7159 * tanh((2/3) * x) with dtype-cast constants.",
        code='''def _lecun_tanh_act(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "lecun_tanh_act"):
        return backend.ops.nn.lecun_tanh_act(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    a = backend.ops.cast(1.7159, dtype)
    b = backend.ops.cast(2.0 / 3.0, dtype)
    return backend.ops.numpy.multiply(a, backend.ops.numpy.tanh(backend.ops.numpy.multiply(b, x)))''',
    ),
    dict(
        name="squared_relu_act", module="nn", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Squared ReLU activation `max(x, 0)**2` (So et al., Primer).\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Activated tensor.",
        ref="np.square(np.maximum(x.astype(np.result_type(x, np.float32)), 0.0)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: square(maximum(x, 0)).",
        code='''def _squared_relu_act(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "squared_relu_act"):
        return backend.ops.nn.squared_relu_act(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.square(backend.ops.numpy.maximum(x, backend.ops.cast(0.0, dtype)))''',
    ),
    dict(
        name="cubed_relu_act", module="nn", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Cubed ReLU activation `max(x, 0)**3`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Activated tensor.",
        ref="np.power(np.maximum(x.astype(np.result_type(x, np.float32)), 0.0), 3).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: r = maximum(x, 0); returns r * r * r.",
        code='''def _cubed_relu_act(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "cubed_relu_act"):
        return backend.ops.nn.cubed_relu_act(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    r = backend.ops.numpy.maximum(x, backend.ops.cast(0.0, dtype))
    return backend.ops.numpy.multiply(backend.ops.numpy.square(r), r)''',
    ),
    dict(
        name="shifted_softplus_act", module="nn", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Shifted softplus `log(0.5 * exp(x) + 0.5) = softplus(x) - log(2)` (SchNet activation, 0 at x=0).\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Activated tensor.",
        ref="(np.maximum(x.astype(np.result_type(x, np.float32)), 0.0) + np.log1p(np.exp(-np.abs(x.astype(np.result_type(x, np.float32))))) - np.log(2.0)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Stability: max(x, 0) + log1p(exp(-|x|)) - log(2) avoids overflow for large positive x.",
        code='''def _shifted_softplus_act(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "shifted_softplus_act"):
        return backend.ops.nn.shifted_softplus_act(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    zero = backend.ops.cast(0.0, dtype)
    log2 = backend.ops.cast(python_math.log(2.0), dtype)
    sp_x = backend.ops.numpy.add(
        backend.ops.numpy.maximum(x, zero),
        backend.ops.numpy.log1p(backend.ops.numpy.exp(backend.ops.numpy.negative(backend.ops.numpy.abs(x)))),
    )
    return backend.ops.numpy.subtract(sp_x, log2)''',
        naive_code='''def _shifted_softplus_act(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "shifted_softplus_act"):
        return backend.ops.nn.shifted_softplus_act(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.subtract(backend.ops.numpy.log1p(backend.ops.numpy.exp(x)), backend.ops.cast(python_math.log(2.0), dtype))''',
    ),
    dict(
        name="bipolar_sigmoid_act", module="nn", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Bipolar sigmoid `(1 - exp(-x)) / (1 + exp(-x)) = tanh(x / 2)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Activated tensor in [-1, 1].",
        ref="np.tanh(0.5 * x.astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Stability: uses tanh(0.5 * x) to avoid exp(-x) overflow for large negative x.",
        code='''def _bipolar_sigmoid_act(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "bipolar_sigmoid_act"):
        return backend.ops.nn.bipolar_sigmoid_act(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.tanh(backend.ops.numpy.multiply(backend.ops.cast(0.5, dtype), x))''',
        naive_code='''def _bipolar_sigmoid_act(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "bipolar_sigmoid_act"):
        return backend.ops.nn.bipolar_sigmoid_act(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    e = backend.ops.numpy.exp(backend.ops.numpy.negative(x))
    one = backend.ops.cast(1.0, dtype)
    return backend.ops.numpy.divide(backend.ops.numpy.subtract(one, e), backend.ops.numpy.add(one, e))''',
    ),
    dict(
        name="hard_mish_act", module="nn", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Hard-Mish activation: `0` for `x <= -2`, `0.5 * x * (x + 2)` for `-2 < x < 0`, else `x`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Activated tensor.",
        ref="np.where(x <= -2.0, 0.0, np.where(x < 0.0, 0.5 * x * (x + 2.0), x)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Edges: guards -inf in quadratic branch via double where so -inf * -inf does not contaminate gradients.",
        code='''def _hard_mish_act(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "hard_mish_act"):
        return backend.ops.nn.hard_mish_act(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    zero = backend.ops.cast(0.0, dtype)
    two = backend.ops.cast(2.0, dtype)
    neg_two = backend.ops.cast(-2.0, dtype)
    half = backend.ops.cast(0.5, dtype)
    mid_mask = backend.ops.numpy.logical_and(
        backend.ops.numpy.greater(x, neg_two), backend.ops.numpy.less(x, zero)
    )
    safe_mid = backend.ops.numpy.where(mid_mask, x, backend.ops.numpy.zeros_like(x))
    mid_val = backend.ops.numpy.multiply(half, backend.ops.numpy.multiply(safe_mid, backend.ops.numpy.add(safe_mid, two)))
    return backend.ops.numpy.where(
        backend.ops.numpy.less_equal(x, neg_two),
        backend.ops.numpy.zeros_like(x),
        backend.ops.numpy.where(mid_mask, mid_val, x),
    )''',
        naive_code='''def _hard_mish_act(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "hard_mish_act"):
        return backend.ops.nn.hard_mish_act(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    mid = backend.ops.numpy.multiply(backend.ops.cast(0.5, dtype), backend.ops.numpy.multiply(x, backend.ops.numpy.add(x, backend.ops.cast(2.0, dtype))))
    return backend.ops.numpy.where(backend.ops.numpy.less_equal(x, backend.ops.cast(-2.0, dtype)), backend.ops.numpy.zeros_like(x), backend.ops.numpy.where(backend.ops.numpy.less(x, backend.ops.cast(0.0, dtype)), mid, x))''',
    ),
    dict(
        name="swish_beta2_act", module="nn", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Swish activation with beta=2: `x * sigmoid(2 * x)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Activated tensor.",
        ref="np.where(np.isneginf(x), 0.0, x / (1.0 + np.exp(-2.0 * np.where(np.isneginf(x), 0.0, x)))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Stability: computes sigmoid(2x) via 0.5 * (1 + tanh(x)) and guards -inf * 0 -> 0 with double where.",
        code='''def _swish_beta2_act(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "swish_beta2_act"):
        return backend.ops.nn.swish_beta2_act(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    neg_inf = backend.ops.numpy.isneginf(x)
    safe_x = backend.ops.numpy.where(neg_inf, backend.ops.numpy.zeros_like(x), x)
    sig2 = backend.ops.numpy.multiply(backend.ops.cast(0.5, dtype), backend.ops.numpy.add(backend.ops.cast(1.0, dtype), backend.ops.numpy.tanh(safe_x)))
    val = backend.ops.numpy.multiply(safe_x, sig2)
    return backend.ops.numpy.where(neg_inf, backend.ops.numpy.zeros_like(val), val)''',
        naive_code='''def _swish_beta2_act(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "swish_beta2_act"):
        return backend.ops.nn.swish_beta2_act(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.divide(x, backend.ops.numpy.add(backend.ops.cast(1.0, dtype), backend.ops.numpy.exp(backend.ops.numpy.multiply(backend.ops.cast(-2.0, dtype), x))))''',
    ),
    dict(
        name="aranda_ordaz_act", module="nn", signature="x, lmbda=2.0", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Aranda-Ordaz asymmetric activation `1 - (1 + lmbda * exp(x))**(-1 / lmbda)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    lmbda: Positive asymmetry parameter.\n\nReturns:\n    Activated tensor in [0, 1].",
        ref="np.where(x > 20.0, 1.0, 1.0 - np.power(1.0 + 2.0 * np.exp(np.minimum(x, 20.0)), -0.5)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Stability: clamps x at 20 before exp to prevent overflow at +inf, mapping x > 20 to 1.",
        code='''def _aranda_ordaz_act(x, lmbda=2.0):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "aranda_ordaz_act"):
        return backend.ops.nn.aranda_ordaz_act(x, lmbda=lmbda)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    one = backend.ops.cast(1.0, dtype)
    lam = backend.ops.cast(lmbda, dtype)
    hi = backend.ops.numpy.greater(x, backend.ops.cast(20.0, dtype))
    safe_x = backend.ops.numpy.where(hi, backend.ops.numpy.zeros_like(x), x)
    base = backend.ops.numpy.add(one, backend.ops.numpy.multiply(lam, backend.ops.numpy.exp(safe_x)))
    val = backend.ops.numpy.subtract(one, backend.ops.numpy.power(base, backend.ops.numpy.negative(backend.ops.numpy.divide(one, lam))))
    return backend.ops.numpy.where(hi, backend.ops.numpy.ones_like(val), val)''',
        naive_code='''def _aranda_ordaz_act(x, lmbda=2.0):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "aranda_ordaz_act"):
        return backend.ops.nn.aranda_ordaz_act(x, lmbda=lmbda)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    one = backend.ops.cast(1.0, dtype)
    lam = backend.ops.cast(lmbda, dtype)
    return backend.ops.numpy.subtract(one, backend.ops.numpy.power(backend.ops.numpy.add(one, backend.ops.numpy.multiply(lam, backend.ops.numpy.exp(x))), backend.ops.numpy.negative(backend.ops.numpy.divide(one, lam))))''',
    ),
    dict(
        name="thresholded_relu_1", module="nn", signature="x, theta=1.0", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Thresholded ReLU: `x` if `x > theta`, else `0`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    theta: Threshold scalar.\n\nReturns:\n    Activated tensor.",
        ref="np.where(x > 1.0, x, 0.0).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: where(x > theta, x, zeros_like(x)).",
        code='''def _thresholded_relu_1(x, theta=1.0):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "thresholded_relu_1"):
        return backend.ops.nn.thresholded_relu_1(x, theta=theta)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.where(
        backend.ops.numpy.greater(x, backend.ops.cast(theta, dtype)),
        x,
        backend.ops.numpy.zeros_like(x),
    )''',
    ),
    dict(
        name="soft_shrink_half", module="nn", signature="x, lambd=0.5", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Soft shrinkage operator `sign(x) * max(|x| - lambd, 0)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    lambd: Non-negative threshold.\n\nReturns:\n    Shrunk tensor.",
        ref="(np.sign(x.astype(np.result_type(x, np.float32))) * np.maximum(np.abs(x.astype(np.result_type(x, np.float32))) - 0.5, 0.0)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: sign(x) * maximum(abs(x) - lambd, 0).",
        code='''def _soft_shrink_half(x, lambd=0.5):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "soft_shrink_half"):
        return backend.ops.nn.soft_shrink_half(x, lambd=lambd)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    mag = backend.ops.numpy.maximum(
        backend.ops.numpy.subtract(backend.ops.numpy.abs(x), backend.ops.cast(lambd, dtype)),
        backend.ops.cast(0.0, dtype),
    )
    return backend.ops.numpy.multiply(backend.ops.numpy.sign(x), mag)''',
    ),
    dict(
        name="tanh_shrink_act", module="nn", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Tanhshrink activation `x - tanh(x)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Activated tensor.",
        ref="(x.astype(np.result_type(x, np.float32)) - np.tanh(x.astype(np.result_type(x, np.float32)))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: subtract(x, tanh(x)).",
        code='''def _tanh_shrink_act(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "tanh_shrink_act"):
        return backend.ops.nn.tanh_shrink_act(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.subtract(x, backend.ops.numpy.tanh(x))''',
    ),
    dict(
        name="hard_shrink_half", module="nn", signature="x, lambd=0.5", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Hard shrinkage operator: `x` if `|x| > lambd`, else `0`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    lambd: Positive threshold.\n\nReturns:\n    Shrunk tensor.",
        ref="np.where(np.abs(x) > 0.5, x, 0.0).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: where(abs(x) > lambd, x, zeros_like(x)).",
        code='''def _hard_shrink_half(x, lambd=0.5):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "hard_shrink_half"):
        return backend.ops.nn.hard_shrink_half(x, lambd=lambd)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.where(
        backend.ops.numpy.greater(backend.ops.numpy.abs(x), backend.ops.cast(lambd, dtype)),
        x,
        backend.ops.numpy.zeros_like(x),
    )''',
    ),
    dict(
        name="softmin_last", module="nn", signature="x, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Softmin `softmax(-x, axis)` computed stably by shifting by `max(-x)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to normalize.\n\nReturns:\n    Probability tensor summing to 1 along `axis`.",
        ref="(lambda z: np.exp(z) / np.sum(np.exp(z), axis=-1, keepdims=True))(-x.astype(np.result_type(x, np.float32)) - np.max(-x.astype(np.result_type(x, np.float32)), axis=-1, keepdims=True)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Stability: shifts -x by max(-x, axis, keepdims=True) before exp.",
        code='''def _softmin_last(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "softmin_last"):
        return backend.ops.nn.softmin_last(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    neg_x = backend.ops.numpy.negative(x)
    shifted = backend.ops.numpy.subtract(neg_x, backend.ops.numpy.max(neg_x, axis=axis, keepdims=True))
    e = backend.ops.numpy.exp(shifted)
    return backend.ops.numpy.divide(e, backend.ops.numpy.sum(e, axis=axis, keepdims=True))''',
        naive_code='''def _softmin_last(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "softmin_last"):
        return backend.ops.nn.softmin_last(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    e = backend.ops.numpy.exp(backend.ops.numpy.negative(x))
    return backend.ops.numpy.divide(e, backend.ops.numpy.sum(e, axis=axis, keepdims=True))''',
    ),
    dict(
        name="log_softmin_last", module="nn", signature="x, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Numerically stable `log(softmin(x, axis))`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to normalize.\n\nReturns:\n    Log-probability tensor.",
        ref="(lambda z: z - np.log(np.sum(np.exp(z), axis=-1, keepdims=True)))(-x.astype(np.result_type(x, np.float32)) - np.max(-x.astype(np.result_type(x, np.float32)), axis=-1, keepdims=True)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Stability: shifts -x by max(-x, axis, keepdims=True) before exp and subtracts log(sum(exp(shifted))).",
        code='''def _log_softmin_last(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "log_softmin_last"):
        return backend.ops.nn.log_softmin_last(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    neg_x = backend.ops.numpy.negative(x)
    shifted = backend.ops.numpy.subtract(neg_x, backend.ops.numpy.max(neg_x, axis=axis, keepdims=True))
    lse = backend.ops.numpy.log(backend.ops.numpy.sum(backend.ops.numpy.exp(shifted), axis=axis, keepdims=True))
    return backend.ops.numpy.subtract(shifted, lse)''',
    ),
    dict(
        name="charbonnier_loss", module="nn", signature="y_true, y_pred, eps=1e-3", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Charbonnier loss `sqrt((y_true - y_pred)**2 + eps**2)` (smooth L1 variant used in vision).\n\n"
                  "Arguments:\n    y_true: Ground truth tensor.\n    y_pred: Predicted tensor.\n    eps: Positive smoothing scalar.\n\nReturns:\n    Elementwise Charbonnier loss.",
        ref="np.sqrt(np.square(x.astype(np.result_type(x, y, np.float32)) - y.astype(np.result_type(x, y, np.float32))) + 1e-6).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, y_pred) promoted to float.\n"
             "- Autodiff: eps**2 > 0 keeps sqrt strictly positive so gradient at y_true == y_pred is smooth.",
        code='''def _charbonnier_loss(y_true, y_pred, eps=1e-3):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "charbonnier_loss"):
        return backend.ops.nn.charbonnier_loss(y_true, y_pred, eps=eps)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    diff = backend.ops.numpy.subtract(y_true, y_pred)
    e = backend.ops.cast(eps, dtype)
    return backend.ops.numpy.sqrt(backend.ops.numpy.add(backend.ops.numpy.square(diff), backend.ops.numpy.square(e)))''',
    ),
    dict(
        name="pinball_loss_q10", module="nn", signature="y_true, y_pred, tau=0.1", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Quantile (pinball) loss with fixed tau=0.1: `max(tau * (y_true - y_pred), (tau - 1) * (y_true - y_pred))`.\n\n"
                  "Arguments:\n    y_true: Target tensor.\n    y_pred: Predicted tensor.\n    tau: Quantile in (0, 1).\n\nReturns:\n    Elementwise pinball loss.",
        ref="np.maximum(0.1 * (x.astype(np.result_type(x, y, np.float32)) - y.astype(np.result_type(x, y, np.float32))), -0.9 * (x.astype(np.result_type(x, y, np.float32)) - y.astype(np.result_type(x, y, np.float32)))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, y_pred) promoted to float.\n"
             "- Composition: maximum(tau * err, (tau - 1) * err).",
        code='''def _pinball_loss_q10(y_true, y_pred, tau=0.1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "pinball_loss_q10"):
        return backend.ops.nn.pinball_loss_q10(y_true, y_pred, tau=tau)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    err = backend.ops.numpy.subtract(y_true, y_pred)
    t = backend.ops.cast(tau, dtype)
    tm1 = backend.ops.cast(tau - 1.0, dtype)
    return backend.ops.numpy.maximum(backend.ops.numpy.multiply(t, err), backend.ops.numpy.multiply(tm1, err))''',
    ),
    dict(
        name="pinball_loss_q90", module="nn", signature="y_true, y_pred, tau=0.9", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Quantile (pinball) loss with fixed tau=0.9: `max(tau * (y_true - y_pred), (tau - 1) * (y_true - y_pred))`.\n\n"
                  "Arguments:\n    y_true: Target tensor.\n    y_pred: Predicted tensor.\n    tau: Quantile in (0, 1).\n\nReturns:\n    Elementwise pinball loss.",
        ref="np.maximum(0.9 * (x.astype(np.result_type(x, y, np.float32)) - y.astype(np.result_type(x, y, np.float32))), -0.1 * (x.astype(np.result_type(x, y, np.float32)) - y.astype(np.result_type(x, y, np.float32)))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, y_pred) promoted to float.\n"
             "- Composition: maximum(tau * err, (tau - 1) * err).",
        code='''def _pinball_loss_q90(y_true, y_pred, tau=0.9):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "pinball_loss_q90"):
        return backend.ops.nn.pinball_loss_q90(y_true, y_pred, tau=tau)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    err = backend.ops.numpy.subtract(y_true, y_pred)
    t = backend.ops.cast(tau, dtype)
    tm1 = backend.ops.cast(tau - 1.0, dtype)
    return backend.ops.numpy.maximum(backend.ops.numpy.multiply(t, err), backend.ops.numpy.multiply(tm1, err))''',
    ),
    dict(
        name="dice_loss_soft", module="nn", signature="y_true, y_pred, axis=-1", arity=2, domain="unit",
        differentiable=True, float_output=True,
        docstring="Soft Dice loss `1 - 2 * sum(y_true * y_pred) / (sum(y_true) + sum(y_pred))` along `axis`, returning `0` when both sums are `0`.\n\n"
                  "Arguments:\n    y_true: Target mask/probabilities in [0, 1).\n    y_pred: Predicted probabilities in [0, 1).\n    axis: Axis to reduce.\n\nReturns:\n    Soft Dice loss tensor.",
        ref="(lambda a, b: (lambda num, den: np.where(den == 0, 0.0, 1.0 - num / np.where(den == 0, 1.0, den)))(2.0 * np.sum(a * b, axis=-1), np.sum(a, axis=-1) + np.sum(b, axis=-1)))(x.astype(np.result_type(x, y, np.float32)), y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, y_pred) promoted to float.\n"
             "- Autodiff: double where masks zero denominator to 1 before dividing, returning 0 on empty masks.",
        code='''def _dice_loss_soft(y_true, y_pred, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "dice_loss_soft"):
        return backend.ops.nn.dice_loss_soft(y_true, y_pred, axis=axis)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    num = backend.ops.numpy.multiply(
        backend.ops.cast(2.0, dtype),
        backend.ops.numpy.sum(backend.ops.numpy.multiply(y_true, y_pred), axis=axis),
    )
    den = backend.ops.numpy.add(backend.ops.numpy.sum(y_true, axis=axis), backend.ops.numpy.sum(y_pred, axis=axis))
    is_zero = backend.ops.numpy.equal(den, backend.ops.cast(0.0, dtype))
    safe_den = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(den), den)
    val = backend.ops.numpy.subtract(backend.ops.cast(1.0, dtype), backend.ops.numpy.divide(num, safe_den))
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(val), val)''',
        naive_code='''def _dice_loss_soft(y_true, y_pred, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "dice_loss_soft"):
        return backend.ops.nn.dice_loss_soft(y_true, y_pred, axis=axis)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    num = backend.ops.numpy.multiply(backend.ops.cast(2.0, dtype), backend.ops.numpy.sum(backend.ops.numpy.multiply(y_true, y_pred), axis=axis))
    den = backend.ops.numpy.add(backend.ops.numpy.sum(y_true, axis=axis), backend.ops.numpy.sum(y_pred, axis=axis))
    return backend.ops.numpy.where(backend.ops.numpy.equal(den, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(num), backend.ops.numpy.subtract(backend.ops.cast(1.0, dtype), backend.ops.numpy.divide(num, den)))''',
    ),
    dict(
        name="tversky_loss_fixed", module="nn", signature="y_true, y_pred, alpha=0.3, beta=0.7, axis=-1", arity=2, domain="unit",
        differentiable=True, float_output=True,
        docstring="Tversky loss `1 - TP / (TP + alpha * FP + beta * FN)` along `axis`, returning `0` when denominator is `0`.\n\n"
                  "Arguments:\n    y_true: Target probabilities in [0, 1).\n    y_pred: Predicted probabilities in [0, 1).\n    alpha: FP weight.\n    beta: FN weight.\n    axis: Axis to reduce.\n\nReturns:\n    Tversky loss tensor.",
        ref="(lambda a, b: (lambda tp, fp, fn: (lambda den: np.where(den == 0, 0.0, 1.0 - tp / np.where(den == 0, 1.0, den)))(tp + 0.3 * fp + 0.7 * fn))(np.sum(a * b, axis=-1), np.sum((1.0 - a) * b, axis=-1), np.sum(a * (1.0 - b), axis=-1)))(x.astype(np.result_type(x, y, np.float32)), y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, y_pred) promoted to float.\n"
             "- Autodiff: double where masks zero denominator to 1 before dividing, returning 0 on empty slices.",
        code='''def _tversky_loss_fixed(y_true, y_pred, alpha=0.3, beta=0.7, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "tversky_loss_fixed"):
        return backend.ops.nn.tversky_loss_fixed(y_true, y_pred, alpha=alpha, beta=beta, axis=axis)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    one = backend.ops.cast(1.0, dtype)
    tp = backend.ops.numpy.sum(backend.ops.numpy.multiply(y_true, y_pred), axis=axis)
    fp = backend.ops.numpy.sum(backend.ops.numpy.multiply(backend.ops.numpy.subtract(one, y_true), y_pred), axis=axis)
    fn = backend.ops.numpy.sum(backend.ops.numpy.multiply(y_true, backend.ops.numpy.subtract(one, y_pred)), axis=axis)
    den = backend.ops.numpy.add(
        tp,
        backend.ops.numpy.add(
            backend.ops.numpy.multiply(backend.ops.cast(alpha, dtype), fp),
            backend.ops.numpy.multiply(backend.ops.cast(beta, dtype), fn),
        ),
    )
    is_zero = backend.ops.numpy.equal(den, backend.ops.cast(0.0, dtype))
    safe_den = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(den), den)
    val = backend.ops.numpy.subtract(one, backend.ops.numpy.divide(tp, safe_den))
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(val), val)''',
        naive_code='''def _tversky_loss_fixed(y_true, y_pred, alpha=0.3, beta=0.7, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "tversky_loss_fixed"):
        return backend.ops.nn.tversky_loss_fixed(y_true, y_pred, alpha=alpha, beta=beta, axis=axis)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    one = backend.ops.cast(1.0, dtype)
    tp = backend.ops.numpy.sum(backend.ops.numpy.multiply(y_true, y_pred), axis=axis)
    fp = backend.ops.numpy.sum(backend.ops.numpy.multiply(backend.ops.numpy.subtract(one, y_true), y_pred), axis=axis)
    fn = backend.ops.numpy.sum(backend.ops.numpy.multiply(y_true, backend.ops.numpy.subtract(one, y_pred)), axis=axis)
    den = backend.ops.numpy.add(tp, backend.ops.numpy.add(backend.ops.numpy.multiply(backend.ops.cast(alpha, dtype), fp), backend.ops.numpy.multiply(backend.ops.cast(beta, dtype), fn)))
    return backend.ops.numpy.where(backend.ops.numpy.equal(den, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(tp), backend.ops.numpy.subtract(one, backend.ops.numpy.divide(tp, den)))''',
    ),
    dict(
        name="label_smooth_binary", module="nn", signature="y_true, smoothing=0.1", arity=1, domain="unit",
        differentiable=True, float_output=True,
        docstring="Binary label smoothing `y_true * (1 - smoothing) + 0.5 * smoothing`.\n\n"
                  "Arguments:\n    y_true: Binary target tensor in [0, 1].\n    smoothing: Smoothing factor.\n\nReturns:\n    Smoothed target tensor.",
        ref="(x.astype(np.result_type(x, np.float32)) * 0.9 + 0.05).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(y_true).\n"
             "- Composition: y_true * (1 - smoothing) + 0.5 * smoothing.",
        code='''def _label_smooth_binary(y_true, smoothing=0.1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "label_smooth_binary"):
        return backend.ops.nn.label_smooth_binary(y_true, smoothing=smoothing)
    y_true = backend.ops.convert_to_tensor(y_true)
    dtype = dtypes.promote_to_float_dtype(y_true.dtype)
    y_true = backend.ops.cast(y_true, dtype)
    keep = backend.ops.cast(1.0 - smoothing, dtype)
    bias = backend.ops.cast(0.5 * smoothing, dtype)
    return backend.ops.numpy.add(backend.ops.numpy.multiply(y_true, keep), bias)''',
    ),
    dict(
        name="label_smooth_onehot", module="nn", signature="y_true, smoothing=0.1", arity=1, domain="unit",
        differentiable=True, float_output=True,
        docstring="Multi-class label smoothing `y_true * (1 - smoothing) + smoothing / C` where `C = shape(y_true)[-1]`.\n\n"
                  "Arguments:\n    y_true: One-hot or probability tensor.\n    smoothing: Smoothing factor.\n\nReturns:\n    Smoothed target tensor.",
        ref="(x.astype(np.result_type(x, np.float32)) * 0.9 + 0.1 / x.shape[-1]).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(y_true).\n"
             "- Shapes: reads number of classes dynamically via backend.ops.shape(y_true)[-1].",
        code='''def _label_smooth_onehot(y_true, smoothing=0.1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "label_smooth_onehot"):
        return backend.ops.nn.label_smooth_onehot(y_true, smoothing=smoothing)
    y_true = backend.ops.convert_to_tensor(y_true)
    dtype = dtypes.promote_to_float_dtype(y_true.dtype)
    y_true = backend.ops.cast(y_true, dtype)
    num_classes = backend.ops.cast(backend.ops.shape(y_true)[-1], dtype)
    keep = backend.ops.cast(1.0 - smoothing, dtype)
    uniform = backend.ops.numpy.divide(backend.ops.cast(smoothing, dtype), num_classes)
    return backend.ops.numpy.add(backend.ops.numpy.multiply(y_true, keep), uniform)''',
    ),
    dict(
        name="focal_bce_logits", module="nn", signature="y_true, logits, gamma=2.0", arity=2, domain="unit",
        differentiable=True, float_output=True,
        docstring="Binary focal loss from logits with gamma=2: `((1 - p_t)**gamma) * bce_with_logits`.\n\n"
                  "Arguments:\n    y_true: Target probabilities in [0, 1).\n    logits: Logits tensor.\n    gamma: Focusing parameter.\n\nReturns:\n    Elementwise focal loss.",
        ref="(lambda t, z: (lambda p, bce: ((1.0 - (t * p + (1.0 - t) * (1.0 - p))) ** 2.0) * bce)(1.0 / (1.0 + np.exp(-z)), np.maximum(z, 0.0) - z * t + np.log1p(np.exp(-np.abs(z)))))(x.astype(np.result_type(x, y, np.float32)), y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, logits) promoted to float.\n"
             "- Stability: stable BCE max(z, 0) - z * t + log1p(exp(-|z|)) and sigmoid via 0.5 * (1 + tanh(0.5 * z)).",
        code='''def _focal_bce_logits(y_true, logits, gamma=2.0):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "focal_bce_logits"):
        return backend.ops.nn.focal_bce_logits(y_true, logits, gamma=gamma)
    y_true = backend.ops.convert_to_tensor(y_true)
    logits = backend.ops.convert_to_tensor(logits)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, logits.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    logits = backend.ops.cast(logits, dtype)
    zero = backend.ops.cast(0.0, dtype)
    one = backend.ops.cast(1.0, dtype)
    half = backend.ops.cast(0.5, dtype)
    p = backend.ops.numpy.multiply(half, backend.ops.numpy.add(one, backend.ops.numpy.tanh(backend.ops.numpy.multiply(half, logits))))
    p_t = backend.ops.numpy.add(
        backend.ops.numpy.multiply(y_true, p),
        backend.ops.numpy.multiply(backend.ops.numpy.subtract(one, y_true), backend.ops.numpy.subtract(one, p)),
    )
    bce = backend.ops.numpy.add(
        backend.ops.numpy.subtract(backend.ops.numpy.maximum(logits, zero), backend.ops.numpy.multiply(logits, y_true)),
        backend.ops.numpy.log1p(backend.ops.numpy.exp(backend.ops.numpy.negative(backend.ops.numpy.abs(logits)))),
    )
    mod = backend.ops.numpy.power(backend.ops.numpy.subtract(one, p_t), backend.ops.cast(gamma, dtype))
    return backend.ops.numpy.multiply(mod, bce)''',
    ),
    dict(
        name="wing_loss_fixed", module="nn", signature="y_true, y_pred, w=10.0, eps=2.0", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Wing loss for landmark regression: `w * log1p(|e| / eps)` for `|e| < w`, else `|e| - C`.\n\n"
                  "Arguments:\n    y_true: Target tensor.\n    y_pred: Predicted tensor.\n    w: Range width.\n    eps: Curvature.\n\nReturns:\n    Elementwise Wing loss.",
        ref="(lambda e: np.where(e < 10.0, 10.0 * np.log1p(e / 2.0), e - (10.0 - 10.0 * np.log1p(5.0))))(np.abs(x.astype(np.result_type(x, y, np.float32)) - y.astype(np.result_type(x, y, np.float32)))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, y_pred) promoted to float.\n"
             "- Composition: continuous piecewise transition at |e| == w with C = w - w * log1p(w / eps).",
        code='''def _wing_loss_fixed(y_true, y_pred, w=10.0, eps=2.0):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "wing_loss_fixed"):
        return backend.ops.nn.wing_loss_fixed(y_true, y_pred, w=w, eps=eps)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    e = backend.ops.numpy.abs(backend.ops.numpy.subtract(y_true, y_pred))
    wt = backend.ops.cast(w, dtype)
    et = backend.ops.cast(eps, dtype)
    c = backend.ops.cast(w - w * python_math.log1p(w / eps), dtype)
    small = backend.ops.numpy.less(e, wt)
    safe_e = backend.ops.numpy.where(small, e, backend.ops.numpy.zeros_like(e))
    log_branch = backend.ops.numpy.multiply(wt, backend.ops.numpy.log1p(backend.ops.numpy.divide(safe_e, et)))
    lin_branch = backend.ops.numpy.subtract(e, c)
    return backend.ops.numpy.where(small, log_branch, lin_branch)''',
    ),
    dict(
        name="log_cosh_loss_elem", module="nn", signature="y_true, y_pred", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Numerically stable elementwise Log-Cosh regression loss `log(cosh(y_pred - y_true))`.\n\n"
                  "Arguments:\n    y_true: Target tensor.\n    y_pred: Predicted tensor.\n\nReturns:\n    Elementwise Log-Cosh loss.",
        ref="(lambda d: np.abs(d) + np.log1p(np.exp(-2.0 * np.abs(d))) - np.log(2.0))(y.astype(np.result_type(x, y, np.float32)) - x.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, y_pred) promoted to float.\n"
             "- Stability: |d| + log1p(exp(-2|d|)) - log(2) avoids cosh overflow for large residuals.",
        code='''def _log_cosh_loss_elem(y_true, y_pred):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "log_cosh_loss_elem"):
        return backend.ops.nn.log_cosh_loss_elem(y_true, y_pred)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    ad = backend.ops.numpy.abs(backend.ops.numpy.subtract(y_pred, y_true))
    tail = backend.ops.numpy.log1p(backend.ops.numpy.exp(backend.ops.numpy.multiply(backend.ops.cast(-2.0, dtype), ad)))
    return backend.ops.numpy.subtract(backend.ops.numpy.add(ad, tail), backend.ops.cast(python_math.log(2.0), dtype))''',
        naive_code='''def _log_cosh_loss_elem(y_true, y_pred):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "log_cosh_loss_elem"):
        return backend.ops.nn.log_cosh_loss_elem(y_true, y_pred)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    return backend.ops.numpy.log(backend.ops.numpy.cosh(backend.ops.numpy.subtract(y_pred, y_true)))''',
    ),
    dict(
        name="cauchy_loss_elem", module="nn", signature="y_true, y_pred, scale=1.0", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Cauchy (Lorentzian) robust loss `0.5 * scale**2 * log1p(((y_true - y_pred) / scale)**2)`.\n\n"
                  "Arguments:\n    y_true: Target tensor.\n    y_pred: Predicted tensor.\n    scale: Positive scale constant.\n\nReturns:\n    Elementwise Cauchy loss.",
        ref="(0.5 * np.log1p(np.square(x.astype(np.result_type(x, y, np.float32)) - y.astype(np.result_type(x, y, np.float32))))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, y_pred) promoted to float.\n"
             "- Composition: 0.5 * scale**2 * log1p(((y_true - y_pred) / scale)**2).",
        code='''def _cauchy_loss_elem(y_true, y_pred, scale=1.0):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "cauchy_loss_elem"):
        return backend.ops.nn.cauchy_loss_elem(y_true, y_pred, scale=scale)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    s = backend.ops.cast(scale, dtype)
    r = backend.ops.numpy.divide(backend.ops.numpy.subtract(y_true, y_pred), s)
    return backend.ops.numpy.multiply(
        backend.ops.cast(0.5 * scale * scale, dtype),
        backend.ops.numpy.log1p(backend.ops.numpy.square(r)),
    )''',
    ),
    dict(
        name="geman_mcclure_loss", module="nn", signature="y_true, y_pred, scale=1.0", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Geman-McClure robust loss `2 * (e / scale)**2 / ((e / scale)**2 + 4)`.\n\n"
                  "Arguments:\n    y_true: Target tensor.\n    y_pred: Predicted tensor.\n    scale: Positive scale constant.\n\nReturns:\n    Bounded robust loss in [0, 2).",
        ref="(lambda r2: np.where(np.isinf(r2), 2.0, 2.0 * r2 / (r2 + 4.0)))(np.square(x.astype(np.result_type(x, y, np.float32)) - y.astype(np.result_type(x, y, np.float32)))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, y_pred) promoted to float.\n"
             "- Edges: guards inf residuals via double where so inf / inf maps cleanly to 2.",
        code='''def _geman_mcclure_loss(y_true, y_pred, scale=1.0):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "geman_mcclure_loss"):
        return backend.ops.nn.geman_mcclure_loss(y_true, y_pred, scale=scale)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    r = backend.ops.numpy.divide(backend.ops.numpy.subtract(y_true, y_pred), backend.ops.cast(scale, dtype))
    r2 = backend.ops.numpy.square(r)
    inf_mask = backend.ops.numpy.isinf(r2)
    safe_r2 = backend.ops.numpy.where(inf_mask, backend.ops.numpy.zeros_like(r2), r2)
    val = backend.ops.numpy.divide(
        backend.ops.numpy.multiply(backend.ops.cast(2.0, dtype), safe_r2),
        backend.ops.numpy.add(safe_r2, backend.ops.cast(4.0, dtype)),
    )
    return backend.ops.numpy.where(inf_mask, backend.ops.numpy.full_like(val, 2.0), val)''',
        naive_code='''def _geman_mcclure_loss(y_true, y_pred, scale=1.0):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "geman_mcclure_loss"):
        return backend.ops.nn.geman_mcclure_loss(y_true, y_pred, scale=scale)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    r2 = backend.ops.numpy.square(backend.ops.numpy.divide(backend.ops.numpy.subtract(y_true, y_pred), backend.ops.cast(scale, dtype)))
    return backend.ops.numpy.divide(backend.ops.numpy.multiply(backend.ops.cast(2.0, dtype), r2), backend.ops.numpy.add(r2, backend.ops.cast(4.0, dtype)))''',
    ),
    dict(
        name="welsch_loss_elem", module="nn", signature="y_true, y_pred, scale=1.0", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Welsch robust loss `1 - exp(-0.5 * ((y_true - y_pred) / scale)**2)`.\n\n"
                  "Arguments:\n    y_true: Target tensor.\n    y_pred: Predicted tensor.\n    scale: Positive scale constant.\n\nReturns:\n    Bounded robust loss in [0, 1].",
        ref="(-np.expm1(-0.5 * np.square(x.astype(np.result_type(x, y, np.float32)) - y.astype(np.result_type(x, y, np.float32))))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, y_pred) promoted to float.\n"
             "- Stability: -expm1(-0.5 * r**2) preserves precision when y_true ≈ y_pred.",
        code='''def _welsch_loss_elem(y_true, y_pred, scale=1.0):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "welsch_loss_elem"):
        return backend.ops.nn.welsch_loss_elem(y_true, y_pred, scale=scale)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    r = backend.ops.numpy.divide(backend.ops.numpy.subtract(y_true, y_pred), backend.ops.cast(scale, dtype))
    return backend.ops.numpy.negative(
        backend.ops.numpy.expm1(backend.ops.numpy.multiply(backend.ops.cast(-0.5, dtype), backend.ops.numpy.square(r)))
    )''',
    ),
    dict(
        name="barron_loss_alpha1", module="nn", signature="y_true, y_pred, scale=1.0", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Barron generalized robust loss at alpha=1 (pseudo-Huber): `sqrt((e / scale)**2 + 1) - 1`.\n\n"
                  "Arguments:\n    y_true: Target tensor.\n    y_pred: Predicted tensor.\n    scale: Positive scale constant.\n\nReturns:\n    Elementwise Barron loss.",
        ref="(np.sqrt(np.square(x.astype(np.result_type(x, y, np.float32)) - y.astype(np.result_type(x, y, np.float32))) + 1.0) - 1.0).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, y_pred) promoted to float.\n"
             "- Composition: sqrt(r**2 + 1) - 1.",
        code='''def _barron_loss_alpha1(y_true, y_pred, scale=1.0):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "barron_loss_alpha1"):
        return backend.ops.nn.barron_loss_alpha1(y_true, y_pred, scale=scale)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    one = backend.ops.cast(1.0, dtype)
    r = backend.ops.numpy.divide(backend.ops.numpy.subtract(y_true, y_pred), backend.ops.cast(scale, dtype))
    return backend.ops.numpy.subtract(backend.ops.numpy.sqrt(backend.ops.numpy.add(backend.ops.numpy.square(r), one)), one)''',
    ),
    dict(
        name="smape_loss_elem", module="nn", signature="y_true, y_pred", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Elementwise symmetric MAPE `2 * |y_true - y_pred| / (|y_true| + |y_pred|)`, returning `0` when both are `0`.\n\n"
                  "Arguments:\n    y_true: Non-negative target tensor.\n    y_pred: Non-negative predicted tensor.\n\nReturns:\n    Elementwise SMAPE in [0, 2].",
        ref="np.where((np.abs(x) + np.abs(y)) == 0, 0.0, 2.0 * np.abs(x - y) / np.where((np.abs(x) + np.abs(y)) == 0, 1.0, np.abs(x) + np.abs(y))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, y_pred) promoted to float.\n"
             "- Autodiff: double where masks zero denominator to 1 before dividing, returning 0 at (0, 0).",
        code='''def _smape_loss_elem(y_true, y_pred):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "smape_loss_elem"):
        return backend.ops.nn.smape_loss_elem(y_true, y_pred)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    den = backend.ops.numpy.add(backend.ops.numpy.abs(y_true), backend.ops.numpy.abs(y_pred))
    is_zero = backend.ops.numpy.equal(den, backend.ops.cast(0.0, dtype))
    safe_den = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(den), den)
    val = backend.ops.numpy.divide(
        backend.ops.numpy.multiply(backend.ops.cast(2.0, dtype), backend.ops.numpy.abs(backend.ops.numpy.subtract(y_true, y_pred))),
        safe_den,
    )
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(val), val)''',
        naive_code='''def _smape_loss_elem(y_true, y_pred):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "smape_loss_elem"):
        return backend.ops.nn.smape_loss_elem(y_true, y_pred)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    den = backend.ops.numpy.add(backend.ops.numpy.abs(y_true), backend.ops.numpy.abs(y_pred))
    return backend.ops.numpy.where(backend.ops.numpy.equal(den, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(den), backend.ops.numpy.divide(backend.ops.numpy.multiply(backend.ops.cast(2.0, dtype), backend.ops.numpy.abs(backend.ops.numpy.subtract(y_true, y_pred))), den))''',
    ),
    dict(
        name="hinge_loss_elem", module="nn", signature="y_true, y_pred", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Elementwise hinge loss `max(1 - y_true * y_pred, 0)`.\n\n"
                  "Arguments:\n    y_true: Signed label tensor.\n    y_pred: Score tensor.\n\nReturns:\n    Elementwise hinge loss.",
        ref="np.maximum(1.0 - x.astype(np.result_type(x, y, np.float32)) * y.astype(np.result_type(x, y, np.float32)), 0.0).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, y_pred) promoted to float.\n"
             "- Composition: maximum(1 - y_true * y_pred, 0).",
        code='''def _hinge_loss_elem(y_true, y_pred):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "hinge_loss_elem"):
        return backend.ops.nn.hinge_loss_elem(y_true, y_pred)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    return backend.ops.numpy.maximum(
        backend.ops.numpy.subtract(backend.ops.cast(1.0, dtype), backend.ops.numpy.multiply(y_true, y_pred)),
        backend.ops.cast(0.0, dtype),
    )''',
    ),
    dict(
        name="squared_hinge_elem", module="nn", signature="y_true, y_pred", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Elementwise squared hinge loss `max(1 - y_true * y_pred, 0)**2`.\n\n"
                  "Arguments:\n    y_true: Signed label tensor.\n    y_pred: Score tensor.\n\nReturns:\n    Elementwise squared hinge loss.",
        ref="np.square(np.maximum(1.0 - x.astype(np.result_type(x, y, np.float32)) * y.astype(np.result_type(x, y, np.float32)), 0.0)).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, y_pred) promoted to float.\n"
             "- Composition: square(maximum(1 - y_true * y_pred, 0)).",
        code='''def _squared_hinge_elem(y_true, y_pred):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "squared_hinge_elem"):
        return backend.ops.nn.squared_hinge_elem(y_true, y_pred)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    m = backend.ops.numpy.maximum(
        backend.ops.numpy.subtract(backend.ops.cast(1.0, dtype), backend.ops.numpy.multiply(y_true, y_pred)),
        backend.ops.cast(0.0, dtype),
    )
    return backend.ops.numpy.square(m)''',
    ),
    dict(
        name="logistic_margin_loss", module="nn", signature="y_true, y_pred", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Logistic margin loss `log1p(exp(-y_true * y_pred))` computed stably.\n\n"
                  "Arguments:\n    y_true: Signed label tensor.\n    y_pred: Margin score tensor.\n\nReturns:\n    Elementwise logistic margin loss.",
        ref="(lambda m: np.maximum(m, 0.0) + np.log1p(np.exp(-np.abs(m))))(-x.astype(np.result_type(x, y, np.float32)) * y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, y_pred) promoted to float.\n"
             "- Stability: max(m, 0) + log1p(exp(-|m|)) where m = -y_true * y_pred avoids exp overflow.",
        code='''def _logistic_margin_loss(y_true, y_pred):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "logistic_margin_loss"):
        return backend.ops.nn.logistic_margin_loss(y_true, y_pred)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    m = backend.ops.numpy.negative(backend.ops.numpy.multiply(y_true, y_pred))
    return backend.ops.numpy.add(
        backend.ops.numpy.maximum(m, backend.ops.cast(0.0, dtype)),
        backend.ops.numpy.log1p(backend.ops.numpy.exp(backend.ops.numpy.negative(backend.ops.numpy.abs(m)))),
    )''',
        naive_code='''def _logistic_margin_loss(y_true, y_pred):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "logistic_margin_loss"):
        return backend.ops.nn.logistic_margin_loss(y_true, y_pred)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    return backend.ops.numpy.log1p(backend.ops.numpy.exp(backend.ops.numpy.negative(backend.ops.numpy.multiply(y_true, y_pred))))''',
    ),
    dict(
        name="poisson_nll_pos", module="nn", signature="y_true, y_pred", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Poisson negative log-likelihood `y_pred - y_true * log(y_pred)` for positive `y_pred`.\n\n"
                  "Arguments:\n    y_true: Positive count/rate target.\n    y_pred: Positive predicted rate.\n\nReturns:\n    Elementwise Poisson NLL.",
        ref="(y.astype(np.result_type(x, y, np.float32)) - x.astype(np.result_type(x, y, np.float32)) * np.log(y.astype(np.result_type(x, y, np.float32)))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, y_pred) promoted to float.\n"
             "- Composition: y_pred - y_true * log(y_pred) on positive rates.",
        code='''def _poisson_nll_pos(y_true, y_pred):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "poisson_nll_pos"):
        return backend.ops.nn.poisson_nll_pos(y_true, y_pred)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    return backend.ops.numpy.subtract(y_pred, backend.ops.numpy.multiply(y_true, backend.ops.numpy.log(y_pred)))''',
    ),
    dict(
        name="poisson_nll_loginput", module="nn", signature="y_true, log_pred", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Poisson NLL with log-rate input: `exp(log_pred) - y_true * log_pred`.\n\n"
                  "Arguments:\n    y_true: Target tensor.\n    log_pred: Log-rate prediction tensor.\n\nReturns:\n    Elementwise Poisson NLL.",
        ref="(np.exp(y.astype(np.result_type(x, y, np.float32))) - x.astype(np.result_type(x, y, np.float32)) * y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, log_pred) promoted to float.\n"
             "- Composition: exp(log_pred) - y_true * log_pred.",
        code='''def _poisson_nll_loginput(y_true, log_pred):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "poisson_nll_loginput"):
        return backend.ops.nn.poisson_nll_loginput(y_true, log_pred)
    y_true = backend.ops.convert_to_tensor(y_true)
    log_pred = backend.ops.convert_to_tensor(log_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, log_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    log_pred = backend.ops.cast(log_pred, dtype)
    return backend.ops.numpy.subtract(backend.ops.numpy.exp(log_pred), backend.ops.numpy.multiply(y_true, log_pred))''',
    ),
    dict(
        name="gamma_deviance_elem", module="nn", signature="y_true, y_pred", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Gamma deviance loss `2 * ((y_true - y_pred) / y_pred - log(y_true / y_pred))` for positive inputs.\n\n"
                  "Arguments:\n    y_true: Positive target tensor.\n    y_pred: Positive predicted tensor.\n\nReturns:\n    Non-negative deviance tensor.",
        ref="(2.0 * ((x.astype(np.result_type(x, y, np.float32)) - y.astype(np.result_type(x, y, np.float32))) / y.astype(np.result_type(x, y, np.float32)) - np.log(x.astype(np.result_type(x, y, np.float32)) / y.astype(np.result_type(x, y, np.float32))))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, y_pred) promoted to float.\n"
             "- Composition: 2 * ((y_true - y_pred) / y_pred - log(y_true / y_pred)).",
        code='''def _gamma_deviance_elem(y_true, y_pred):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "gamma_deviance_elem"):
        return backend.ops.nn.gamma_deviance_elem(y_true, y_pred)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    ratio = backend.ops.numpy.divide(y_true, y_pred)
    one = backend.ops.cast(1.0, dtype)
    return backend.ops.numpy.multiply(
        backend.ops.cast(2.0, dtype),
        backend.ops.numpy.subtract(backend.ops.numpy.subtract(ratio, one), backend.ops.numpy.log(ratio)),
    )''',
    ),
    dict(
        name="tweedie_loss_p15", module="nn", signature="y_true, y_pred, power=1.5", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Tweedie deviance loss with power=1.5: `y_pred**(2-p)/(2-p) - y_true * y_pred**(1-p)/(1-p)`.\n\n"
                  "Arguments:\n    y_true: Positive target tensor.\n    y_pred: Positive predicted tensor.\n    power: Variance power in (1, 2).\n\nReturns:\n    Elementwise Tweedie loss.",
        ref="(np.power(y.astype(np.result_type(x, y, np.float32)), 0.5) / 0.5 - x.astype(np.result_type(x, y, np.float32)) * np.power(y.astype(np.result_type(x, y, np.float32)), -0.5) / (-0.5)).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, y_pred) promoted to float.\n"
             "- Composition: power(y_pred, 2 - p)/(2 - p) - y_true * power(y_pred, 1 - p)/(1 - p).",
        code='''def _tweedie_loss_p15(y_true, y_pred, power=1.5):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "tweedie_loss_p15"):
        return backend.ops.nn.tweedie_loss_p15(y_true, y_pred, power=power)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    a = backend.ops.cast(2.0 - power, dtype)
    b = backend.ops.cast(1.0 - power, dtype)
    t1 = backend.ops.numpy.divide(backend.ops.numpy.power(y_pred, a), a)
    t2 = backend.ops.numpy.divide(backend.ops.numpy.multiply(y_true, backend.ops.numpy.power(y_pred, b)), b)
    return backend.ops.numpy.subtract(t1, t2)''',
    ),
    dict(
        name="msle_loss_elem", module="nn", signature="y_true, y_pred", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Elementwise mean squared logarithmic error `(log1p(y_true) - log1p(y_pred))**2`.\n\n"
                  "Arguments:\n    y_true: Non-negative target tensor.\n    y_pred: Non-negative predicted tensor.\n\nReturns:\n    Elementwise MSLE.",
        ref="np.square(np.log1p(x.astype(np.result_type(x, y, np.float32))) - np.log1p(y.astype(np.result_type(x, y, np.float32)))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, y_pred) promoted to float.\n"
             "- Composition: square(log1p(y_true) - log1p(y_pred)).",
        code='''def _msle_loss_elem(y_true, y_pred):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "msle_loss_elem"):
        return backend.ops.nn.msle_loss_elem(y_true, y_pred)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    return backend.ops.numpy.square(
        backend.ops.numpy.subtract(backend.ops.numpy.log1p(y_true), backend.ops.numpy.log1p(y_pred))
    )''',
    ),
    dict(
        name="bce_with_logits_stable", module="nn", signature="y_true, logits", arity=2, domain="unit",
        differentiable=True, float_output=True,
        docstring="Numerically stable binary cross-entropy from logits `max(logits, 0) - logits * y_true + log1p(exp(-|logits|))`.\n\n"
                  "Arguments:\n    y_true: Target probabilities in [0, 1).\n    logits: Logits tensor.\n\nReturns:\n    Elementwise BCE loss.",
        ref="(np.maximum(y.astype(np.result_type(x, y, np.float32)), 0.0) - y.astype(np.result_type(x, y, np.float32)) * x.astype(np.result_type(x, y, np.float32)) + np.log1p(np.exp(-np.abs(y.astype(np.result_type(x, y, np.float32)))))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, logits) promoted to float.\n"
             "- Stability: max(z, 0) - z * y + log1p(exp(-|z|)) avoids overflow/underflow.",
        code='''def _bce_with_logits_stable(y_true, logits):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "bce_with_logits_stable"):
        return backend.ops.nn.bce_with_logits_stable(y_true, logits)
    y_true = backend.ops.convert_to_tensor(y_true)
    logits = backend.ops.convert_to_tensor(logits)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, logits.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    logits = backend.ops.cast(logits, dtype)
    return backend.ops.numpy.add(
        backend.ops.numpy.subtract(backend.ops.numpy.maximum(logits, backend.ops.cast(0.0, dtype)), backend.ops.numpy.multiply(logits, y_true)),
        backend.ops.numpy.log1p(backend.ops.numpy.exp(backend.ops.numpy.negative(backend.ops.numpy.abs(logits)))),
    )''',
    ),
    dict(
        name="clipped_relu_6", module="nn", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Clipped ReLU activation `clip(x, 0, 6)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Activated tensor in [0, 6].",
        ref="np.clip(x.astype(np.result_type(x, np.float32)), 0.0, 6.0).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: clip(x, 0, 6) with dtype-cast bounds.",
        code='''def _clipped_relu_6(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "clipped_relu_6"):
        return backend.ops.nn.clipped_relu_6(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.clip(x, backend.ops.cast(0.0, dtype), backend.ops.cast(6.0, dtype))''',
    ),
    dict(
        name="celu_half_act", module="nn", signature="x, alpha=0.5", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Continuously Differentiable ELU (CELU) with alpha=0.5: `max(x, 0) + min(0, alpha * expm1(x / alpha))`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    alpha: Positive scale.\n\nReturns:\n    Activated tensor.",
        ref="np.where(x >= 0.0, x, 0.5 * np.expm1(np.minimum(x, 0.0) / 0.5)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: double where masks x >= 0 to 0 before expm1(x / alpha) so +inf never enters expm1.",
        code='''def _celu_half_act(x, alpha=0.5):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "celu_half_act"):
        return backend.ops.nn.celu_half_act(x, alpha=alpha)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    zero = backend.ops.cast(0.0, dtype)
    a = backend.ops.cast(alpha, dtype)
    pos = backend.ops.numpy.greater_equal(x, zero)
    safe_neg = backend.ops.numpy.where(pos, backend.ops.numpy.zeros_like(x), x)
    neg_val = backend.ops.numpy.multiply(a, backend.ops.numpy.expm1(backend.ops.numpy.divide(safe_neg, a)))
    return backend.ops.numpy.where(pos, x, neg_val)''',
        naive_code='''def _celu_half_act(x, alpha=0.5):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "celu_half_act"):
        return backend.ops.nn.celu_half_act(x, alpha=alpha)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    a = backend.ops.cast(alpha, dtype)
    neg_val = backend.ops.numpy.multiply(a, backend.ops.numpy.expm1(backend.ops.numpy.divide(x, a)))
    return backend.ops.numpy.where(backend.ops.numpy.greater_equal(x, backend.ops.cast(0.0, dtype)), x, neg_val)''',
    ),
    dict(
        name="rrelu_fixed_act", module="nn", signature="x, slope=0.2", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Deterministic evaluation-mode RReLU `x` for `x >= 0`, else `slope * x`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    slope: Negative slope.\n\nReturns:\n    Activated tensor.",
        ref="np.where(x >= 0.0, x, 0.2 * x).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: where(x >= 0, x, slope * x).",
        code='''def _rrelu_fixed_act(x, slope=0.2):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "rrelu_fixed_act"):
        return backend.ops.nn.rrelu_fixed_act(x, slope=slope)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.where(
        backend.ops.numpy.greater_equal(x, backend.ops.cast(0.0, dtype)),
        x,
        backend.ops.numpy.multiply(backend.ops.cast(slope, dtype), x),
    )''',
    ),
    dict(
        name="gaussian_rbf_act", module="nn", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Gaussian radial basis activation `exp(-x**2)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Activated tensor in [0, 1].",
        ref="np.exp(-np.square(x.astype(np.result_type(x, np.float32)))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: exp(-square(x)).",
        code='''def _gaussian_rbf_act(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "gaussian_rbf_act"):
        return backend.ops.nn.gaussian_rbf_act(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.exp(backend.ops.numpy.negative(backend.ops.numpy.square(x)))''',
    ),
    dict(
        name="multiquadric_rbf_act", module="nn", signature="x, eps=1.0", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Inverse multiquadric radial basis activation `1 / sqrt(1 + (eps * x)**2)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    eps: Positive width parameter.\n\nReturns:\n    Activated tensor in [0, 1].",
        ref="(1.0 / np.sqrt(1.0 + np.square(x.astype(np.result_type(x, np.float32))))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: 1 / sqrt(1 + (eps * x)**2).",
        code='''def _multiquadric_rbf_act(x, eps=1.0):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "multiquadric_rbf_act"):
        return backend.ops.nn.multiquadric_rbf_act(x, eps=eps)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    one = backend.ops.cast(1.0, dtype)
    ex = backend.ops.numpy.multiply(backend.ops.cast(eps, dtype), x)
    return backend.ops.numpy.divide(one, backend.ops.numpy.sqrt(backend.ops.numpy.add(one, backend.ops.numpy.square(ex))))''',
    ),
    dict(
        name="swish_gated_pair", module="nn", signature="x, gate", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="SwiGLU-style gated product `x * (gate * sigmoid(gate))`.\n\n"
                  "Arguments:\n    x: Value tensor.\n    gate: Gate tensor.\n\nReturns:\n    Gated tensor.",
        ref="(lambda a, g: a * np.where(np.isneginf(g), 0.0, g * 0.5 * (1.0 + np.tanh(0.5 * np.where(np.isneginf(g), 0.0, g)))))(x.astype(np.result_type(x, y, np.float32)), y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, gate) promoted to float.\n"
             "- Stability: sigmoid(gate) via 0.5 * (1 + tanh(0.5 * gate)) and double where on -inf gate.",
        code='''def _swish_gated_pair(x, gate):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "swish_gated_pair"):
        return backend.ops.nn.swish_gated_pair(x, gate)
    x = backend.ops.convert_to_tensor(x)
    gate = backend.ops.convert_to_tensor(gate)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, gate.dtype))
    x = backend.ops.cast(x, dtype)
    gate = backend.ops.cast(gate, dtype)
    neg_inf = backend.ops.numpy.isneginf(gate)
    safe_g = backend.ops.numpy.where(neg_inf, backend.ops.numpy.zeros_like(gate), gate)
    half = backend.ops.cast(0.5, dtype)
    sig = backend.ops.numpy.multiply(half, backend.ops.numpy.add(backend.ops.cast(1.0, dtype), backend.ops.numpy.tanh(backend.ops.numpy.multiply(half, safe_g))))
    silu_g = backend.ops.numpy.where(neg_inf, backend.ops.numpy.zeros_like(safe_g), backend.ops.numpy.multiply(safe_g, sig))
    return backend.ops.numpy.multiply(x, silu_g)''',
    ),
    dict(
        name="cosine_embedding_loss", module="nn", signature="x, y, axis=-1", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Positive-pair cosine embedding loss `1 - cosine_similarity(x, y)` along `axis` with zero-norm guard.\n\n"
                  "Arguments:\n    x: First embedding tensor.\n    y: Second embedding tensor.\n    axis: Embedding axis.\n\nReturns:\n    Loss tensor in [0, 2].",
        ref="(lambda a, b: (lambda d, p: 1.0 - np.where(p == 0, 0.0, d / np.sqrt(np.where(p == 0, 1.0, p))))(np.sum(a * b, axis=-1), np.sum(a * a, axis=-1) * np.sum(b * b, axis=-1)))(x.astype(np.result_type(x, y, np.float32)), y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Autodiff: double where masks zero norm product to 1 before sqrt and division.",
        code='''def _cosine_embedding_loss(x, y, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "cosine_embedding_loss"):
        return backend.ops.nn.cosine_embedding_loss(x, y, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    dot = backend.ops.numpy.sum(backend.ops.numpy.multiply(x, y), axis=axis)
    prod = backend.ops.numpy.multiply(
        backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=axis),
        backend.ops.numpy.sum(backend.ops.numpy.square(y), axis=axis),
    )
    is_zero = backend.ops.numpy.equal(prod, backend.ops.cast(0.0, dtype))
    safe_prod = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(prod), prod)
    sim = backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(dot), backend.ops.numpy.divide(dot, backend.ops.numpy.sqrt(safe_prod)))
    return backend.ops.numpy.subtract(backend.ops.cast(1.0, dtype), sim)''',
        naive_code='''def _cosine_embedding_loss(x, y, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "cosine_embedding_loss"):
        return backend.ops.nn.cosine_embedding_loss(x, y, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    dot = backend.ops.numpy.sum(backend.ops.numpy.multiply(x, y), axis=axis)
    den = backend.ops.numpy.sqrt(backend.ops.numpy.multiply(backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=axis), backend.ops.numpy.sum(backend.ops.numpy.square(y), axis=axis)))
    return backend.ops.numpy.subtract(backend.ops.cast(1.0, dtype), backend.ops.numpy.where(backend.ops.numpy.equal(den, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(dot), backend.ops.numpy.divide(dot, den)))''',
    ),
    dict(
        name="smooth_l1_loss_elem", module="nn", signature="y_true, y_pred, beta=1.0", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="PyTorch-style Smooth L1 loss: `0.5 * e**2 / beta` if `|e| < beta`, else `|e| - 0.5 * beta`.\n\n"
                  "Arguments:\n    y_true: Target tensor.\n    y_pred: Predicted tensor.\n    beta: Positive transition threshold.\n\nReturns:\n    Elementwise Smooth L1 loss.",
        ref="(lambda e: np.where(e < 1.0, 0.5 * e * e, e - 0.5))(np.abs(x.astype(np.result_type(x, y, np.float32)) - y.astype(np.result_type(x, y, np.float32)))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, y_pred) promoted to float.\n"
             "- Composition: piecewise quadratic/linear transition at |e| == beta.",
        code='''def _smooth_l1_loss_elem(y_true, y_pred, beta=1.0):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "smooth_l1_loss_elem"):
        return backend.ops.nn.smooth_l1_loss_elem(y_true, y_pred, beta=beta)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    e = backend.ops.numpy.abs(backend.ops.numpy.subtract(y_true, y_pred))
    b = backend.ops.cast(beta, dtype)
    half_b = backend.ops.cast(0.5 * beta, dtype)
    quad = backend.ops.numpy.divide(backend.ops.numpy.multiply(backend.ops.cast(0.5, dtype), backend.ops.numpy.square(e)), b)
    lin = backend.ops.numpy.subtract(e, half_b)
    return backend.ops.numpy.where(backend.ops.numpy.less(e, b), quad, lin)''',
    ),
    dict(
        name="soft_iou_loss", module="nn", signature="y_true, y_pred, axis=-1", arity=2, domain="unit",
        differentiable=True, float_output=True,
        docstring="Soft IoU (Jaccard) segmentation loss `1 - sum(y_true * y_pred) / (sum(y_true) + sum(y_pred) - sum(y_true * y_pred))` along `axis`, returning `0` on empty masks.\n\n"
                  "Arguments:\n    y_true: Target probabilities in [0, 1).\n    y_pred: Predicted probabilities in [0, 1).\n    axis: Axis to reduce.\n\nReturns:\n    Soft IoU loss tensor.",
        ref="(lambda a, b: (lambda inter, union: np.where(union == 0, 0.0, 1.0 - inter / np.where(union == 0, 1.0, union)))(np.sum(a * b, axis=-1), np.sum(a, axis=-1) + np.sum(b, axis=-1) - np.sum(a * b, axis=-1)))(x.astype(np.result_type(x, y, np.float32)), y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, y_pred) promoted to float.\n"
             "- Autodiff: double where masks zero union to 1 before dividing, returning 0 on empty masks.",
        code='''def _soft_iou_loss(y_true, y_pred, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "soft_iou_loss"):
        return backend.ops.nn.soft_iou_loss(y_true, y_pred, axis=axis)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    inter = backend.ops.numpy.sum(backend.ops.numpy.multiply(y_true, y_pred), axis=axis)
    union = backend.ops.numpy.subtract(
        backend.ops.numpy.add(backend.ops.numpy.sum(y_true, axis=axis), backend.ops.numpy.sum(y_pred, axis=axis)),
        inter,
    )
    is_zero = backend.ops.numpy.equal(union, backend.ops.cast(0.0, dtype))
    safe_u = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(union), union)
    val = backend.ops.numpy.subtract(backend.ops.cast(1.0, dtype), backend.ops.numpy.divide(inter, safe_u))
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(val), val)''',
        naive_code='''def _soft_iou_loss(y_true, y_pred, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "soft_iou_loss"):
        return backend.ops.nn.soft_iou_loss(y_true, y_pred, axis=axis)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    inter = backend.ops.numpy.sum(backend.ops.numpy.multiply(y_true, y_pred), axis=axis)
    union = backend.ops.numpy.subtract(backend.ops.numpy.add(backend.ops.numpy.sum(y_true, axis=axis), backend.ops.numpy.sum(y_pred, axis=axis)), inter)
    return backend.ops.numpy.where(backend.ops.numpy.equal(union, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(inter), backend.ops.numpy.subtract(backend.ops.cast(1.0, dtype), backend.ops.numpy.divide(inter, union)))''',
    ),
    dict(
        name="temperature_softmax", module="nn", signature="logits, temperature=2.0, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Temperature-scaled softmax `softmax(logits / temperature, axis)` with max-shift stability.\n\n"
                  "Arguments:\n    logits: Input logits.\n    temperature: Positive temperature.\n    axis: Axis to normalize.\n\nReturns:\n    Probability tensor.",
        ref="(lambda z: np.exp(z) / np.sum(np.exp(z), axis=-1, keepdims=True))((x.astype(np.result_type(x, np.float32)) / 2.0) - np.max(x.astype(np.result_type(x, np.float32)) / 2.0, axis=-1, keepdims=True)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(logits).\n"
             "- Stability: divides by temperature, shifts by max along axis, then normalizes exp(shifted).",
        code='''def _temperature_softmax(logits, temperature=2.0, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "temperature_softmax"):
        return backend.ops.nn.temperature_softmax(logits, temperature=temperature, axis=axis)
    logits = backend.ops.convert_to_tensor(logits)
    dtype = dtypes.promote_to_float_dtype(logits.dtype)
    logits = backend.ops.cast(logits, dtype)
    scaled = backend.ops.numpy.divide(logits, backend.ops.cast(temperature, dtype))
    shifted = backend.ops.numpy.subtract(scaled, backend.ops.numpy.max(scaled, axis=axis, keepdims=True))
    e = backend.ops.numpy.exp(shifted)
    return backend.ops.numpy.divide(e, backend.ops.numpy.sum(e, axis=axis, keepdims=True))''',
    ),
    dict(
        name="glu_tanh_pair", module="nn", signature="x, gate", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Tanh-gated linear unit `x * tanh(gate)`.\n\n"
                  "Arguments:\n    x: Value tensor.\n    gate: Gate tensor.\n\nReturns:\n    Gated tensor.",
        ref="(x.astype(np.result_type(x, y, np.float32)) * np.tanh(y.astype(np.result_type(x, y, np.float32)))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, gate) promoted to float.\n"
             "- Composition: multiply(x, tanh(gate)).",
        code='''def _glu_tanh_pair(x, gate):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "glu_tanh_pair"):
        return backend.ops.nn.glu_tanh_pair(x, gate)
    x = backend.ops.convert_to_tensor(x)
    gate = backend.ops.convert_to_tensor(gate)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, gate.dtype))
    x = backend.ops.cast(x, dtype)
    gate = backend.ops.cast(gate, dtype)
    return backend.ops.numpy.multiply(x, backend.ops.numpy.tanh(gate))''',
    ),
    dict(
        name="glu_relu_pair", module="nn", signature="x, gate", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="ReGLU-style gated linear unit `x * max(gate, 0)`.\n\n"
                  "Arguments:\n    x: Value tensor.\n    gate: Gate tensor.\n\nReturns:\n    Gated tensor.",
        ref="(x.astype(np.result_type(x, y, np.float32)) * np.maximum(y.astype(np.result_type(x, y, np.float32)), 0.0)).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, gate) promoted to float.\n"
             "- Composition: multiply(x, maximum(gate, 0)).",
        code='''def _glu_relu_pair(x, gate):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "glu_relu_pair"):
        return backend.ops.nn.glu_relu_pair(x, gate)
    x = backend.ops.convert_to_tensor(x)
    gate = backend.ops.convert_to_tensor(gate)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, gate.dtype))
    x = backend.ops.cast(x, dtype)
    gate = backend.ops.cast(gate, dtype)
    return backend.ops.numpy.multiply(x, backend.ops.numpy.maximum(gate, backend.ops.cast(0.0, dtype)))''',
    ),
    dict(
        name="snake_act", module="nn", signature="x, freq=1.0", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Snake periodic activation `x + sin(freq * x)**2 / freq` (Ziyin et al., NeurIPS 2020).\n\n"
                  "Arguments:\n    x: Input tensor.\n    freq: Positive frequency parameter.\n\nReturns:\n    Activated tensor.",
        ref="(x.astype(np.result_type(x, np.float32)) + np.square(np.sin(x.astype(np.result_type(x, np.float32))))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: x + square(sin(freq * x)) / freq.",
        code='''def _snake_act(x, freq=1.0):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "snake_act"):
        return backend.ops.nn.snake_act(x, freq=freq)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    f = backend.ops.cast(freq, dtype)
    s = backend.ops.numpy.sin(backend.ops.numpy.multiply(f, x))
    return backend.ops.numpy.add(x, backend.ops.numpy.divide(backend.ops.numpy.square(s), f))''',
    ),
    dict(
        name="mish_approx_tanh", module="nn", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Scaled smooth non-monotonic activation `x * tanh(0.5 * softplus(2 * x))`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Activated tensor.",
        ref="np.where(np.isneginf(x), 0.0, x * np.tanh(0.5 * (np.maximum(2.0 * x, 0.0) + np.log1p(np.exp(-np.abs(2.0 * x)))))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Stability: stable softplus(2x) and double where guarding -inf * 0 -> 0.",
        code='''def _mish_approx_tanh(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "mish_approx_tanh"):
        return backend.ops.nn.mish_approx_tanh(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    neg_inf = backend.ops.numpy.isneginf(x)
    safe_x = backend.ops.numpy.where(neg_inf, backend.ops.numpy.zeros_like(x), x)
    two_x = backend.ops.numpy.multiply(backend.ops.cast(2.0, dtype), safe_x)
    sp2 = backend.ops.numpy.add(
        backend.ops.numpy.maximum(two_x, backend.ops.cast(0.0, dtype)),
        backend.ops.numpy.log1p(backend.ops.numpy.exp(backend.ops.numpy.negative(backend.ops.numpy.abs(two_x)))),
    )
    val = backend.ops.numpy.multiply(safe_x, backend.ops.numpy.tanh(backend.ops.numpy.multiply(backend.ops.cast(0.5, dtype), sp2)))
    return backend.ops.numpy.where(neg_inf, backend.ops.numpy.zeros_like(val), val)''',
    ),
    dict(
        name="hard_elish_act", module="nn", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="HardELiSH activation: `x * max(0, min(1, (x + 1)/2))` for `x >= 0`, else `(exp(x) - 1) * max(0, min(1, (x + 1)/2))`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Activated tensor.",
        ref="(lambda hs: np.where(x >= 0.0, x * hs, np.expm1(np.minimum(x, 0.0)) * hs))(np.clip(0.5 * (x.astype(np.result_type(x, np.float32)) + 1.0), 0.0, 1.0)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: double where masks x >= 0 to 0 before expm1(x) so +inf never enters expm1.",
        code='''def _hard_elish_act(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "hard_elish_act"):
        return backend.ops.nn.hard_elish_act(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    zero = backend.ops.cast(0.0, dtype)
    one = backend.ops.cast(1.0, dtype)
    hs = backend.ops.numpy.clip(
        backend.ops.numpy.multiply(backend.ops.cast(0.5, dtype), backend.ops.numpy.add(x, one)),
        zero,
        one,
    )
    pos = backend.ops.numpy.greater_equal(x, zero)
    safe_neg = backend.ops.numpy.where(pos, backend.ops.numpy.zeros_like(x), x)
    neg_val = backend.ops.numpy.multiply(backend.ops.numpy.expm1(safe_neg), hs)
    return backend.ops.numpy.where(pos, backend.ops.numpy.multiply(x, hs), neg_val)''',
        naive_code='''def _hard_elish_act(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "hard_elish_act"):
        return backend.ops.nn.hard_elish_act(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    hs = backend.ops.numpy.clip(backend.ops.numpy.multiply(backend.ops.cast(0.5, dtype), backend.ops.numpy.add(x, backend.ops.cast(1.0, dtype))), backend.ops.cast(0.0, dtype), backend.ops.cast(1.0, dtype))
    return backend.ops.numpy.where(backend.ops.numpy.greater_equal(x, backend.ops.cast(0.0, dtype)), backend.ops.numpy.multiply(x, hs), backend.ops.numpy.multiply(backend.ops.numpy.expm1(x), hs))''',
    ),
    dict(
        name="log_sigmoid_act", module="nn", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Numerically stable log-sigmoid `-softplus(-x)` computed as `min(x, 0) - log1p(exp(-|x|))`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Log-sigmoid tensor.",
        ref="(np.minimum(x.astype(np.result_type(x, np.float32)), 0.0) - np.log1p(np.exp(-np.abs(x.astype(np.result_type(x, np.float32)))))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Stability: min(x, 0) - log1p(exp(-|x|)) avoids overflow for large negative x.",
        code='''def _log_sigmoid_act(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.nn, "log_sigmoid_act"):
        return backend.ops.nn.log_sigmoid_act(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.subtract(
        backend.ops.numpy.minimum(x, backend.ops.cast(0.0, dtype)),
        backend.ops.numpy.log1p(backend.ops.numpy.exp(backend.ops.numpy.negative(backend.ops.numpy.abs(x)))),
    )''',
    ),
]
