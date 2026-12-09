"""Curated synthetic Keras 3 backend-agnostic op catalog — Part 2 (50 tasks).

Contains:
  - Family 2 (Part B): Axis reductions & statistics (26 tasks)
  - Family 3 (Part A): Shape & layout ops, rank-safe across 1D/2D/3D (24 tasks)
"""

TASKS = [
    # =========================================================================
    # FAMILY 2 (Part B): Axis Reductions & Statistics (26 tasks)
    # =========================================================================
    dict(
        name="prob_cross_entropy_axis", module="numpy", signature="p, q, axis=-1, keepdims=False", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Cross-entropy `-sum(p_norm * log(q_norm))` of positive weight tensors normalized along `axis`.\n\n"
                  "Arguments:\n    p: Target positive weights.\n    q: Predicted positive weights.\n    axis: Axis to normalize and reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Cross-entropy tensor.",
        ref="(lambda pn, qn: -np.sum(pn * np.log(qn), axis=-1))((x / np.sum(x, axis=-1, keepdims=True)).astype(np.result_type(x, y, np.float32)), (y / np.sum(y, axis=-1, keepdims=True)).astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(p, q) promoted to float.\n"
             "- Composition: normalizes p and q along axis, then reduces -sum(pn * log(qn)).",
        code='''def _prob_cross_entropy_axis(p, q, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "prob_cross_entropy_axis"):
        return backend.ops.numpy.prob_cross_entropy_axis(p, q, axis=axis, keepdims=keepdims)
    p = backend.ops.convert_to_tensor(p)
    q = backend.ops.convert_to_tensor(q)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(p.dtype, q.dtype))
    p = backend.ops.cast(p, dtype)
    q = backend.ops.cast(q, dtype)
    pn = backend.ops.numpy.divide(p, backend.ops.numpy.sum(p, axis=axis, keepdims=True))
    qn = backend.ops.numpy.divide(q, backend.ops.numpy.sum(q, axis=axis, keepdims=True))
    return backend.ops.numpy.negative(
        backend.ops.numpy.sum(backend.ops.numpy.multiply(pn, backend.ops.numpy.log(qn)), axis=axis, keepdims=keepdims)
    )''',
    ),
    dict(
        name="prob_kl_div_axis", module="numpy", signature="p, q, axis=-1, keepdims=False", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="KL divergence `sum(p_norm * log(p_norm / q_norm))` of positive weights normalized along `axis`.\n\n"
                  "Arguments:\n    p: Target positive weights.\n    q: Predicted positive weights.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    KL divergence tensor.",
        ref="(lambda pn, qn: np.sum(pn * (np.log(pn) - np.log(qn)), axis=-1))((x / np.sum(x, axis=-1, keepdims=True)).astype(np.result_type(x, y, np.float32)), (y / np.sum(y, axis=-1, keepdims=True)).astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(p, q) promoted to float.\n"
             "- Composition: normalizes p and q along axis and reduces sum(pn * (log(pn) - log(qn))).",
        code='''def _prob_kl_div_axis(p, q, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "prob_kl_div_axis"):
        return backend.ops.numpy.prob_kl_div_axis(p, q, axis=axis, keepdims=keepdims)
    p = backend.ops.convert_to_tensor(p)
    q = backend.ops.convert_to_tensor(q)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(p.dtype, q.dtype))
    p = backend.ops.cast(p, dtype)
    q = backend.ops.cast(q, dtype)
    pn = backend.ops.numpy.divide(p, backend.ops.numpy.sum(p, axis=axis, keepdims=True))
    qn = backend.ops.numpy.divide(q, backend.ops.numpy.sum(q, axis=axis, keepdims=True))
    diff = backend.ops.numpy.subtract(backend.ops.numpy.log(pn), backend.ops.numpy.log(qn))
    return backend.ops.numpy.sum(backend.ops.numpy.multiply(pn, diff), axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="prob_js_div_axis", module="numpy", signature="p, q, axis=-1, keepdims=False", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Jensen-Shannon divergence between normalized positive distributions `p` and `q` along `axis`.\n\n"
                  "Arguments:\n    p: First positive weights.\n    q: Second positive weights.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    JS divergence tensor.",
        ref="(lambda pn, qn: (lambda m: 0.5 * np.sum(pn * np.log(pn / m) + qn * np.log(qn / m), axis=-1))(0.5 * (pn + qn)))((x / np.sum(x, axis=-1, keepdims=True)).astype(np.result_type(x, y, np.float32)), (y / np.sum(y, axis=-1, keepdims=True)).astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(p, q) promoted to float.\n"
             "- Composition: computes midpoint m = 0.5 * (pn + qn) and averages KL(pn||m) and KL(qn||m).",
        code='''def _prob_js_div_axis(p, q, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "prob_js_div_axis"):
        return backend.ops.numpy.prob_js_div_axis(p, q, axis=axis, keepdims=keepdims)
    p = backend.ops.convert_to_tensor(p)
    q = backend.ops.convert_to_tensor(q)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(p.dtype, q.dtype))
    p = backend.ops.cast(p, dtype)
    q = backend.ops.cast(q, dtype)
    half = backend.ops.cast(0.5, dtype)
    pn = backend.ops.numpy.divide(p, backend.ops.numpy.sum(p, axis=axis, keepdims=True))
    qn = backend.ops.numpy.divide(q, backend.ops.numpy.sum(q, axis=axis, keepdims=True))
    m = backend.ops.numpy.multiply(half, backend.ops.numpy.add(pn, qn))
    lm = backend.ops.numpy.log(m)
    t1 = backend.ops.numpy.multiply(pn, backend.ops.numpy.subtract(backend.ops.numpy.log(pn), lm))
    t2 = backend.ops.numpy.multiply(qn, backend.ops.numpy.subtract(backend.ops.numpy.log(qn), lm))
    return backend.ops.numpy.multiply(half, backend.ops.numpy.sum(backend.ops.numpy.add(t1, t2), axis=axis, keepdims=keepdims))''',
    ),
    dict(
        name="renyi_entropy_alpha2", module="numpy", signature="p, axis=-1, keepdims=False", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Collision (Renyi alpha=2) entropy `-log(sum(p_norm**2))` along `axis` for positive weights.\n\n"
                  "Arguments:\n    p: Positive weights tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Renyi-2 entropy tensor.",
        ref="(-np.log(np.sum(np.square(x.astype(np.result_type(x, np.float32)) / np.sum(x.astype(np.result_type(x, np.float32)), axis=-1, keepdims=True)), axis=-1))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(p).\n"
             "- Composition: normalizes p along axis and returns -log(sum(q**2)).",
        code='''def _renyi_entropy_alpha2(p, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "renyi_entropy_alpha2"):
        return backend.ops.numpy.renyi_entropy_alpha2(p, axis=axis, keepdims=keepdims)
    p = backend.ops.convert_to_tensor(p)
    dtype = dtypes.promote_to_float_dtype(p.dtype)
    p = backend.ops.cast(p, dtype)
    q = backend.ops.numpy.divide(p, backend.ops.numpy.sum(p, axis=axis, keepdims=True))
    return backend.ops.numpy.negative(
        backend.ops.numpy.log(backend.ops.numpy.sum(backend.ops.numpy.square(q), axis=axis, keepdims=keepdims))
    )''',
    ),
    dict(
        name="herfindahl_index_axis", module="numpy", signature="p, axis=-1, keepdims=False", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Herfindahl-Hirschman concentration index `sum((p / sum(p))**2)` along `axis`.\n\n"
                  "Arguments:\n    p: Positive weights tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Concentration index tensor in (0, 1].",
        ref="np.sum(np.square(x.astype(np.result_type(x, np.float32)) / np.sum(x.astype(np.result_type(x, np.float32)), axis=-1, keepdims=True)), axis=-1).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(p).\n"
             "- Composition: normalizes p along axis and sums squared shares.",
        code='''def _herfindahl_index_axis(p, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "herfindahl_index_axis"):
        return backend.ops.numpy.herfindahl_index_axis(p, axis=axis, keepdims=keepdims)
    p = backend.ops.convert_to_tensor(p)
    dtype = dtypes.promote_to_float_dtype(p.dtype)
    p = backend.ops.cast(p, dtype)
    q = backend.ops.numpy.divide(p, backend.ops.numpy.sum(p, axis=axis, keepdims=True))
    return backend.ops.numpy.sum(backend.ops.numpy.square(q), axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="l1_norm_axis", module="numpy", signature="x, axis=-1, keepdims=False", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="L1 norm `sum(|x|, axis)` along `axis`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    L1 norm tensor.",
        ref="np.sum(np.abs(x.astype(np.result_type(x, np.float32))), axis=-1).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: sum(abs(x), axis=axis, keepdims=keepdims).",
        code='''def _l1_norm_axis(x, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "l1_norm_axis"):
        return backend.ops.numpy.l1_norm_axis(x, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.sum(backend.ops.numpy.abs(x), axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="l2_norm_safe_axis", module="numpy", signature="x, axis=-1, keepdims=False", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="L2 norm `sqrt(sum(x**2, axis))` with a zero-norm autodiff guard.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    L2 norm tensor.",
        ref="np.sqrt(np.sum(np.square(x.astype(np.result_type(x, np.float32))), axis=-1)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: double where guards sum(x**2) == 0 before sqrt so all-zero slices have finite gradients.",
        code='''def _l2_norm_safe_axis(x, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "l2_norm_safe_axis"):
        return backend.ops.numpy.l2_norm_safe_axis(x, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    s2 = backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=axis, keepdims=keepdims)
    is_zero = backend.ops.numpy.equal(s2, backend.ops.cast(0.0, dtype))
    safe_s2 = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(s2), s2)
    out = backend.ops.numpy.sqrt(safe_s2)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(out), out)''',
        naive_code='''def _l2_norm_safe_axis(x, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "l2_norm_safe_axis"):
        return backend.ops.numpy.l2_norm_safe_axis(x, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.sqrt(backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=axis, keepdims=keepdims))''',
    ),
    dict(
        name="linf_norm_axis", module="numpy", signature="x, axis=-1, keepdims=False", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="L-infinity norm `max(|x|, axis)` along `axis`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    L-infinity norm tensor.",
        ref="np.max(np.abs(x.astype(np.result_type(x, np.float32))), axis=-1).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: max(abs(x), axis=axis, keepdims=keepdims).",
        code='''def _linf_norm_axis(x, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "linf_norm_axis"):
        return backend.ops.numpy.linf_norm_axis(x, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.max(backend.ops.numpy.abs(x), axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="weighted_mean_axis", module="numpy", signature="x, w, axis=-1, keepdims=False", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Weighted mean `sum(x * w, axis) / sum(w, axis)` for positive weights `w`.\n\n"
                  "Arguments:\n    x: Values tensor.\n    w: Positive weights tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Weighted mean tensor.",
        ref="(np.sum(x.astype(np.result_type(x, y, np.float32)) * y.astype(np.result_type(x, y, np.float32)), axis=-1) / np.sum(y.astype(np.result_type(x, y, np.float32)), axis=-1)).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, w) promoted to float.\n"
             "- Composition: sum(x * w, axis) / sum(w, axis).",
        code='''def _weighted_mean_axis(x, w, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "weighted_mean_axis"):
        return backend.ops.numpy.weighted_mean_axis(x, w, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    w = backend.ops.convert_to_tensor(w)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, w.dtype))
    x = backend.ops.cast(x, dtype)
    w = backend.ops.cast(w, dtype)
    return backend.ops.numpy.divide(
        backend.ops.numpy.sum(backend.ops.numpy.multiply(x, w), axis=axis, keepdims=keepdims),
        backend.ops.numpy.sum(w, axis=axis, keepdims=keepdims),
    )''',
    ),
    dict(
        name="weighted_var_axis", module="numpy", signature="x, w, axis=-1, keepdims=False", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Weighted variance `sum(w * (x - mu_w)**2) / sum(w)` along `axis` for positive weights.\n\n"
                  "Arguments:\n    x: Values tensor.\n    w: Positive weights tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Weighted variance tensor.",
        ref="(lambda a, b: (lambda mu: np.sum(b * np.square(a - mu), axis=-1) / np.sum(b, axis=-1))(np.sum(a * b, axis=-1, keepdims=True) / np.sum(b, axis=-1, keepdims=True)))(x.astype(np.result_type(x, y, np.float32)), y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, w) promoted to float.\n"
             "- Composition: computes weighted mean with keepdims=True, then weighted mean of squared deviations.",
        code='''def _weighted_var_axis(x, w, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "weighted_var_axis"):
        return backend.ops.numpy.weighted_var_axis(x, w, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    w = backend.ops.convert_to_tensor(w)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, w.dtype))
    x = backend.ops.cast(x, dtype)
    w = backend.ops.cast(w, dtype)
    w_sum_keep = backend.ops.numpy.sum(w, axis=axis, keepdims=True)
    mu = backend.ops.numpy.divide(backend.ops.numpy.sum(backend.ops.numpy.multiply(x, w), axis=axis, keepdims=True), w_sum_keep)
    sq_dev = backend.ops.numpy.square(backend.ops.numpy.subtract(x, mu))
    return backend.ops.numpy.divide(
        backend.ops.numpy.sum(backend.ops.numpy.multiply(w, sq_dev), axis=axis, keepdims=keepdims),
        backend.ops.numpy.sum(w, axis=axis, keepdims=keepdims),
    )''',
    ),
    dict(
        name="rmse_axis", module="numpy", signature="x, y, axis=-1, keepdims=False", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Root mean squared error `sqrt(mean((x - y)**2, axis))` with a zero-error autodiff guard.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    RMSE tensor.",
        ref="np.sqrt(np.mean(np.square(x.astype(np.result_type(x, y, np.float32)) - y.astype(np.result_type(x, y, np.float32))), axis=-1)).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Autodiff: double where masks mse == 0 before sqrt so identical inputs yield finite gradients.",
        code='''def _rmse_axis(x, y, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "rmse_axis"):
        return backend.ops.numpy.rmse_axis(x, y, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    mse = backend.ops.numpy.mean(backend.ops.numpy.square(backend.ops.numpy.subtract(x, y)), axis=axis, keepdims=keepdims)
    is_zero = backend.ops.numpy.equal(mse, backend.ops.cast(0.0, dtype))
    safe_mse = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(mse), mse)
    out = backend.ops.numpy.sqrt(safe_mse)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(out), out)''',
        naive_code='''def _rmse_axis(x, y, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "rmse_axis"):
        return backend.ops.numpy.rmse_axis(x, y, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    return backend.ops.numpy.sqrt(backend.ops.numpy.mean(backend.ops.numpy.square(backend.ops.numpy.subtract(x, y)), axis=axis, keepdims=keepdims))''',
    ),
    dict(
        name="mae_axis", module="numpy", signature="x, y, axis=-1, keepdims=False", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Mean absolute error `mean(|x - y|, axis)` along `axis`.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    MAE tensor.",
        ref="np.mean(np.abs(x.astype(np.result_type(x, y, np.float32)) - y.astype(np.result_type(x, y, np.float32))), axis=-1).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Composition: mean(abs(x - y), axis=axis, keepdims=keepdims).",
        code='''def _mae_axis(x, y, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mae_axis"):
        return backend.ops.numpy.mae_axis(x, y, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    return backend.ops.numpy.mean(backend.ops.numpy.abs(backend.ops.numpy.subtract(x, y)), axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="covariance_pair_axis", module="numpy", signature="x, y, axis=-1, keepdims=False", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Population covariance `mean((x - mean(x)) * (y - mean(y)), axis)` along `axis`.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Covariance tensor.",
        ref="(lambda a, b: np.mean((a - np.mean(a, axis=-1, keepdims=True)) * (b - np.mean(b, axis=-1, keepdims=True)), axis=-1))(x.astype(np.result_type(x, y, np.float32)), y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Composition: centers both x and y along axis, then takes mean of their product.",
        code='''def _covariance_pair_axis(x, y, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "covariance_pair_axis"):
        return backend.ops.numpy.covariance_pair_axis(x, y, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    cx = backend.ops.numpy.subtract(x, backend.ops.numpy.mean(x, axis=axis, keepdims=True))
    cy = backend.ops.numpy.subtract(y, backend.ops.numpy.mean(y, axis=axis, keepdims=True))
    return backend.ops.numpy.mean(backend.ops.numpy.multiply(cx, cy), axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="pearson_pair_axis", module="numpy", signature="x, y, axis=-1, keepdims=False", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Pearson correlation between paired tensors `x` and `y` along `axis`, returning `0` on constant slices.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Correlation tensor in [-1, 1].",
        ref="(lambda a, b: (lambda cx, cy: (lambda vx, vy: np.where((vx == 0) | (vy == 0), 0.0, np.sum(cx * cy, axis=-1) / np.sqrt(np.where((vx == 0) | (vy == 0), 1.0, vx * vy))))(np.sum(cx*cx, axis=-1), np.sum(cy*cy, axis=-1)))(a - np.mean(a, axis=-1, keepdims=True), b - np.mean(b, axis=-1, keepdims=True)))(x.astype(np.result_type(x, y, np.float32)), y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Autodiff: double where masks zero variance product before sqrt and division, returning 0 on constant slices.",
        code='''def _pearson_pair_axis(x, y, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "pearson_pair_axis"):
        return backend.ops.numpy.pearson_pair_axis(x, y, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    cx = backend.ops.numpy.subtract(x, backend.ops.numpy.mean(x, axis=axis, keepdims=True))
    cy = backend.ops.numpy.subtract(y, backend.ops.numpy.mean(y, axis=axis, keepdims=True))
    num = backend.ops.numpy.sum(backend.ops.numpy.multiply(cx, cy), axis=axis, keepdims=keepdims)
    vx = backend.ops.numpy.sum(backend.ops.numpy.square(cx), axis=axis, keepdims=keepdims)
    vy = backend.ops.numpy.sum(backend.ops.numpy.square(cy), axis=axis, keepdims=keepdims)
    prod = backend.ops.numpy.multiply(vx, vy)
    is_zero = backend.ops.numpy.equal(prod, backend.ops.cast(0.0, dtype))
    safe_prod = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(prod), prod)
    val = backend.ops.numpy.divide(num, backend.ops.numpy.sqrt(safe_prod))
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(val), val)''',
        naive_code='''def _pearson_pair_axis(x, y, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "pearson_pair_axis"):
        return backend.ops.numpy.pearson_pair_axis(x, y, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    cx = backend.ops.numpy.subtract(x, backend.ops.numpy.mean(x, axis=axis, keepdims=True))
    cy = backend.ops.numpy.subtract(y, backend.ops.numpy.mean(y, axis=axis, keepdims=True))
    num = backend.ops.numpy.sum(backend.ops.numpy.multiply(cx, cy), axis=axis, keepdims=keepdims)
    den = backend.ops.numpy.sqrt(backend.ops.numpy.multiply(backend.ops.numpy.sum(backend.ops.numpy.square(cx), axis=axis, keepdims=keepdims), backend.ops.numpy.sum(backend.ops.numpy.square(cy), axis=axis, keepdims=keepdims)))
    return backend.ops.numpy.where(backend.ops.numpy.equal(den, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(num), backend.ops.numpy.divide(num, den))''',
    ),
    dict(
        name="bhattacharyya_coeff_axis", module="numpy", signature="p, q, axis=-1, keepdims=False", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Bhattacharyya coefficient `sum(sqrt(p_norm * q_norm))` of normalized positive distributions along `axis`.\n\n"
                  "Arguments:\n    p: First positive weights.\n    q: Second positive weights.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Coefficient tensor in (0, 1].",
        ref="(lambda pn, qn: np.sum(np.sqrt(pn * qn), axis=-1))((x / np.sum(x, axis=-1, keepdims=True)).astype(np.result_type(x, y, np.float32)), (y / np.sum(y, axis=-1, keepdims=True)).astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(p, q) promoted to float.\n"
             "- Composition: normalizes p and q along axis and sums sqrt(pn * qn).",
        code='''def _bhattacharyya_coeff_axis(p, q, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "bhattacharyya_coeff_axis"):
        return backend.ops.numpy.bhattacharyya_coeff_axis(p, q, axis=axis, keepdims=keepdims)
    p = backend.ops.convert_to_tensor(p)
    q = backend.ops.convert_to_tensor(q)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(p.dtype, q.dtype))
    p = backend.ops.cast(p, dtype)
    q = backend.ops.cast(q, dtype)
    pn = backend.ops.numpy.divide(p, backend.ops.numpy.sum(p, axis=axis, keepdims=True))
    qn = backend.ops.numpy.divide(q, backend.ops.numpy.sum(q, axis=axis, keepdims=True))
    return backend.ops.numpy.sum(backend.ops.numpy.sqrt(backend.ops.numpy.multiply(pn, qn)), axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="tv_distance_axis", module="numpy", signature="p, q, axis=-1, keepdims=False", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Total variation distance `0.5 * sum(|p_norm - q_norm|)` of normalized positive distributions along `axis`.\n\n"
                  "Arguments:\n    p: First positive weights.\n    q: Second positive weights.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    TV distance tensor in [0, 1].",
        ref="(lambda pn, qn: 0.5 * np.sum(np.abs(pn - qn), axis=-1))((x / np.sum(x, axis=-1, keepdims=True)).astype(np.result_type(x, y, np.float32)), (y / np.sum(y, axis=-1, keepdims=True)).astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(p, q) promoted to float.\n"
             "- Composition: normalizes p and q along axis and computes 0.5 * sum(abs(pn - qn)).",
        code='''def _tv_distance_axis(p, q, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "tv_distance_axis"):
        return backend.ops.numpy.tv_distance_axis(p, q, axis=axis, keepdims=keepdims)
    p = backend.ops.convert_to_tensor(p)
    q = backend.ops.convert_to_tensor(q)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(p.dtype, q.dtype))
    p = backend.ops.cast(p, dtype)
    q = backend.ops.cast(q, dtype)
    pn = backend.ops.numpy.divide(p, backend.ops.numpy.sum(p, axis=axis, keepdims=True))
    qn = backend.ops.numpy.divide(q, backend.ops.numpy.sum(q, axis=axis, keepdims=True))
    return backend.ops.numpy.multiply(
        backend.ops.cast(0.5, dtype),
        backend.ops.numpy.sum(backend.ops.numpy.abs(backend.ops.numpy.subtract(pn, qn)), axis=axis, keepdims=keepdims),
    )''',
    ),
    dict(
        name="chi2_divergence_axis", module="numpy", signature="p, q, axis=-1, keepdims=False", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Pearson chi-squared divergence `sum((p_norm - q_norm)**2 / q_norm)` along `axis`.\n\n"
                  "Arguments:\n    p: Target positive weights.\n    q: Reference positive weights.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Chi-squared divergence tensor.",
        ref="(lambda pn, qn: np.sum(np.square(pn - qn) / qn, axis=-1))((x / np.sum(x, axis=-1, keepdims=True)).astype(np.result_type(x, y, np.float32)), (y / np.sum(y, axis=-1, keepdims=True)).astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(p, q) promoted to float.\n"
             "- Composition: normalizes p and q along axis and reduces sum((pn - qn)**2 / qn).",
        code='''def _chi2_divergence_axis(p, q, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "chi2_divergence_axis"):
        return backend.ops.numpy.chi2_divergence_axis(p, q, axis=axis, keepdims=keepdims)
    p = backend.ops.convert_to_tensor(p)
    q = backend.ops.convert_to_tensor(q)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(p.dtype, q.dtype))
    p = backend.ops.cast(p, dtype)
    q = backend.ops.cast(q, dtype)
    pn = backend.ops.numpy.divide(p, backend.ops.numpy.sum(p, axis=axis, keepdims=True))
    qn = backend.ops.numpy.divide(q, backend.ops.numpy.sum(q, axis=axis, keepdims=True))
    return backend.ops.numpy.sum(
        backend.ops.numpy.divide(backend.ops.numpy.square(backend.ops.numpy.subtract(pn, qn)), qn),
        axis=axis,
        keepdims=keepdims,
    )''',
    ),
    dict(
        name="bray_curtis_axis", module="numpy", signature="x, y, axis=-1, keepdims=False", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Bray-Curtis dissimilarity `sum(|x - y|) / sum(|x + y|)` along `axis`, returning `0` when denominator is `0`.\n\n"
                  "Arguments:\n    x: First non-negative tensor.\n    y: Second non-negative tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Dissimilarity tensor in [0, 1].",
        ref="(lambda a, b: (lambda num, den: np.where(den == 0, 0.0, num / np.where(den == 0, 1.0, den)))(np.sum(np.abs(a - b), axis=-1), np.sum(np.abs(a + b), axis=-1)))(x.astype(np.result_type(x, y, np.float32)), y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Autodiff: double where masks zero denominator to 1 before dividing, returning 0 on all-zero slices.",
        code='''def _bray_curtis_axis(x, y, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "bray_curtis_axis"):
        return backend.ops.numpy.bray_curtis_axis(x, y, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    num = backend.ops.numpy.sum(backend.ops.numpy.abs(backend.ops.numpy.subtract(x, y)), axis=axis, keepdims=keepdims)
    den = backend.ops.numpy.sum(backend.ops.numpy.abs(backend.ops.numpy.add(x, y)), axis=axis, keepdims=keepdims)
    is_zero = backend.ops.numpy.equal(den, backend.ops.cast(0.0, dtype))
    safe_den = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(den), den)
    val = backend.ops.numpy.divide(num, safe_den)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(val), val)''',
        naive_code='''def _bray_curtis_axis(x, y, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "bray_curtis_axis"):
        return backend.ops.numpy.bray_curtis_axis(x, y, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    num = backend.ops.numpy.sum(backend.ops.numpy.abs(backend.ops.numpy.subtract(x, y)), axis=axis, keepdims=keepdims)
    den = backend.ops.numpy.sum(backend.ops.numpy.abs(backend.ops.numpy.add(x, y)), axis=axis, keepdims=keepdims)
    return backend.ops.numpy.where(backend.ops.numpy.equal(den, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(num), backend.ops.numpy.divide(num, den))''',
    ),
    dict(
        name="canberra_dist_axis", module="numpy", signature="x, y, axis=-1, keepdims=False", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Canberra distance `sum(|x - y| / (|x| + |y|))` along `axis`, treating `0 / 0` terms as `0`.\n\n"
                  "Arguments:\n    x: First non-negative tensor.\n    y: Second non-negative tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Canberra distance tensor.",
        ref="(lambda a, b: np.sum(np.where((np.abs(a) + np.abs(b)) == 0, 0.0, np.abs(a - b) / np.where((np.abs(a) + np.abs(b)) == 0, 1.0, np.abs(a) + np.abs(b))), axis=-1))(x.astype(np.result_type(x, y, np.float32)), y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Autodiff: double where masks elementwise zero denominators to 1 before dividing, then zeros those terms.",
        code='''def _canberra_dist_axis(x, y, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "canberra_dist_axis"):
        return backend.ops.numpy.canberra_dist_axis(x, y, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    den = backend.ops.numpy.add(backend.ops.numpy.abs(x), backend.ops.numpy.abs(y))
    is_zero = backend.ops.numpy.equal(den, backend.ops.cast(0.0, dtype))
    safe_den = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(den), den)
    terms = backend.ops.numpy.divide(backend.ops.numpy.abs(backend.ops.numpy.subtract(x, y)), safe_den)
    terms = backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(terms), terms)
    return backend.ops.numpy.sum(terms, axis=axis, keepdims=keepdims)''',
        naive_code='''def _canberra_dist_axis(x, y, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "canberra_dist_axis"):
        return backend.ops.numpy.canberra_dist_axis(x, y, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    den = backend.ops.numpy.add(backend.ops.numpy.abs(x), backend.ops.numpy.abs(y))
    terms = backend.ops.numpy.where(backend.ops.numpy.equal(den, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(den), backend.ops.numpy.divide(backend.ops.numpy.abs(backend.ops.numpy.subtract(x, y)), den))
    return backend.ops.numpy.sum(terms, axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="brier_score_axis", module="numpy", signature="y_true, y_prob, axis=-1, keepdims=False", arity=2, domain="unit",
        differentiable=True, float_output=True,
        docstring="Brier score `mean((y_prob - y_true)**2, axis)` along `axis`.\n\n"
                  "Arguments:\n    y_true: Target probabilities in [0, 1).\n    y_prob: Predicted probabilities in [0, 1).\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Brier score tensor.",
        ref="np.mean(np.square(y.astype(np.result_type(x, y, np.float32)) - x.astype(np.result_type(x, y, np.float32))), axis=-1).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, y_prob) promoted to float.\n"
             "- Composition: mean(square(y_prob - y_true), axis=axis, keepdims=keepdims).",
        code='''def _brier_score_axis(y_true, y_prob, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "brier_score_axis"):
        return backend.ops.numpy.brier_score_axis(y_true, y_prob, axis=axis, keepdims=keepdims)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_prob = backend.ops.convert_to_tensor(y_prob)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_prob.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_prob = backend.ops.cast(y_prob, dtype)
    return backend.ops.numpy.mean(backend.ops.numpy.square(backend.ops.numpy.subtract(y_prob, y_true)), axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="sum_of_squares_axis", module="numpy", signature="x, axis=-1, keepdims=False", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Sum of squares `sum(x**2, axis)` along `axis`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Sum of squares tensor.",
        ref="np.sum(np.square(x.astype(np.result_type(x, np.float32))), axis=-1).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: sum(square(x), axis=axis, keepdims=keepdims).",
        code='''def _sum_of_squares_axis(x, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sum_of_squares_axis"):
        return backend.ops.numpy.sum_of_squares_axis(x, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="mean_log_axis", module="numpy", signature="x, axis=-1, keepdims=False", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Mean of natural logarithm `mean(log(x), axis)` for positive `x`.\n\n"
                  "Arguments:\n    x: Positive input tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Output tensor.",
        ref="np.mean(np.log(x.astype(np.result_type(x, np.float32))), axis=-1).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: mean(log(x), axis=axis, keepdims=keepdims).",
        code='''def _mean_log_axis(x, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mean_log_axis"):
        return backend.ops.numpy.mean_log_axis(x, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.mean(backend.ops.numpy.log(x), axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="tsallis_entropy_q2", module="numpy", signature="p, axis=-1, keepdims=False", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Tsallis entropy (q=2) `1 - sum(p_norm**2)` scaled by `1 / (q - 1)` along `axis`.\n\n"
                  "Arguments:\n    p: Positive weights tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Tsallis-2 entropy tensor.",
        ref="(1.0 - np.sum(np.square(x.astype(np.result_type(x, np.float32)) / np.sum(x.astype(np.result_type(x, np.float32)), axis=-1, keepdims=True)), axis=-1)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(p).\n"
             "- Composition: normalizes p along axis and returns 1 - sum(p_norm**2).",
        code='''def _tsallis_entropy_q2(p, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "tsallis_entropy_q2"):
        return backend.ops.numpy.tsallis_entropy_q2(p, axis=axis, keepdims=keepdims)
    p = backend.ops.convert_to_tensor(p)
    dtype = dtypes.promote_to_float_dtype(p.dtype)
    p = backend.ops.cast(p, dtype)
    pn = backend.ops.numpy.divide(p, backend.ops.numpy.sum(p, axis=axis, keepdims=True))
    return backend.ops.numpy.subtract(
        backend.ops.cast(1.0, dtype),
        backend.ops.numpy.sum(backend.ops.numpy.square(pn), axis=axis, keepdims=keepdims),
    )''',
    ),
    dict(
        name="softmax_entropy_axis", module="numpy", signature="logits, axis=-1, keepdims=False", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Shannon entropy of `softmax(logits, axis)` computed stably by shifting by `max(logits)`.\n\n"
                  "Arguments:\n    logits: Unnormalized log-probabilities.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Entropy tensor.",
        ref="(lambda z: (lambda e: (lambda p, s: -np.sum(p * (z - np.log(s)), axis=-1))(e / np.sum(e, axis=-1, keepdims=True), np.sum(e, axis=-1, keepdims=True)))(np.exp(z)))(x.astype(np.result_type(x, np.float32)) - np.max(x.astype(np.result_type(x, np.float32)), axis=-1, keepdims=True)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(logits).\n"
             "- Stability: shifts logits by max(logits, axis, keepdims=True) before exp and computes -sum(p * (shifted - log(sum_exp))).",
        code='''def _softmax_entropy_axis(logits, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "softmax_entropy_axis"):
        return backend.ops.numpy.softmax_entropy_axis(logits, axis=axis, keepdims=keepdims)
    logits = backend.ops.convert_to_tensor(logits)
    dtype = dtypes.promote_to_float_dtype(logits.dtype)
    logits = backend.ops.cast(logits, dtype)
    shifted = backend.ops.numpy.subtract(logits, backend.ops.numpy.max(logits, axis=axis, keepdims=True))
    exp_s = backend.ops.numpy.exp(shifted)
    sum_exp = backend.ops.numpy.sum(exp_s, axis=axis, keepdims=True)
    p = backend.ops.numpy.divide(exp_s, sum_exp)
    log_p = backend.ops.numpy.subtract(shifted, backend.ops.numpy.log(sum_exp))
    return backend.ops.numpy.negative(
        backend.ops.numpy.sum(backend.ops.numpy.multiply(p, log_p), axis=axis, keepdims=keepdims)
    )''',
        naive_code='''def _softmax_entropy_axis(logits, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "softmax_entropy_axis"):
        return backend.ops.numpy.softmax_entropy_axis(logits, axis=axis, keepdims=keepdims)
    logits = backend.ops.convert_to_tensor(logits)
    dtype = dtypes.promote_to_float_dtype(logits.dtype)
    logits = backend.ops.cast(logits, dtype)
    e = backend.ops.numpy.exp(logits)
    p = backend.ops.numpy.divide(e, backend.ops.numpy.sum(e, axis=axis, keepdims=True))
    return backend.ops.numpy.negative(backend.ops.numpy.sum(backend.ops.numpy.multiply(p, backend.ops.numpy.log(p)), axis=axis, keepdims=keepdims))''',
    ),
    dict(
        name="snr_db_axis", module="numpy", signature="signal, noise, axis=-1, keepdims=False", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Signal-to-noise ratio in decibels `10 * log10(sum(signal**2) / sum(noise**2))` along `axis`.\n\n"
                  "Arguments:\n    signal: Positive signal tensor.\n    noise: Positive noise tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    SNR in dB tensor.",
        ref="(10.0 * np.log10(np.sum(np.square(x.astype(np.result_type(x, y, np.float32))), axis=-1) / np.sum(np.square(y.astype(np.result_type(x, y, np.float32))), axis=-1))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(signal, noise) promoted to float.\n"
             "- Composition: 10 * log10(sum(signal**2) / sum(noise**2)).",
        code='''def _snr_db_axis(signal, noise, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "snr_db_axis"):
        return backend.ops.numpy.snr_db_axis(signal, noise, axis=axis, keepdims=keepdims)
    signal = backend.ops.convert_to_tensor(signal)
    noise = backend.ops.convert_to_tensor(noise)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(signal.dtype, noise.dtype))
    signal = backend.ops.cast(signal, dtype)
    noise = backend.ops.cast(noise, dtype)
    p_sig = backend.ops.numpy.sum(backend.ops.numpy.square(signal), axis=axis, keepdims=keepdims)
    p_noi = backend.ops.numpy.sum(backend.ops.numpy.square(noise), axis=axis, keepdims=keepdims)
    return backend.ops.numpy.multiply(
        backend.ops.cast(10.0, dtype),
        backend.ops.numpy.log10(backend.ops.numpy.divide(p_sig, p_noi)),
    )''',
    ),
    dict(
        name="r2_score_axis", module="numpy", signature="y_true, y_pred, axis=-1, keepdims=False", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Coefficient of determination `1 - sum((y_true - y_pred)**2) / sum((y_true - mean(y_true))**2)` along `axis`, returning `0` on constant `y_true` slices.\n\n"
                  "Arguments:\n    y_true: Ground truth tensor.\n    y_pred: Predicted tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    R^2 tensor.",
        ref="(lambda a, b: (lambda ss_res, ss_tot: np.where(ss_tot == 0, 0.0, 1.0 - ss_res / np.where(ss_tot == 0, 1.0, ss_tot)))(np.sum(np.square(a - b), axis=-1), np.sum(np.square(a - np.mean(a, axis=-1, keepdims=True)), axis=-1)))(x.astype(np.result_type(x, y, np.float32)), y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, y_pred) promoted to float.\n"
             "- Autodiff: double where masks ss_tot == 0 to 1 before dividing, returning 0 on constant targets.",
        code='''def _r2_score_axis(y_true, y_pred, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "r2_score_axis"):
        return backend.ops.numpy.r2_score_axis(y_true, y_pred, axis=axis, keepdims=keepdims)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    ss_res = backend.ops.numpy.sum(backend.ops.numpy.square(backend.ops.numpy.subtract(y_true, y_pred)), axis=axis, keepdims=keepdims)
    mu = backend.ops.numpy.mean(y_true, axis=axis, keepdims=True)
    ss_tot = backend.ops.numpy.sum(backend.ops.numpy.square(backend.ops.numpy.subtract(y_true, mu)), axis=axis, keepdims=keepdims)
    is_zero = backend.ops.numpy.equal(ss_tot, backend.ops.cast(0.0, dtype))
    safe_tot = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(ss_tot), ss_tot)
    val = backend.ops.numpy.subtract(backend.ops.cast(1.0, dtype), backend.ops.numpy.divide(ss_res, safe_tot))
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(val), val)''',
        naive_code='''def _r2_score_axis(y_true, y_pred, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "r2_score_axis"):
        return backend.ops.numpy.r2_score_axis(y_true, y_pred, axis=axis, keepdims=keepdims)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    ss_res = backend.ops.numpy.sum(backend.ops.numpy.square(backend.ops.numpy.subtract(y_true, y_pred)), axis=axis, keepdims=keepdims)
    ss_tot = backend.ops.numpy.sum(backend.ops.numpy.square(backend.ops.numpy.subtract(y_true, backend.ops.numpy.mean(y_true, axis=axis, keepdims=True))), axis=axis, keepdims=keepdims)
    return backend.ops.numpy.where(backend.ops.numpy.equal(ss_tot, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(ss_res), backend.ops.numpy.subtract(backend.ops.cast(1.0, dtype), backend.ops.numpy.divide(ss_res, ss_tot)))''',
    ),
    dict(
        name="cosine_dist_axis", module="numpy", signature="x, y, axis=-1, keepdims=False", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Cosine distance `1 - cosine_similarity(x, y)` along `axis`, returning `1` when either norm is `0`.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Cosine distance tensor in [0, 2].",
        ref="(lambda a, b: (lambda d, nx, ny: 1.0 - np.where((nx == 0) | (ny == 0), 0.0, d / np.sqrt(np.where((nx == 0) | (ny == 0), 1.0, nx * ny))))(np.sum(a * b, axis=-1), np.sum(a * a, axis=-1), np.sum(b * b, axis=-1)))(x.astype(np.result_type(x, y, np.float32)), y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Autodiff: double where guards zero norm product before sqrt and division.",
        code='''def _cosine_dist_axis(x, y, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "cosine_dist_axis"):
        return backend.ops.numpy.cosine_dist_axis(x, y, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    dot = backend.ops.numpy.sum(backend.ops.numpy.multiply(x, y), axis=axis, keepdims=keepdims)
    prod = backend.ops.numpy.multiply(
        backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=axis, keepdims=keepdims),
        backend.ops.numpy.sum(backend.ops.numpy.square(y), axis=axis, keepdims=keepdims),
    )
    is_zero = backend.ops.numpy.equal(prod, backend.ops.cast(0.0, dtype))
    safe_prod = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(prod), prod)
    sim = backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(dot), backend.ops.numpy.divide(dot, backend.ops.numpy.sqrt(safe_prod)))
    return backend.ops.numpy.subtract(backend.ops.cast(1.0, dtype), sim)''',
    ),
    dict(
        name="mean_rel_error_axis", module="numpy", signature="y_true, y_pred, axis=-1, keepdims=False", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Mean relative error `mean(|y_true - y_pred| / y_true, axis)` for positive `y_true`.\n\n"
                  "Arguments:\n    y_true: Positive target tensor.\n    y_pred: Predicted tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Mean relative error tensor.",
        ref="np.mean(np.abs(x.astype(np.result_type(x, y, np.float32)) - y.astype(np.result_type(x, y, np.float32))) / x.astype(np.result_type(x, y, np.float32)), axis=-1).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, y_pred) promoted to float.\n"
             "- Composition: mean(abs(y_true - y_pred) / y_true, axis).",
        code='''def _mean_rel_error_axis(y_true, y_pred, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mean_rel_error_axis"):
        return backend.ops.numpy.mean_rel_error_axis(y_true, y_pred, axis=axis, keepdims=keepdims)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    return backend.ops.numpy.mean(
        backend.ops.numpy.divide(backend.ops.numpy.abs(backend.ops.numpy.subtract(y_true, y_pred)), y_true),
        axis=axis,
        keepdims=keepdims,
    )''',
    ),
    dict(
        name="rmsle_axis", module="numpy", signature="y_true, y_pred, axis=-1, keepdims=False", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Root mean squared log error `sqrt(mean((log1p(y_true) - log1p(y_pred))**2, axis))` with zero-error guard.\n\n"
                  "Arguments:\n    y_true: Non-negative target tensor.\n    y_pred: Non-negative predicted tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    RMSLE tensor.",
        ref="np.sqrt(np.mean(np.square(np.log1p(x.astype(np.result_type(x, y, np.float32))) - np.log1p(y.astype(np.result_type(x, y, np.float32)))), axis=-1)).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(y_true, y_pred) promoted to float.\n"
             "- Autodiff: double where guards zero msle before sqrt so identical inputs have finite gradients.",
        code='''def _rmsle_axis(y_true, y_pred, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "rmsle_axis"):
        return backend.ops.numpy.rmsle_axis(y_true, y_pred, axis=axis, keepdims=keepdims)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    diff = backend.ops.numpy.subtract(backend.ops.numpy.log1p(y_true), backend.ops.numpy.log1p(y_pred))
    msle = backend.ops.numpy.mean(backend.ops.numpy.square(diff), axis=axis, keepdims=keepdims)
    is_zero = backend.ops.numpy.equal(msle, backend.ops.cast(0.0, dtype))
    safe_msle = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(msle), msle)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(msle), backend.ops.numpy.sqrt(safe_msle))''',
        naive_code='''def _rmsle_axis(y_true, y_pred, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "rmsle_axis"):
        return backend.ops.numpy.rmsle_axis(y_true, y_pred, axis=axis, keepdims=keepdims)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    diff = backend.ops.numpy.subtract(backend.ops.numpy.log1p(y_true), backend.ops.numpy.log1p(y_pred))
    return backend.ops.numpy.sqrt(backend.ops.numpy.mean(backend.ops.numpy.square(diff), axis=axis, keepdims=keepdims))''',
    ),
    dict(
        name="jaccard_soft_axis", module="numpy", signature="x, y, axis=-1, keepdims=False", arity=2, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Soft Jaccard (Ruzicka) similarity `sum(min(x, y)) / sum(max(x, y))` along `axis`, returning `1` when both are `0`.\n\n"
                  "Arguments:\n    x: First non-negative tensor.\n    y: Second non-negative tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Similarity tensor in [0, 1].",
        ref="(lambda a, b: (lambda num, den: np.where(den == 0, 1.0, num / np.where(den == 0, 1.0, den)))(np.sum(np.minimum(a, b), axis=-1), np.sum(np.maximum(a, b), axis=-1)))(x.astype(np.result_type(x, y, np.float32)), y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Autodiff: double where masks zero denominator to 1 before dividing, returning 1 on all-zero slices.",
        code='''def _jaccard_soft_axis(x, y, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "jaccard_soft_axis"):
        return backend.ops.numpy.jaccard_soft_axis(x, y, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    num = backend.ops.numpy.sum(backend.ops.numpy.minimum(x, y), axis=axis, keepdims=keepdims)
    den = backend.ops.numpy.sum(backend.ops.numpy.maximum(x, y), axis=axis, keepdims=keepdims)
    is_zero = backend.ops.numpy.equal(den, backend.ops.cast(0.0, dtype))
    safe_den = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(den), den)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(num), backend.ops.numpy.divide(num, safe_den))''',
        naive_code='''def _jaccard_soft_axis(x, y, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "jaccard_soft_axis"):
        return backend.ops.numpy.jaccard_soft_axis(x, y, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    num = backend.ops.numpy.sum(backend.ops.numpy.minimum(x, y), axis=axis, keepdims=keepdims)
    den = backend.ops.numpy.sum(backend.ops.numpy.maximum(x, y), axis=axis, keepdims=keepdims)
    return backend.ops.numpy.where(backend.ops.numpy.equal(den, backend.ops.cast(0.0, dtype)), backend.ops.numpy.ones_like(num), backend.ops.numpy.divide(num, den))''',
    ),
    dict(
        name="hellinger_dist_axis", module="numpy", signature="p, q, axis=-1, keepdims=False", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Hellinger distance `sqrt(0.5 * sum((sqrt(p_norm) - sqrt(q_norm))**2))` with zero-distance guard.\n\n"
                  "Arguments:\n    p: First positive weights.\n    q: Second positive weights.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Hellinger distance tensor in [0, 1].",
        ref="(lambda pn, qn: np.sqrt(0.5 * np.sum(np.square(np.sqrt(pn) - np.sqrt(qn)), axis=-1)))((x / np.sum(x, axis=-1, keepdims=True)).astype(np.result_type(x, y, np.float32)), (y / np.sum(y, axis=-1, keepdims=True)).astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(p, q) promoted to float.\n"
             "- Autodiff: double where masks zero squared Hellinger distance before sqrt so identical distributions have finite grads.",
        code='''def _hellinger_dist_axis(p, q, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "hellinger_dist_axis"):
        return backend.ops.numpy.hellinger_dist_axis(p, q, axis=axis, keepdims=keepdims)
    p = backend.ops.convert_to_tensor(p)
    q = backend.ops.convert_to_tensor(q)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(p.dtype, q.dtype))
    p = backend.ops.cast(p, dtype)
    q = backend.ops.cast(q, dtype)
    pn = backend.ops.numpy.divide(p, backend.ops.numpy.sum(p, axis=axis, keepdims=True))
    qn = backend.ops.numpy.divide(q, backend.ops.numpy.sum(q, axis=axis, keepdims=True))
    h2 = backend.ops.numpy.multiply(
        backend.ops.cast(0.5, dtype),
        backend.ops.numpy.sum(backend.ops.numpy.square(backend.ops.numpy.subtract(backend.ops.numpy.sqrt(pn), backend.ops.numpy.sqrt(qn))), axis=axis, keepdims=keepdims),
    )
    is_zero = backend.ops.numpy.equal(h2, backend.ops.cast(0.0, dtype))
    safe_h2 = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(h2), h2)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(h2), backend.ops.numpy.sqrt(safe_h2))''',
        naive_code='''def _hellinger_dist_axis(p, q, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "hellinger_dist_axis"):
        return backend.ops.numpy.hellinger_dist_axis(p, q, axis=axis, keepdims=keepdims)
    p = backend.ops.convert_to_tensor(p)
    q = backend.ops.convert_to_tensor(q)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(p.dtype, q.dtype))
    p = backend.ops.cast(p, dtype)
    q = backend.ops.cast(q, dtype)
    pn = backend.ops.numpy.divide(p, backend.ops.numpy.sum(p, axis=axis, keepdims=True))
    qn = backend.ops.numpy.divide(q, backend.ops.numpy.sum(q, axis=axis, keepdims=True))
    return backend.ops.numpy.sqrt(backend.ops.numpy.multiply(backend.ops.cast(0.5, dtype), backend.ops.numpy.sum(backend.ops.numpy.square(backend.ops.numpy.subtract(backend.ops.numpy.sqrt(pn), backend.ops.numpy.sqrt(qn))), axis=axis, keepdims=keepdims)))''',
    ),
    dict(
        name="energy_norm_ratio_axis", module="numpy", signature="x, axis=-1, keepdims=False", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Ratio of L2 norm to L1 norm `sqrt(sum(x**2)) / sum(|x|)` along `axis`, returning `0` on zero slices.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Sparsity ratio tensor in [0, 1].",
        ref="(lambda a: (lambda l1, s2: np.where(l1 == 0, 0.0, np.sqrt(np.where(s2 == 0, 1.0, s2)) / np.where(l1 == 0, 1.0, l1)))(np.sum(np.abs(a), axis=-1), np.sum(np.square(a), axis=-1)))(x.astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: double where masks zero L1/L2 norms before sqrt and division, returning 0 on zero slices.",
        code='''def _energy_norm_ratio_axis(x, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "energy_norm_ratio_axis"):
        return backend.ops.numpy.energy_norm_ratio_axis(x, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    zero = backend.ops.cast(0.0, dtype)
    l1 = backend.ops.numpy.sum(backend.ops.numpy.abs(x), axis=axis, keepdims=keepdims)
    s2 = backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=axis, keepdims=keepdims)
    is_zero = backend.ops.numpy.equal(l1, zero)
    safe_s2 = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(s2), s2)
    safe_l1 = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(l1), l1)
    val = backend.ops.numpy.divide(backend.ops.numpy.sqrt(safe_s2), safe_l1)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(val), val)''',
        naive_code='''def _energy_norm_ratio_axis(x, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "energy_norm_ratio_axis"):
        return backend.ops.numpy.energy_norm_ratio_axis(x, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    l1 = backend.ops.numpy.sum(backend.ops.numpy.abs(x), axis=axis, keepdims=keepdims)
    l2 = backend.ops.numpy.sqrt(backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=axis, keepdims=keepdims))
    return backend.ops.numpy.where(backend.ops.numpy.equal(l1, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(l1), backend.ops.numpy.divide(l2, l1))''',
    ),
    dict(
        name="mean_cube_dev_axis", module="numpy", signature="x, axis=-1, keepdims=False", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Third central moment `mean((x - mean(x))**3, axis)` along `axis`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Third central moment tensor.",
        ref="(lambda a: np.mean(np.power(a - np.mean(a, axis=-1, keepdims=True), 3), axis=-1))(x.astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: centers x and computes mean(c * c * c, axis) without fractional powers.",
        code='''def _mean_cube_dev_axis(x, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mean_cube_dev_axis"):
        return backend.ops.numpy.mean_cube_dev_axis(x, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    c = backend.ops.numpy.subtract(x, backend.ops.numpy.mean(x, axis=axis, keepdims=True))
    return backend.ops.numpy.mean(backend.ops.numpy.multiply(backend.ops.numpy.square(c), c), axis=axis, keepdims=keepdims)''',
    ),
    dict(
        name="mean_fourth_dev_axis", module="numpy", signature="x, axis=-1, keepdims=False", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Fourth central moment `mean((x - mean(x))**4, axis)` along `axis`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to reduce.\n    keepdims: Keep reduced axis.\n\nReturns:\n    Fourth central moment tensor.",
        ref="(lambda a: np.mean(np.power(a - np.mean(a, axis=-1, keepdims=True), 4), axis=-1))(x.astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: centers x and computes mean(square(square(c)), axis).",
        code='''def _mean_fourth_dev_axis(x, axis=-1, keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mean_fourth_dev_axis"):
        return backend.ops.numpy.mean_fourth_dev_axis(x, axis=axis, keepdims=keepdims)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    c = backend.ops.numpy.subtract(x, backend.ops.numpy.mean(x, axis=axis, keepdims=True))
    return backend.ops.numpy.mean(backend.ops.numpy.square(backend.ops.numpy.square(c)), axis=axis, keepdims=keepdims)''',
    ),

    # =========================================================================
    # FAMILY 3 (Part A): Shape & Layout Ops (24 tasks, rank-safe 1D/2D/3D)
    # =========================================================================
    dict(
        name="swap_last_two", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Swap the last two axes of `x` (returns `x` unchanged for rank < 2).\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Tensor with last two axes swapped.",
        ref="np.swapaxes(x, -2, -1) if x.ndim >= 2 else x",
        spec="- Dtype: preserved directly by swapaxes.\n"
             "- Shapes: checks len(x.shape) < 2 for 1D safety, otherwise swaps axes -2 and -1.",
        code='''def _swap_last_two(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "swap_last_two"):
        return backend.ops.numpy.swap_last_two(x)
    x = backend.ops.convert_to_tensor(x)
    if len(x.shape) < 2:
        return x
    return backend.ops.numpy.swapaxes(x, -2, -1)''',
    ),
    dict(
        name="move_last_to_first", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Move the last axis of `x` to axis 0 (e.g., channels-last to channels-first).\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Permuted tensor.",
        ref="np.moveaxis(x, -1, 0) if x.ndim >= 2 else x",
        spec="- Dtype: preserved directly by moveaxis.\n"
             "- Shapes: checks len(x.shape) < 2, otherwise calls backend.ops.numpy.moveaxis(x, -1, 0).",
        code='''def _move_last_to_first(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "move_last_to_first"):
        return backend.ops.numpy.move_last_to_first(x)
    x = backend.ops.convert_to_tensor(x)
    if len(x.shape) < 2:
        return x
    return backend.ops.numpy.moveaxis(x, -1, 0)''',
    ),
    dict(
        name="move_first_to_last", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Move axis 0 of `x` to the last axis (e.g., channels-first to channels-last).\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Permuted tensor.",
        ref="np.moveaxis(x, 0, -1) if x.ndim >= 2 else x",
        spec="- Dtype: preserved directly by moveaxis.\n"
             "- Shapes: checks len(x.shape) < 2, otherwise calls backend.ops.numpy.moveaxis(x, 0, -1).",
        code='''def _move_first_to_last(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "move_first_to_last"):
        return backend.ops.numpy.move_first_to_last(x)
    x = backend.ops.convert_to_tensor(x)
    if len(x.shape) < 2:
        return x
    return backend.ops.numpy.moveaxis(x, 0, -1)''',
    ),
    dict(
        name="gram_last_two", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Compute Gram matrix `x @ x^T` over the last two axes (for 1D, treats `x` as `(1, n)`).\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Gram matrix tensor.",
        ref="(lambda a: np.matmul(a, np.swapaxes(a, -2, -1)) if a.ndim >= 2 else np.matmul(a[None, :], a[:, None]))(x.astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Shapes: promotes 1D inputs to (1, -1) via reshape, then computes matmul(x, swapaxes(x, -2, -1)).",
        code='''def _gram_last_two(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "gram_last_two"):
        return backend.ops.numpy.gram_last_two(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    if len(x.shape) < 2:
        x = backend.ops.numpy.reshape(x, (1, -1))
    return backend.ops.numpy.matmul(x, backend.ops.numpy.swapaxes(x, -2, -1))''',
    ),
    dict(
        name="cov_gram_cols", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Compute column Gram matrix `x^T @ x` over the last two axes (for 1D, treats `x` as `(1, n)`).\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Column Gram matrix tensor.",
        ref="(lambda a: np.matmul(np.swapaxes(a, -2, -1), a) if a.ndim >= 2 else np.matmul(a[:, None], a[None, :]))(x.astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Shapes: promotes 1D to (1, -1), then computes matmul(swapaxes(x, -2, -1), x).",
        code='''def _cov_gram_cols(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "cov_gram_cols"):
        return backend.ops.numpy.cov_gram_cols(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    if len(x.shape) < 2:
        x = backend.ops.numpy.reshape(x, (1, -1))
    return backend.ops.numpy.matmul(backend.ops.numpy.swapaxes(x, -2, -1), x)''',
    ),
    dict(
        name="symmetrize_gram", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Form square matrix `G = x @ x^T` and explicitly symmetrize `0.5 * (G + G^T)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Symmetric matrix tensor.",
        ref="(lambda g: 0.5 * (g + np.swapaxes(g, -2, -1)))((lambda a: np.matmul(a, np.swapaxes(a, -2, -1)) if a.ndim >= 2 else np.matmul(a[None, :], a[:, None]))(x.astype(np.result_type(x, np.float32)))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Shapes: promotes 1D to (1, -1), forms G = x @ x^T, and returns 0.5 * (G + swapaxes(G, -2, -1)).",
        code='''def _symmetrize_gram(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "symmetrize_gram"):
        return backend.ops.numpy.symmetrize_gram(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    if len(x.shape) < 2:
        x = backend.ops.numpy.reshape(x, (1, -1))
    g = backend.ops.numpy.matmul(x, backend.ops.numpy.swapaxes(x, -2, -1))
    return backend.ops.numpy.multiply(
        backend.ops.cast(0.5, dtype),
        backend.ops.numpy.add(g, backend.ops.numpy.swapaxes(g, -2, -1)),
    )''',
    ),
    dict(
        name="outer_diff_last", module="numpy", signature="x, y", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Outer difference along the last axis: `out[..., i, j] = x[..., i] - y[..., j]`.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n\nReturns:\n    Tensor with one extra trailing dimension.",
        ref="(x.astype(np.result_type(x, y, np.float32))[..., :, None] - y.astype(np.result_type(x, y, np.float32))[..., None, :]).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Shapes: expand_dims(x, -1) - expand_dims(y, -2) broadcasts cleanly for any rank >= 1.",
        code='''def _outer_diff_last(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "outer_diff_last"):
        return backend.ops.numpy.outer_diff_last(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    return backend.ops.numpy.subtract(
        backend.ops.numpy.expand_dims(x, axis=-1),
        backend.ops.numpy.expand_dims(y, axis=-2),
    )''',
    ),
    dict(
        name="outer_sum_last", module="numpy", signature="x, y", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Outer sum along the last axis: `out[..., i, j] = x[..., i] + y[..., j]`.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n\nReturns:\n    Tensor with one extra trailing dimension.",
        ref="(x.astype(np.result_type(x, y, np.float32))[..., :, None] + y.astype(np.result_type(x, y, np.float32))[..., None, :]).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Shapes: expand_dims(x, -1) + expand_dims(y, -2) works for any rank >= 1.",
        code='''def _outer_sum_last(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "outer_sum_last"):
        return backend.ops.numpy.outer_sum_last(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    return backend.ops.numpy.add(
        backend.ops.numpy.expand_dims(x, axis=-1),
        backend.ops.numpy.expand_dims(y, axis=-2),
    )''',
    ),
    dict(
        name="outer_ratio_last", module="numpy", signature="x, y", arity=2, domain="positive",
        differentiable=True, float_output=True,
        docstring="Outer ratio along the last axis: `out[..., i, j] = x[..., i] / y[..., j]` for positive `y`.\n\n"
                  "Arguments:\n    x: Numerator tensor.\n    y: Positive denominator tensor.\n\nReturns:\n    Tensor with one extra trailing dimension.",
        ref="(x.astype(np.result_type(x, y, np.float32))[..., :, None] / y.astype(np.result_type(x, y, np.float32))[..., None, :]).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Shapes: expand_dims(x, -1) / expand_dims(y, -2) works for any rank >= 1.",
        code='''def _outer_ratio_last(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "outer_ratio_last"):
        return backend.ops.numpy.outer_ratio_last(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    return backend.ops.numpy.divide(
        backend.ops.numpy.expand_dims(x, axis=-1),
        backend.ops.numpy.expand_dims(y, axis=-2),
    )''',
    ),
    dict(
        name="row_l2_normalize", module="numpy", signature="x, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="L2-normalize slices along `axis`, returning `0` on zero-norm slices.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to normalize.\n\nReturns:\n    Normalized tensor, same shape as `x`.",
        ref="(lambda a: (lambda s2: np.where(s2 == 0, 0.0, a / np.sqrt(np.where(s2 == 0, 1.0, s2))))(np.sum(np.square(a), axis=-1, keepdims=True)))(x.astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: double where masks zero squared norm to 1 before sqrt and division, returning 0 on zero slices.",
        code='''def _row_l2_normalize(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "row_l2_normalize"):
        return backend.ops.numpy.row_l2_normalize(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    s2 = backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=axis, keepdims=True)
    is_zero = backend.ops.numpy.equal(s2, backend.ops.cast(0.0, dtype))
    safe_s2 = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(s2), s2)
    out = backend.ops.numpy.divide(x, backend.ops.numpy.sqrt(safe_s2))
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(out), out)''',
        naive_code='''def _row_l2_normalize(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "row_l2_normalize"):
        return backend.ops.numpy.row_l2_normalize(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    n = backend.ops.numpy.sqrt(backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=axis, keepdims=True))
    return backend.ops.numpy.where(backend.ops.numpy.equal(n, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(x), backend.ops.numpy.divide(x, n))''',
    ),
    dict(
        name="row_l1_normalize", module="numpy", signature="x, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="L1-normalize slices along `axis`, returning `0` on zero-norm slices.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to normalize.\n\nReturns:\n    Normalized tensor, same shape as `x`.",
        ref="(lambda a: (lambda s1: np.where(s1 == 0, 0.0, a / np.where(s1 == 0, 1.0, s1)))(np.sum(np.abs(a), axis=-1, keepdims=True)))(x.astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: double where masks zero L1 norm to 1 before dividing, returning 0 on zero slices.",
        code='''def _row_l1_normalize(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "row_l1_normalize"):
        return backend.ops.numpy.row_l1_normalize(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    s1 = backend.ops.numpy.sum(backend.ops.numpy.abs(x), axis=axis, keepdims=True)
    is_zero = backend.ops.numpy.equal(s1, backend.ops.cast(0.0, dtype))
    safe_s1 = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(s1), s1)
    out = backend.ops.numpy.divide(x, safe_s1)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(out), out)''',
        naive_code='''def _row_l1_normalize(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "row_l1_normalize"):
        return backend.ops.numpy.row_l1_normalize(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    s1 = backend.ops.numpy.sum(backend.ops.numpy.abs(x), axis=axis, keepdims=True)
    return backend.ops.numpy.where(backend.ops.numpy.equal(s1, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(x), backend.ops.numpy.divide(x, s1))''',
    ),
    dict(
        name="row_center_axis", module="numpy", signature="x, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Subtract the mean along `axis` (`x - mean(x, axis, keepdims=True)`).\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to center.\n\nReturns:\n    Centered tensor, same shape as `x`.",
        ref="(x.astype(np.result_type(x, np.float32)) - np.mean(x.astype(np.result_type(x, np.float32)), axis=-1, keepdims=True)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: subtract mean(x, axis=axis, keepdims=True).",
        code='''def _row_center_axis(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "row_center_axis"):
        return backend.ops.numpy.row_center_axis(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.subtract(x, backend.ops.numpy.mean(x, axis=axis, keepdims=True))''',
    ),
    dict(
        name="interleave_last_axis", module="numpy", signature="x, y", arity=2, domain="any",
        differentiable=True, float_output=False,
        docstring="Interleave two same-shape tensors along the last axis: `[x0, y0, x1, y1, ...]`.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n\nReturns:\n    Tensor with last axis doubled.",
        ref="np.stack([x, y], axis=-1).reshape(x.shape[:-1] + (x.shape[-1] * 2,))",
        spec="- Dtype: result_type(x, y), preserving integer and float dtypes.\n"
             "- Shapes: stacks along axis=-1 then reshapes using backend.ops.shape(x) to double the last dim.",
        code='''def _interleave_last_axis(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "interleave_last_axis"):
        return backend.ops.numpy.interleave_last_axis(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.result_type(x.dtype, y.dtype)
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    stacked = backend.ops.numpy.stack([x, y], axis=-1)
    x_shape = backend.ops.shape(x)
    new_shape = tuple(x_shape[:-1]) + (x_shape[-1] * 2,)
    return backend.ops.numpy.reshape(stacked, new_shape)''',
    ),
    dict(
        name="reverse_last_axis", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Reverse elements along the last axis.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Reversed tensor.",
        ref="np.flip(x, axis=-1)",
        spec="- Dtype: preserved directly by flip.\n"
             "- Composition: delegates to backend.ops.numpy.flip(x, axis=-1).",
        code='''def _reverse_last_axis(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "reverse_last_axis"):
        return backend.ops.numpy.reverse_last_axis(x)
    x = backend.ops.convert_to_tensor(x)
    return backend.ops.numpy.flip(x, axis=-1)''',
    ),
    dict(
        name="circular_shift_right", module="numpy", signature="x, shift=1, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Circularly shift elements right by `shift` along `axis`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    shift: Number of positions to shift.\n    axis: Axis to shift.\n\nReturns:\n    Shifted tensor.",
        ref="np.roll(x, 1, axis=-1)",
        spec="- Dtype: preserved directly by roll.\n"
             "- Composition: delegates to backend.ops.numpy.roll(x, shift, axis=axis).",
        code='''def _circular_shift_right(x, shift=1, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "circular_shift_right"):
        return backend.ops.numpy.circular_shift_right(x, shift=shift, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    return backend.ops.numpy.roll(x, shift, axis=axis)''',
    ),
    dict(
        name="circular_shift_left", module="numpy", signature="x, shift=1, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Circularly shift elements left by `shift` along `axis`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    shift: Number of positions to shift left.\n    axis: Axis to shift.\n\nReturns:\n    Shifted tensor.",
        ref="np.roll(x, -1, axis=-1)",
        spec="- Dtype: preserved directly by roll.\n"
             "- Composition: delegates to backend.ops.numpy.roll(x, -shift, axis=axis).",
        code='''def _circular_shift_left(x, shift=1, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "circular_shift_left"):
        return backend.ops.numpy.circular_shift_left(x, shift=shift, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    return backend.ops.numpy.roll(x, -shift, axis=axis)''',
    ),
    dict(
        name="first_diff_last", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="First-order finite difference `x[..., 1:] - x[..., :-1]` along the last axis.\n\n"
                  "Arguments:\n    x: Input tensor with last dim >= 2.\n\nReturns:\n    Difference tensor with last dim reduced by 1.",
        ref="x[..., 1:] - x[..., :-1]",
        spec="- Dtype: preserved directly by subtract.\n"
             "- Shapes: static slicing x[..., 1:] - x[..., :-1] works on any rank >= 1.",
        code='''def _first_diff_last(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "first_diff_last"):
        return backend.ops.numpy.first_diff_last(x)
    x = backend.ops.convert_to_tensor(x)
    return backend.ops.numpy.subtract(x[..., 1:], x[..., :-1])''',
    ),
    dict(
        name="second_diff_last", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Second-order finite difference `x[..., 2:] - 2*x[..., 1:-1] + x[..., :-2]` along the last axis.\n\n"
                  "Arguments:\n    x: Input tensor with last dim >= 3.\n\nReturns:\n    Second difference tensor.",
        ref="x[..., 2:] - 2 * x[..., 1:-1] + x[..., :-2]",
        spec="- Dtype: preserved directly by subtract/add.\n"
             "- Shapes: computes d1 = x[..., 1:] - x[..., :-1], then d1[..., 1:] - d1[..., :-1].",
        code='''def _second_diff_last(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "second_diff_last"):
        return backend.ops.numpy.second_diff_last(x)
    x = backend.ops.convert_to_tensor(x)
    d1 = backend.ops.numpy.subtract(x[..., 1:], x[..., :-1])
    return backend.ops.numpy.subtract(d1[..., 1:], d1[..., :-1])''',
    ),
    dict(
        name="central_diff_last", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Central finite difference `0.5 * (x[..., 2:] - x[..., :-2])` along the last axis.\n\n"
                  "Arguments:\n    x: Input tensor with last dim >= 3.\n\nReturns:\n    Central difference tensor.",
        ref="(0.5 * (x.astype(np.result_type(x, np.float32))[..., 2:] - x.astype(np.result_type(x, np.float32))[..., :-2])).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Shapes: static slicing 0.5 * (x[..., 2:] - x[..., :-2]).",
        code='''def _central_diff_last(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "central_diff_last"):
        return backend.ops.numpy.central_diff_last(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.multiply(
        backend.ops.cast(0.5, dtype),
        backend.ops.numpy.subtract(x[..., 2:], x[..., :-2]),
    )''',
    ),
    dict(
        name="moving_avg2_last", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="2-tap moving average `0.5 * (x[..., :-1] + x[..., 1:])` along the last axis.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Smoothed tensor with last dim reduced by 1.",
        ref="(0.5 * (x.astype(np.result_type(x, np.float32))[..., :-1] + x.astype(np.result_type(x, np.float32))[..., 1:])).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Shapes: static slicing 0.5 * (x[..., :-1] + x[..., 1:]).",
        code='''def _moving_avg2_last(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "moving_avg2_last"):
        return backend.ops.numpy.moving_avg2_last(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.multiply(
        backend.ops.cast(0.5, dtype),
        backend.ops.numpy.add(x[..., :-1], x[..., 1:]),
    )''',
    ),
    dict(
        name="pad_zero_last_1", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Pad the last axis with 1 zero on both sides.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Padded tensor with last dim increased by 2.",
        ref="np.pad(x, [(0, 0)] * (x.ndim - 1) + [(1, 1)], mode='constant')",
        spec="- Dtype: preserved directly by pad.\n"
             "- Shapes: builds pad_width from len(x.shape) and calls backend.ops.numpy.pad.",
        code='''def _pad_zero_last_1(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "pad_zero_last_1"):
        return backend.ops.numpy.pad_zero_last_1(x)
    x = backend.ops.convert_to_tensor(x)
    pad_width = [(0, 0)] * (len(x.shape) - 1) + [(1, 1)]
    return backend.ops.numpy.pad(x, pad_width, mode="constant")''',
    ),
    dict(
        name="pad_edge_last_1", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Pad the last axis with 1 replicated edge element on both sides.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Edge-padded tensor.",
        ref="np.concatenate([x[..., :1], x, x[..., -1:]], axis=-1)",
        spec="- Dtype: preserved directly by concatenate.\n"
             "- Shapes: concatenates x[..., :1], x, x[..., -1:] along axis=-1 so it works on every backend without pad mode quirks.",
        code='''def _pad_edge_last_1(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "pad_edge_last_1"):
        return backend.ops.numpy.pad_edge_last_1(x)
    x = backend.ops.convert_to_tensor(x)
    return backend.ops.numpy.concatenate([x[..., :1], x, x[..., -1:]], axis=-1)''',
    ),
    dict(
        name="repeat_last_twice", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Repeat each element along the last axis twice (`[a, b] -> [a, a, b, b]`).\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Tensor with last dim doubled.",
        ref="np.repeat(x, 2, axis=-1)",
        spec="- Dtype: preserved directly by stack/reshape.\n"
             "- Shapes: stacks [x, x] along axis=-1 and reshapes last two dims into 2 * x_shape[-1].",
        code='''def _repeat_last_twice(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "repeat_last_twice"):
        return backend.ops.numpy.repeat_last_twice(x)
    x = backend.ops.convert_to_tensor(x)
    stacked = backend.ops.numpy.stack([x, x], axis=-1)
    x_shape = backend.ops.shape(x)
    new_shape = tuple(x_shape[:-1]) + (x_shape[-1] * 2,)
    return backend.ops.numpy.reshape(stacked, new_shape)''',
    ),
    dict(
        name="tile_last_twice", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Concatenate `x` with itself along the last axis (`[a, b] -> [a, b, a, b]`).\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Tensor with last dim doubled.",
        ref="np.concatenate([x, x], axis=-1)",
        spec="- Dtype: preserved directly by concatenate.\n"
             "- Composition: concatenate([x, x], axis=-1).",
        code='''def _tile_last_twice(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "tile_last_twice"):
        return backend.ops.numpy.tile_last_twice(x)
    x = backend.ops.convert_to_tensor(x)
    return backend.ops.numpy.concatenate([x, x], axis=-1)''',
    ),
    dict(
        name="prepend_ones_last", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Prepend a column of ones along the last axis (e.g., bias augmentation `[1, x]`).\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Tensor with last dim increased by 1.",
        ref="np.concatenate([np.ones(x.shape[:-1] + (1,), dtype=x.dtype), x], axis=-1)",
        spec="- Dtype: matches x.dtype via ones_like(x[..., :1]).\n"
             "- Shapes: uses ones_like(x[..., :1]) to stay fully symbolic without reading concrete dims.",
        code='''def _prepend_ones_last(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "prepend_ones_last"):
        return backend.ops.numpy.prepend_ones_last(x)
    x = backend.ops.convert_to_tensor(x)
    ones_col = backend.ops.numpy.ones_like(x[..., :1])
    return backend.ops.numpy.concatenate([ones_col, x], axis=-1)''',
    ),
    dict(
        name="append_ones_last", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Append a column of ones along the last axis (homogeneous coordinates `[x, 1]`).\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Tensor with last dim increased by 1.",
        ref="np.concatenate([x, np.ones(x.shape[:-1] + (1,), dtype=x.dtype)], axis=-1)",
        spec="- Dtype: matches x.dtype via ones_like(x[..., :1]).\n"
             "- Shapes: uses ones_like(x[..., :1]) and concatenates along axis=-1.",
        code='''def _append_ones_last(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "append_ones_last"):
        return backend.ops.numpy.append_ones_last(x)
    x = backend.ops.convert_to_tensor(x)
    ones_col = backend.ops.numpy.ones_like(x[..., :1])
    return backend.ops.numpy.concatenate([x, ones_col], axis=-1)''',
    ),
    dict(
        name="fold_add_reverse", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Even-symmetrize `x` along the last axis: `0.5 * (x + flip(x, axis=-1))`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Even-symmetric tensor, same shape as `x`.",
        ref="(0.5 * (x.astype(np.result_type(x, np.float32)) + np.flip(x.astype(np.result_type(x, np.float32)), axis=-1))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: 0.5 * (x + flip(x, axis=-1)).",
        code='''def _fold_add_reverse(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "fold_add_reverse"):
        return backend.ops.numpy.fold_add_reverse(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.multiply(
        backend.ops.cast(0.5, dtype),
        backend.ops.numpy.add(x, backend.ops.numpy.flip(x, axis=-1)),
    )''',
    ),
    dict(
        name="fold_sub_reverse", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Odd-symmetrize `x` along the last axis: `0.5 * (x - flip(x, axis=-1))`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Odd-symmetric tensor, same shape as `x`.",
        ref="(0.5 * (x.astype(np.result_type(x, np.float32)) - np.flip(x.astype(np.result_type(x, np.float32)), axis=-1))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: 0.5 * (x - flip(x, axis=-1)).",
        code='''def _fold_sub_reverse(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "fold_sub_reverse"):
        return backend.ops.numpy.fold_sub_reverse(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.multiply(
        backend.ops.cast(0.5, dtype),
        backend.ops.numpy.subtract(x, backend.ops.numpy.flip(x, axis=-1)),
    )''',
    ),
    dict(
        name="bilinear_mix_half", module="numpy", signature="x, y", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Concatenate `[0.5 * (x + y), 0.5 * (x - y)]` along the last axis (Haar sum/difference transform).\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n\nReturns:\n    Tensor with last dim doubled.",
        ref="np.concatenate([0.5 * (x.astype(np.result_type(x, y, np.float32)) + y.astype(np.result_type(x, y, np.float32))), 0.5 * (x.astype(np.result_type(x, y, np.float32)) - y.astype(np.result_type(x, y, np.float32)))], axis=-1).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Shapes: concatenates scaled sum and difference along axis=-1.",
        code='''def _bilinear_mix_half(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "bilinear_mix_half"):
        return backend.ops.numpy.bilinear_mix_half(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    half = backend.ops.cast(0.5, dtype)
    s = backend.ops.numpy.multiply(half, backend.ops.numpy.add(x, y))
    d = backend.ops.numpy.multiply(half, backend.ops.numpy.subtract(x, y))
    return backend.ops.numpy.concatenate([s, d], axis=-1)''',
    ),
    dict(
        name="circular_diff_last", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Periodic first difference `x - roll(x, 1, axis=-1)` along the last axis.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Periodic difference tensor, same shape as `x`.",
        ref="x - np.roll(x, 1, axis=-1)",
        spec="- Dtype: preserved directly by subtract/roll.\n"
             "- Composition: x - roll(x, 1, axis=-1).",
        code='''def _circular_diff_last(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "circular_diff_last"):
        return backend.ops.numpy.circular_diff_last(x)
    x = backend.ops.convert_to_tensor(x)
    return backend.ops.numpy.subtract(x, backend.ops.numpy.roll(x, 1, axis=-1))''',
    ),
    dict(
        name="circular_laplacian_last", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="1D periodic discrete Laplacian `roll(x, -1) - 2*x + roll(x, 1)` along the last axis.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Laplacian tensor, same shape as `x`.",
        ref="np.roll(x, -1, axis=-1) - 2 * x + np.roll(x, 1, axis=-1)",
        spec="- Dtype: preserved directly by roll/add/subtract.\n"
             "- Composition: (roll(x, -1) - x) + (roll(x, 1) - x) avoids scalar int/float promotion issues.",
        code='''def _circular_laplacian_last(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "circular_laplacian_last"):
        return backend.ops.numpy.circular_laplacian_last(x)
    x = backend.ops.convert_to_tensor(x)
    fwd = backend.ops.numpy.subtract(backend.ops.numpy.roll(x, -1, axis=-1), x)
    bwd = backend.ops.numpy.subtract(backend.ops.numpy.roll(x, 1, axis=-1), x)
    return backend.ops.numpy.add(fwd, bwd)''',
    ),
    dict(
        name="circular_avg3_last", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Periodic 3-tap box filter `(roll(x, -1) + x + roll(x, 1)) / 3` along the last axis.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Smoothed tensor, same shape as `x`.",
        ref="((np.roll(x.astype(np.result_type(x, np.float32)), -1, axis=-1) + x.astype(np.result_type(x, np.float32)) + np.roll(x.astype(np.result_type(x, np.float32)), 1, axis=-1)) / 3.0).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: averages roll(x, -1), x, and roll(x, 1) along axis=-1.",
        code='''def _circular_avg3_last(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "circular_avg3_last"):
        return backend.ops.numpy.circular_avg3_last(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    s = backend.ops.numpy.add(
        backend.ops.numpy.add(backend.ops.numpy.roll(x, -1, axis=-1), x),
        backend.ops.numpy.roll(x, 1, axis=-1),
    )
    return backend.ops.numpy.divide(s, backend.ops.cast(3.0, dtype))''',
    ),
    dict(
        name="flatten_to_2d", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=False,
        docstring="Reshape `x` into a 2D matrix `(x.shape[0], -1)` (for 1D, `(x.shape[0], 1)`).\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    2D tensor.",
        ref="x.reshape(x.shape[0], -1)",
        spec="- Dtype: preserved directly by reshape.\n"
             "- Shapes: reads leading dim via backend.ops.shape(x)[0] and reshapes to (batch, -1).",
        code='''def _flatten_to_2d(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "flatten_to_2d"):
        return backend.ops.numpy.flatten_to_2d(x)
    x = backend.ops.convert_to_tensor(x)
    b = backend.ops.shape(x)[0]
    return backend.ops.numpy.reshape(x, (b, -1))''',
    ),
    dict(
        name="concat_pair_last", module="numpy", signature="x, y", arity=2, domain="any",
        differentiable=True, float_output=False,
        docstring="Concatenate two tensors `x` and `y` along the last axis after dtype promotion.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n\nReturns:\n    Concatenated tensor.",
        ref="np.concatenate([x, y], axis=-1)",
        spec="- Dtype: result_type(x, y), preserving integer and float dtypes.\n"
             "- Composition: casts both inputs to common dtype and concatenates along axis=-1.",
        code='''def _concat_pair_last(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "concat_pair_last"):
        return backend.ops.numpy.concat_pair_last(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.result_type(x.dtype, y.dtype)
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    return backend.ops.numpy.concatenate([x, y], axis=-1)''',
    ),
]
