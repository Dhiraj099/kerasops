"""Curated synthetic Keras 3 backend-agnostic op catalog — Batch 2, Part 3 (50 tasks).

Targets eval gaps:
  - Family E: Small linear algebra, rank-safe across 1D/2D/3D (30 tasks; no vdot, inner, or cdist)
  - Family F: Extra array creation / offset / data_format tasks (20 tasks)
"""

TASKS = [
    # =========================================================================
    # FAMILY E: Small Linear Algebra (30 tasks; no vdot, inner, or cdist)
    # =========================================================================
    dict(
        name="frobenius_norm_sq", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Squared Frobenius norm over the last two axes (or axis 0 for 1D).\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Squared Frobenius norm tensor.",
        ref="np.sum(np.square(x.astype(np.result_type(x, np.float32))), axis=(-2, -1) if x.ndim >= 2 else -1).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Shapes: reduces sum(square(x)) over (-2, -1) for rank >= 2, or -1 for 1D.",
        code='''def _frobenius_norm_sq(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "frobenius_norm_sq"):
        return backend.ops.numpy.frobenius_norm_sq(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    axes = (-2, -1) if len(x.shape) >= 2 else -1
    return backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=axes)''',
    ),
    dict(
        name="frobenius_norm_safe", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Frobenius norm over the last two axes (or axis 0 for 1D) with a zero-norm autodiff guard.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Frobenius norm tensor.",
        ref="np.sqrt(np.sum(np.square(x.astype(np.result_type(x, np.float32))), axis=(-2, -1) if x.ndim >= 2 else -1)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: double where masks zero squared norm to 1 before sqrt so all-zero matrices have finite grads.",
        code='''def _frobenius_norm_safe(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "frobenius_norm_safe"):
        return backend.ops.numpy.frobenius_norm_safe(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    axes = (-2, -1) if len(x.shape) >= 2 else -1
    s2 = backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=axes)
    is_zero = backend.ops.numpy.equal(s2, backend.ops.cast(0.0, dtype))
    safe_s2 = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(s2), s2)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(s2), backend.ops.numpy.sqrt(safe_s2))''',
        naive_code='''def _frobenius_norm_safe(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "frobenius_norm_safe"):
        return backend.ops.numpy.frobenius_norm_safe(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    axes = (-2, -1) if len(x.shape) >= 2 else -1
    return backend.ops.numpy.sqrt(backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=axes))''',
    ),
    dict(
        name="frobenius_normalize", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Normalize each matrix (last two axes) to unit Frobenius norm, returning `0` on zero matrices.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Unit-Frobenius tensor.",
        ref="(lambda a, ax: (lambda s2: np.where(s2 == 0, 0.0, a / np.sqrt(np.where(s2 == 0, 1.0, s2))))(np.sum(np.square(a), axis=ax, keepdims=True)))(x.astype(np.result_type(x, np.float32)), (-2, -1) if x.ndim >= 2 else -1).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: double where masks zero squared norm to 1 before sqrt and division.",
        code='''def _frobenius_normalize(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "frobenius_normalize"):
        return backend.ops.numpy.frobenius_normalize(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    axes = (-2, -1) if len(x.shape) >= 2 else -1
    s2 = backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=axes, keepdims=True)
    is_zero = backend.ops.numpy.equal(s2, backend.ops.cast(0.0, dtype))
    safe_s2 = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(s2), s2)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(x), backend.ops.numpy.divide(x, backend.ops.numpy.sqrt(safe_s2)))''',
        naive_code='''def _frobenius_normalize(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "frobenius_normalize"):
        return backend.ops.numpy.frobenius_normalize(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    axes = (-2, -1) if len(x.shape) >= 2 else -1
    n = backend.ops.numpy.sqrt(backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=axes, keepdims=True))
    return backend.ops.numpy.where(backend.ops.numpy.equal(n, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(x), backend.ops.numpy.divide(x, n))''',
    ),
    dict(
        name="matrix_l1_col_norm", module="numpy", signature="x", arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Induced matrix 1-norm `max_j sum_i |x_ij|` over the last two axes (or L1 sum for 1D).\n\n"
                  "Arguments:\n    x: Non-negative input tensor.\n\nReturns:\n    Matrix 1-norm tensor.",
        ref="(np.max(np.sum(np.abs(x.astype(np.result_type(x, np.float32))), axis=-2), axis=-1) if x.ndim >= 2 else np.sum(np.abs(x.astype(np.result_type(x, np.float32))), axis=-1)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Shapes: sums |x| over axis -2 then takes max over -1 for rank >= 2, else sum(|x|).",
        code='''def _matrix_l1_col_norm(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "matrix_l1_col_norm"):
        return backend.ops.numpy.matrix_l1_col_norm(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    ax = backend.ops.numpy.abs(x)
    if len(x.shape) < 2:
        return backend.ops.numpy.sum(ax, axis=-1)
    return backend.ops.numpy.max(backend.ops.numpy.sum(ax, axis=-2), axis=-1)''',
    ),
    dict(
        name="matrix_linf_row_norm", module="numpy", signature="x", arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Induced matrix infinity-norm `max_i sum_j |x_ij|` over the last two axes (or L1 sum for 1D).\n\n"
                  "Arguments:\n    x: Non-negative input tensor.\n\nReturns:\n    Matrix infinity-norm tensor.",
        ref="(np.max(np.sum(np.abs(x.astype(np.result_type(x, np.float32))), axis=-1), axis=-1) if x.ndim >= 2 else np.sum(np.abs(x.astype(np.result_type(x, np.float32))), axis=-1)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Shapes: sums |x| over axis -1 then takes max over -1 for rank >= 2, else sum(|x|).",
        code='''def _matrix_linf_row_norm(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "matrix_linf_row_norm"):
        return backend.ops.numpy.matrix_linf_row_norm(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    ax = backend.ops.numpy.abs(x)
    if len(x.shape) < 2:
        return backend.ops.numpy.sum(ax, axis=-1)
    return backend.ops.numpy.max(backend.ops.numpy.sum(ax, axis=-1), axis=-1)''',
    ),
    dict(
        name="ridge_gram_matrix", module="numpy", signature="x, ridge=0.1", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Regularized Gram matrix `x @ x^T + ridge * I` over the last two axes (1D promoted to `(1, n)`).\n\n"
                  "Arguments:\n    x: Input tensor.\n    ridge: Positive diagonal ridge.\n\nReturns:\n    Regularized Gram matrix.",
        ref="(lambda a: np.matmul(a, np.swapaxes(a, -2, -1)) + 0.1 * np.eye(a.shape[-2], dtype=a.dtype))(x.astype(np.result_type(x, np.float32)) if x.ndim >= 2 else x.astype(np.result_type(x, np.float32))[None, :]).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Shapes: promotes 1D to (1, -1), computes x @ x^T, and adds ridge * eye(m) built from arange(m).",
        code='''def _ridge_gram_matrix(x, ridge=0.1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "ridge_gram_matrix"):
        return backend.ops.numpy.ridge_gram_matrix(x, ridge=ridge)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    if len(x.shape) < 2:
        x = backend.ops.numpy.reshape(x, (1, -1))
    g = backend.ops.numpy.matmul(x, backend.ops.numpy.swapaxes(x, -2, -1))
    m = backend.ops.shape(x)[-2]
    idx = backend.ops.numpy.arange(m, dtype="int32")
    eye = backend.ops.cast(
        backend.ops.numpy.equal(backend.ops.numpy.expand_dims(idx, 1), backend.ops.numpy.expand_dims(idx, 0)),
        dtype,
    )
    return backend.ops.numpy.add(g, backend.ops.numpy.multiply(backend.ops.cast(ridge, dtype), eye))''',
    ),
    dict(
        name="cosine_gram_matrix", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Row-normalized cosine Gram matrix `U @ U^T` where rows of `x` are L2-normalized (0 on zero rows).\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Cosine Gram matrix.",
        ref="(lambda a: (lambda s2: (lambda u: np.matmul(u, np.swapaxes(u, -2, -1)))(np.where(s2 == 0, 0.0, a / np.sqrt(np.where(s2 == 0, 1.0, s2)))))(np.sum(np.square(a), axis=-1, keepdims=True)))(x.astype(np.result_type(x, np.float32)) if x.ndim >= 2 else x.astype(np.result_type(x, np.float32))[None, :]).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: double where guards zero row norm before sqrt and division, then matmul(u, u^T).",
        code='''def _cosine_gram_matrix(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "cosine_gram_matrix"):
        return backend.ops.numpy.cosine_gram_matrix(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    if len(x.shape) < 2:
        x = backend.ops.numpy.reshape(x, (1, -1))
    s2 = backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=-1, keepdims=True)
    is_zero = backend.ops.numpy.equal(s2, backend.ops.cast(0.0, dtype))
    safe_s2 = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(s2), s2)
    u = backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(x), backend.ops.numpy.divide(x, backend.ops.numpy.sqrt(safe_s2)))
    return backend.ops.numpy.matmul(u, backend.ops.numpy.swapaxes(u, -2, -1))''',
        naive_code='''def _cosine_gram_matrix(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "cosine_gram_matrix"):
        return backend.ops.numpy.cosine_gram_matrix(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    if len(x.shape) < 2:
        x = backend.ops.numpy.reshape(x, (1, -1))
    n = backend.ops.numpy.sqrt(backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=-1, keepdims=True))
    u = backend.ops.numpy.where(backend.ops.numpy.equal(n, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(x), backend.ops.numpy.divide(x, n))
    return backend.ops.numpy.matmul(u, backend.ops.numpy.swapaxes(u, -2, -1))''',
    ),
    dict(
        name="doubly_center_gram", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Doubly-centered Gram matrix `H G H` where `G = x @ x^T` (subtracts row mean, col mean, adds grand mean).\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Doubly-centered Gram matrix.",
        ref="(lambda g: g - np.mean(g, axis=-1, keepdims=True) - np.mean(g, axis=-2, keepdims=True) + np.mean(g, axis=(-2, -1), keepdims=True))((lambda a: np.matmul(a, np.swapaxes(a, -2, -1)))(x.astype(np.result_type(x, np.float32)) if x.ndim >= 2 else x.astype(np.result_type(x, np.float32))[None, :])).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Shapes: forms G = x @ x^T and applies g - row_mean - col_mean + grand_mean.",
        code='''def _doubly_center_gram(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "doubly_center_gram"):
        return backend.ops.numpy.doubly_center_gram(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    if len(x.shape) < 2:
        x = backend.ops.numpy.reshape(x, (1, -1))
    g = backend.ops.numpy.matmul(x, backend.ops.numpy.swapaxes(x, -2, -1))
    rm = backend.ops.numpy.mean(g, axis=-1, keepdims=True)
    cm = backend.ops.numpy.mean(g, axis=-2, keepdims=True)
    gm = backend.ops.numpy.mean(g, axis=(-2, -1), keepdims=True)
    return backend.ops.numpy.add(backend.ops.numpy.subtract(backend.ops.numpy.subtract(g, rm), cm), gm)''',
    ),
    dict(
        name="matrix_square_gram", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Square of the Gram matrix `G @ G` where `G = x @ x^T`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Squared Gram matrix.",
        ref="(lambda g: np.matmul(g, g))((lambda a: np.matmul(a, np.swapaxes(a, -2, -1)))(x.astype(np.result_type(x, np.float32)) if x.ndim >= 2 else x.astype(np.result_type(x, np.float32))[None, :])).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: g = matmul(x, swapaxes(x, -2, -1)); returns matmul(g, g).",
        code='''def _matrix_square_gram(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "matrix_square_gram"):
        return backend.ops.numpy.matrix_square_gram(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    if len(x.shape) < 2:
        x = backend.ops.numpy.reshape(x, (1, -1))
    g = backend.ops.numpy.matmul(x, backend.ops.numpy.swapaxes(x, -2, -1))
    return backend.ops.numpy.matmul(g, g)''',
    ),
    dict(
        name="cross_gram_pair", module="numpy", signature="x, y", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Cross-Gram matrix `x @ y^T` over the last two axes (1D inputs promoted to `(1, n)`).\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n\nReturns:\n    Cross-Gram matrix.",
        ref="(lambda a, b: np.matmul(a, np.swapaxes(b, -2, -1)))(x.astype(np.result_type(x, y, np.float32)) if x.ndim >= 2 else x.astype(np.result_type(x, y, np.float32))[None, :], y.astype(np.result_type(x, y, np.float32)) if y.ndim >= 2 else y.astype(np.result_type(x, y, np.float32))[None, :]).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Shapes: promotes 1D inputs to (1, -1) and returns matmul(x, swapaxes(y, -2, -1)).",
        code='''def _cross_gram_pair(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "cross_gram_pair"):
        return backend.ops.numpy.cross_gram_pair(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    if len(x.shape) < 2:
        x = backend.ops.numpy.reshape(x, (1, -1))
    if len(y.shape) < 2:
        y = backend.ops.numpy.reshape(y, (1, -1))
    return backend.ops.numpy.matmul(x, backend.ops.numpy.swapaxes(y, -2, -1))''',
    ),
    dict(
        name="skew_cross_gram", module="numpy", signature="x, y", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Skew-symmetric part `0.5 * (A - A^T)` of `A = x @ y^T`.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n\nReturns:\n    Skew-symmetric matrix.",
        ref="(lambda a: 0.5 * (a - np.swapaxes(a, -2, -1)))((lambda u, v: np.matmul(u, np.swapaxes(v, -2, -1)))(x.astype(np.result_type(x, y, np.float32)) if x.ndim >= 2 else x.astype(np.result_type(x, y, np.float32))[None, :], y.astype(np.result_type(x, y, np.float32)) if y.ndim >= 2 else y.astype(np.result_type(x, y, np.float32))[None, :])).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Composition: forms A = x @ y^T and returns 0.5 * (A - swapaxes(A, -2, -1)).",
        code='''def _skew_cross_gram(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "skew_cross_gram"):
        return backend.ops.numpy.skew_cross_gram(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    if len(x.shape) < 2:
        x = backend.ops.numpy.reshape(x, (1, -1))
    if len(y.shape) < 2:
        y = backend.ops.numpy.reshape(y, (1, -1))
    a = backend.ops.numpy.matmul(x, backend.ops.numpy.swapaxes(y, -2, -1))
    return backend.ops.numpy.multiply(
        backend.ops.cast(0.5, dtype),
        backend.ops.numpy.subtract(a, backend.ops.numpy.swapaxes(a, -2, -1)),
    )''',
    ),
    dict(
        name="sym_cross_gram", module="numpy", signature="x, y", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Symmetric part `0.5 * (A + A^T)` of `A = x @ y^T`.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n\nReturns:\n    Symmetric matrix.",
        ref="(lambda a: 0.5 * (a + np.swapaxes(a, -2, -1)))((lambda u, v: np.matmul(u, np.swapaxes(v, -2, -1)))(x.astype(np.result_type(x, y, np.float32)) if x.ndim >= 2 else x.astype(np.result_type(x, y, np.float32))[None, :], y.astype(np.result_type(x, y, np.float32)) if y.ndim >= 2 else y.astype(np.result_type(x, y, np.float32))[None, :])).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Composition: forms A = x @ y^T and returns 0.5 * (A + swapaxes(A, -2, -1)).",
        code='''def _sym_cross_gram(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sym_cross_gram"):
        return backend.ops.numpy.sym_cross_gram(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    if len(x.shape) < 2:
        x = backend.ops.numpy.reshape(x, (1, -1))
    if len(y.shape) < 2:
        y = backend.ops.numpy.reshape(y, (1, -1))
    a = backend.ops.numpy.matmul(x, backend.ops.numpy.swapaxes(y, -2, -1))
    return backend.ops.numpy.multiply(
        backend.ops.cast(0.5, dtype),
        backend.ops.numpy.add(a, backend.ops.numpy.swapaxes(a, -2, -1)),
    )''',
    ),
    dict(
        name="commutator_grams", module="numpy", signature="x, y", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Matrix commutator `[Gx, Gy] = Gx @ Gy - Gy @ Gx` of Gram matrices `Gx = x @ x^T` and `Gy = y @ y^T`.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n\nReturns:\n    Skew-symmetric commutator matrix.",
        ref="(lambda gx, gy: np.matmul(gx, gy) - np.matmul(gy, gx))((lambda a: np.matmul(a, np.swapaxes(a, -2, -1)))(x.astype(np.result_type(x, y, np.float32)) if x.ndim >= 2 else x.astype(np.result_type(x, y, np.float32))[None, :]), (lambda b: np.matmul(b, np.swapaxes(b, -2, -1)))(y.astype(np.result_type(x, y, np.float32)) if y.ndim >= 2 else y.astype(np.result_type(x, y, np.float32))[None, :])).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Composition: builds Gx = x @ x^T, Gy = y @ y^T, returns Gx @ Gy - Gy @ Gx.",
        code='''def _commutator_grams(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "commutator_grams"):
        return backend.ops.numpy.commutator_grams(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    if len(x.shape) < 2:
        x = backend.ops.numpy.reshape(x, (1, -1))
    if len(y.shape) < 2:
        y = backend.ops.numpy.reshape(y, (1, -1))
    gx = backend.ops.numpy.matmul(x, backend.ops.numpy.swapaxes(x, -2, -1))
    gy = backend.ops.numpy.matmul(y, backend.ops.numpy.swapaxes(y, -2, -1))
    return backend.ops.numpy.subtract(backend.ops.numpy.matmul(gx, gy), backend.ops.numpy.matmul(gy, gx))''',
    ),
    dict(
        name="anticommutator_grams", module="numpy", signature="x, y", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Matrix anticommutator `Gx @ Gy + Gy @ Gx` of Gram matrices `Gx = x @ x^T` and `Gy = y @ y^T`.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n\nReturns:\n    Symmetric anticommutator matrix.",
        ref="(lambda gx, gy: np.matmul(gx, gy) + np.matmul(gy, gx))((lambda a: np.matmul(a, np.swapaxes(a, -2, -1)))(x.astype(np.result_type(x, y, np.float32)) if x.ndim >= 2 else x.astype(np.result_type(x, y, np.float32))[None, :]), (lambda b: np.matmul(b, np.swapaxes(b, -2, -1)))(y.astype(np.result_type(x, y, np.float32)) if y.ndim >= 2 else y.astype(np.result_type(x, y, np.float32))[None, :])).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Composition: builds Gx, Gy and returns Gx @ Gy + Gy @ Gx.",
        code='''def _anticommutator_grams(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "anticommutator_grams"):
        return backend.ops.numpy.anticommutator_grams(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    if len(x.shape) < 2:
        x = backend.ops.numpy.reshape(x, (1, -1))
    if len(y.shape) < 2:
        y = backend.ops.numpy.reshape(y, (1, -1))
    gx = backend.ops.numpy.matmul(x, backend.ops.numpy.swapaxes(x, -2, -1))
    gy = backend.ops.numpy.matmul(y, backend.ops.numpy.swapaxes(y, -2, -1))
    return backend.ops.numpy.add(backend.ops.numpy.matmul(gx, gy), backend.ops.numpy.matmul(gy, gx))''',
    ),
    dict(
        name="off_diag_gram", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Gram matrix `x @ x^T` with its main diagonal zeroed out.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Zero-diagonal Gram matrix.",
        ref="(lambda g: g * (1.0 - np.eye(g.shape[-1], dtype=g.dtype)))((lambda a: np.matmul(a, np.swapaxes(a, -2, -1)))(x.astype(np.result_type(x, np.float32)) if x.ndim >= 2 else x.astype(np.result_type(x, np.float32))[None, :])).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Shapes: forms G = x @ x^T and multiplies by off-diagonal mask (i != j).",
        code='''def _off_diag_gram(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "off_diag_gram"):
        return backend.ops.numpy.off_diag_gram(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    if len(x.shape) < 2:
        x = backend.ops.numpy.reshape(x, (1, -1))
    g = backend.ops.numpy.matmul(x, backend.ops.numpy.swapaxes(x, -2, -1))
    m = backend.ops.shape(x)[-2]
    idx = backend.ops.numpy.arange(m, dtype="int32")
    mask = backend.ops.cast(
        backend.ops.numpy.not_equal(backend.ops.numpy.expand_dims(idx, 1), backend.ops.numpy.expand_dims(idx, 0)),
        dtype,
    )
    return backend.ops.numpy.multiply(g, mask)''',
    ),
    dict(
        name="householder_reflect_axis", module="numpy", signature="x, v, axis=-1", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Householder reflection of `x` across hyperplane normal to `v` along `axis`: `x - 2 * (dot(x, v) / dot(v, v)) * v`, returning `x` if `v == 0`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    v: Normal vector tensor.\n    axis: Reflection axis.\n\nReturns:\n    Reflected tensor.",
        ref="(lambda a, b: (lambda vv, xv: np.where(vv == 0, a, a - 2.0 * (xv / np.where(vv == 0, 1.0, vv)) * b))(np.sum(b * b, axis=-1, keepdims=True), np.sum(a * b, axis=-1, keepdims=True)))(x.astype(np.result_type(x, y, np.float32)), y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, v) promoted to float.\n"
             "- Autodiff: double where masks dot(v, v) == 0 to 1 before dividing, returning x unchanged when v == 0.",
        code='''def _householder_reflect_axis(x, v, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "householder_reflect_axis"):
        return backend.ops.numpy.householder_reflect_axis(x, v, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    v = backend.ops.convert_to_tensor(v)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, v.dtype))
    x = backend.ops.cast(x, dtype)
    v = backend.ops.cast(v, dtype)
    xv = backend.ops.numpy.sum(backend.ops.numpy.multiply(x, v), axis=axis, keepdims=True)
    vv = backend.ops.numpy.sum(backend.ops.numpy.square(v), axis=axis, keepdims=True)
    is_zero = backend.ops.numpy.equal(vv, backend.ops.cast(0.0, dtype))
    safe_vv = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(vv), vv)
    scale = backend.ops.numpy.multiply(backend.ops.cast(2.0, dtype), backend.ops.numpy.divide(xv, safe_vv))
    reflected = backend.ops.numpy.subtract(x, backend.ops.numpy.multiply(scale, v))
    return backend.ops.numpy.where(is_zero, x, reflected)''',
        naive_code='''def _householder_reflect_axis(x, v, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "householder_reflect_axis"):
        return backend.ops.numpy.householder_reflect_axis(x, v, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    v = backend.ops.convert_to_tensor(v)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, v.dtype))
    x = backend.ops.cast(x, dtype)
    v = backend.ops.cast(v, dtype)
    xv = backend.ops.numpy.sum(backend.ops.numpy.multiply(x, v), axis=axis, keepdims=True)
    vv = backend.ops.numpy.sum(backend.ops.numpy.square(v), axis=axis, keepdims=True)
    return backend.ops.numpy.where(backend.ops.numpy.equal(vv, backend.ops.cast(0.0, dtype)), x, backend.ops.numpy.subtract(x, backend.ops.numpy.multiply(backend.ops.numpy.multiply(backend.ops.cast(2.0, dtype), backend.ops.numpy.divide(xv, vv)), v)))''',
    ),
    dict(
        name="ortho_complement_axis", module="numpy", signature="x, v, axis=-1", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Gram-Schmidt orthogonal complement `x - (dot(x, v) / dot(v, v)) * v` along `axis`, returning `x` if `v == 0`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    v: Basis direction tensor.\n    axis: Projection axis.\n\nReturns:\n    Orthogonalized tensor.",
        ref="(lambda a, b: (lambda vv, xv: np.where(vv == 0, a, a - (xv / np.where(vv == 0, 1.0, vv)) * b))(np.sum(b * b, axis=-1, keepdims=True), np.sum(a * b, axis=-1, keepdims=True)))(x.astype(np.result_type(x, y, np.float32)), y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, v) promoted to float.\n"
             "- Autodiff: double where masks dot(v, v) == 0 to 1 before dividing, returning x when v == 0.",
        code='''def _ortho_complement_axis(x, v, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "ortho_complement_axis"):
        return backend.ops.numpy.ortho_complement_axis(x, v, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    v = backend.ops.convert_to_tensor(v)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, v.dtype))
    x = backend.ops.cast(x, dtype)
    v = backend.ops.cast(v, dtype)
    xv = backend.ops.numpy.sum(backend.ops.numpy.multiply(x, v), axis=axis, keepdims=True)
    vv = backend.ops.numpy.sum(backend.ops.numpy.square(v), axis=axis, keepdims=True)
    is_zero = backend.ops.numpy.equal(vv, backend.ops.cast(0.0, dtype))
    safe_vv = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(vv), vv)
    out = backend.ops.numpy.subtract(x, backend.ops.numpy.multiply(backend.ops.numpy.divide(xv, safe_vv), v))
    return backend.ops.numpy.where(is_zero, x, out)''',
        naive_code='''def _ortho_complement_axis(x, v, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "ortho_complement_axis"):
        return backend.ops.numpy.ortho_complement_axis(x, v, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    v = backend.ops.convert_to_tensor(v)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, v.dtype))
    x = backend.ops.cast(x, dtype)
    v = backend.ops.cast(v, dtype)
    xv = backend.ops.numpy.sum(backend.ops.numpy.multiply(x, v), axis=axis, keepdims=True)
    vv = backend.ops.numpy.sum(backend.ops.numpy.square(v), axis=axis, keepdims=True)
    return backend.ops.numpy.where(backend.ops.numpy.equal(vv, backend.ops.cast(0.0, dtype)), x, backend.ops.numpy.subtract(x, backend.ops.numpy.multiply(backend.ops.numpy.divide(xv, vv), v)))''',
    ),
    dict(
        name="rayleigh_gram_quotient", module="numpy", signature="x, y, axis=-1", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Rayleigh quotient `(x^T (y y^T) x) / (x^T x) = dot(x, y)**2 / dot(x, x)` along `axis`, returning `0` when `x == 0`.\n\n"
                  "Arguments:\n    x: Vector tensor.\n    y: Rank-1 operator vector.\n    axis: Axis to reduce.\n\nReturns:\n    Rayleigh quotient tensor.",
        ref="(lambda a, b: (lambda xx, xy: np.where(xx == 0, 0.0, np.square(xy) / np.where(xx == 0, 1.0, xx)))(np.sum(a * a, axis=-1), np.sum(a * b, axis=-1)))(x.astype(np.result_type(x, y, np.float32)), y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Autodiff: double where masks dot(x, x) == 0 to 1 before dividing, returning 0 on zero slices.",
        code='''def _rayleigh_gram_quotient(x, y, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "rayleigh_gram_quotient"):
        return backend.ops.numpy.rayleigh_gram_quotient(x, y, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    xy = backend.ops.numpy.sum(backend.ops.numpy.multiply(x, y), axis=axis)
    xx = backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=axis)
    is_zero = backend.ops.numpy.equal(xx, backend.ops.cast(0.0, dtype))
    safe_xx = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(xx), xx)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(xy), backend.ops.numpy.divide(backend.ops.numpy.square(xy), safe_xx))''',
        naive_code='''def _rayleigh_gram_quotient(x, y, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "rayleigh_gram_quotient"):
        return backend.ops.numpy.rayleigh_gram_quotient(x, y, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    xy = backend.ops.numpy.sum(backend.ops.numpy.multiply(x, y), axis=axis)
    xx = backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=axis)
    return backend.ops.numpy.where(backend.ops.numpy.equal(xx, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(xy), backend.ops.numpy.divide(backend.ops.numpy.square(xy), xx))''',
    ),
    dict(
        name="outer_sym_last", module="numpy", signature="x, y", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Symmetric outer product `0.5 * (x o y + y o x)` along the last axis.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n\nReturns:\n    Symmetric matrix tensor `(..., n, n)`.",
        ref="(0.5 * (x.astype(np.result_type(x, y, np.float32))[..., :, None] * y.astype(np.result_type(x, y, np.float32))[..., None, :] + y.astype(np.result_type(x, y, np.float32))[..., :, None] * x.astype(np.result_type(x, y, np.float32))[..., None, :])).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Shapes: 0.5 * (outer(x, y) + outer(y, x)) via expand_dims.",
        code='''def _outer_sym_last(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "outer_sym_last"):
        return backend.ops.numpy.outer_sym_last(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    o1 = backend.ops.numpy.multiply(backend.ops.numpy.expand_dims(x, -1), backend.ops.numpy.expand_dims(y, -2))
    o2 = backend.ops.numpy.multiply(backend.ops.numpy.expand_dims(y, -1), backend.ops.numpy.expand_dims(x, -2))
    return backend.ops.numpy.multiply(backend.ops.cast(0.5, dtype), backend.ops.numpy.add(o1, o2))''',
    ),
    dict(
        name="outer_skew_last", module="numpy", signature="x, y", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Skew-symmetric outer product `0.5 * (x o y - y o x)` along the last axis (exterior/wedge product).\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n\nReturns:\n    Skew-symmetric matrix tensor `(..., n, n)`.",
        ref="(0.5 * (x.astype(np.result_type(x, y, np.float32))[..., :, None] * y.astype(np.result_type(x, y, np.float32))[..., None, :] - y.astype(np.result_type(x, y, np.float32))[..., :, None] * x.astype(np.result_type(x, y, np.float32))[..., None, :])).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Shapes: 0.5 * (outer(x, y) - outer(y, x)) via expand_dims.",
        code='''def _outer_skew_last(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "outer_skew_last"):
        return backend.ops.numpy.outer_skew_last(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    o1 = backend.ops.numpy.multiply(backend.ops.numpy.expand_dims(x, -1), backend.ops.numpy.expand_dims(y, -2))
    o2 = backend.ops.numpy.multiply(backend.ops.numpy.expand_dims(y, -1), backend.ops.numpy.expand_dims(x, -2))
    return backend.ops.numpy.multiply(backend.ops.cast(0.5, dtype), backend.ops.numpy.subtract(o1, o2))''',
    ),
    dict(
        name="givens_rotate_pair", module="numpy", signature="x, y, theta=0.5", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Apply 2D Givens rotation `cos(theta) * x - sin(theta) * y`.\n\n"
                  "Arguments:\n    x: First coordinate tensor.\n    y: Second coordinate tensor.\n    theta: Rotation angle in radians.\n\nReturns:\n    Rotated first coordinate.",
        ref="(np.cos(0.5) * x.astype(np.result_type(x, y, np.float32)) - np.sin(0.5) * y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Composition: cos(theta) * x - sin(theta) * y with precomputed python_math scalars cast to dtype.",
        code='''def _givens_rotate_pair(x, y, theta=0.5):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "givens_rotate_pair"):
        return backend.ops.numpy.givens_rotate_pair(x, y, theta=theta)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    c = backend.ops.cast(python_math.cos(theta), dtype)
    s = backend.ops.cast(python_math.sin(theta), dtype)
    return backend.ops.numpy.subtract(backend.ops.numpy.multiply(c, x), backend.ops.numpy.multiply(s, y))''',
    ),
    dict(
        name="givens_rotate_second", module="numpy", signature="x, y, theta=0.5", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Second component of 2D Givens rotation `sin(theta) * x + cos(theta) * y`.\n\n"
                  "Arguments:\n    x: First coordinate tensor.\n    y: Second coordinate tensor.\n    theta: Rotation angle in radians.\n\nReturns:\n    Rotated second coordinate.",
        ref="(np.sin(0.5) * x.astype(np.result_type(x, y, np.float32)) + np.cos(0.5) * y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Composition: sin(theta) * x + cos(theta) * y.",
        code='''def _givens_rotate_second(x, y, theta=0.5):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "givens_rotate_second"):
        return backend.ops.numpy.givens_rotate_second(x, y, theta=theta)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    c = backend.ops.cast(python_math.cos(theta), dtype)
    s = backend.ops.cast(python_math.sin(theta), dtype)
    return backend.ops.numpy.add(backend.ops.numpy.multiply(s, x), backend.ops.numpy.multiply(c, y))''',
    ),
    dict(
        name="center_rows_and_cols", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Doubly-center the last two axes (`x - row_mean - col_mean + grand_mean`; centers 1D along axis 0).\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Doubly-centered tensor.",
        ref="(lambda a: a - np.mean(a, axis=-1, keepdims=True) - np.mean(a, axis=-2, keepdims=True) + np.mean(a, axis=(-2, -1), keepdims=True) if a.ndim >= 2 else a - np.mean(a, axis=-1, keepdims=True))(x.astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Shapes: subtracts row and column means and adds grand mean for rank >= 2, else subtracts mean.",
        code='''def _center_rows_and_cols(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "center_rows_and_cols"):
        return backend.ops.numpy.center_rows_and_cols(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    if len(x.shape) < 2:
        return backend.ops.numpy.subtract(x, backend.ops.numpy.mean(x, axis=-1, keepdims=True))
    rm = backend.ops.numpy.mean(x, axis=-1, keepdims=True)
    cm = backend.ops.numpy.mean(x, axis=-2, keepdims=True)
    gm = backend.ops.numpy.mean(x, axis=(-2, -1), keepdims=True)
    return backend.ops.numpy.add(backend.ops.numpy.subtract(backend.ops.numpy.subtract(x, rm), cm), gm)''',
    ),
    dict(
        name="col_l2_normalize", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="L2-normalize columns (axis -2 for rank >= 2, else axis -1), returning `0` on zero columns.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Column-normalized tensor.",
        ref="(lambda a, ax: (lambda s2: np.where(s2 == 0, 0.0, a / np.sqrt(np.where(s2 == 0, 1.0, s2))))(np.sum(np.square(a), axis=ax, keepdims=True)))(x.astype(np.result_type(x, np.float32)), -2 if x.ndim >= 2 else -1).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: double where masks zero column norm to 1 before sqrt and division.",
        code='''def _col_l2_normalize(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "col_l2_normalize"):
        return backend.ops.numpy.col_l2_normalize(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    ax = -2 if len(x.shape) >= 2 else -1
    s2 = backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=ax, keepdims=True)
    is_zero = backend.ops.numpy.equal(s2, backend.ops.cast(0.0, dtype))
    safe_s2 = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(s2), s2)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(x), backend.ops.numpy.divide(x, backend.ops.numpy.sqrt(safe_s2)))''',
        naive_code='''def _col_l2_normalize(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "col_l2_normalize"):
        return backend.ops.numpy.col_l2_normalize(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    ax = -2 if len(x.shape) >= 2 else -1
    n = backend.ops.numpy.sqrt(backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=ax, keepdims=True))
    return backend.ops.numpy.where(backend.ops.numpy.equal(n, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(x), backend.ops.numpy.divide(x, n))''',
    ),
    dict(
        name="spectral_power_step", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="One power-iteration step `G @ v / ||G @ v||` on `G = x @ x^T` starting from `v = ones`, returning `0` on zero output.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Updated unit vector tensor.",
        ref="(lambda a: (lambda g: (lambda w: (lambda s2: np.where(s2 == 0, 0.0, w / np.sqrt(np.where(s2 == 0, 1.0, s2))))(np.sum(np.square(w), axis=-1, keepdims=True)))(np.sum(g, axis=-1)))(np.matmul(a, np.swapaxes(a, -2, -1))))(x.astype(np.result_type(x, np.float32)) if x.ndim >= 2 else x.astype(np.result_type(x, np.float32))[None, :]).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: computes w = sum(G, axis=-1) = G @ ones, then L2-normalizes with double where guard.",
        code='''def _spectral_power_step(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "spectral_power_step"):
        return backend.ops.numpy.spectral_power_step(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    if len(x.shape) < 2:
        x = backend.ops.numpy.reshape(x, (1, -1))
    g = backend.ops.numpy.matmul(x, backend.ops.numpy.swapaxes(x, -2, -1))
    w = backend.ops.numpy.sum(g, axis=-1)
    s2 = backend.ops.numpy.sum(backend.ops.numpy.square(w), axis=-1, keepdims=True)
    is_zero = backend.ops.numpy.equal(s2, backend.ops.cast(0.0, dtype))
    safe_s2 = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(s2), s2)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(w), backend.ops.numpy.divide(w, backend.ops.numpy.sqrt(safe_s2)))''',
    ),
    dict(
        name="hadamard_gram_sq", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Elementwise square of the Gram matrix `(x @ x^T)**2` (quadratic polynomial kernel).\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Kernel matrix tensor.",
        ref="(lambda a: np.square(np.matmul(a, np.swapaxes(a, -2, -1))))(x.astype(np.result_type(x, np.float32)) if x.ndim >= 2 else x.astype(np.result_type(x, np.float32))[None, :]).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: square(matmul(x, swapaxes(x, -2, -1))).",
        code='''def _hadamard_gram_sq(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "hadamard_gram_sq"):
        return backend.ops.numpy.hadamard_gram_sq(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    if len(x.shape) < 2:
        x = backend.ops.numpy.reshape(x, (1, -1))
    g = backend.ops.numpy.matmul(x, backend.ops.numpy.swapaxes(x, -2, -1))
    return backend.ops.numpy.square(g)''',
    ),
    dict(
        name="poly_kernel_deg2", module="numpy", signature="x, y, c=1.0", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Degree-2 polynomial kernel matrix `(x @ y^T + c)**2` over the last two axes.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    c: Additive constant.\n\nReturns:\n    Kernel matrix tensor.",
        ref="(lambda a, b: np.square(np.matmul(a, np.swapaxes(b, -2, -1)) + 1.0))(x.astype(np.result_type(x, y, np.float32)) if x.ndim >= 2 else x.astype(np.result_type(x, y, np.float32))[None, :], y.astype(np.result_type(x, y, np.float32)) if y.ndim >= 2 else y.astype(np.result_type(x, y, np.float32))[None, :]).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Composition: square(matmul(x, swapaxes(y, -2, -1)) + c).",
        code='''def _poly_kernel_deg2(x, y, c=1.0):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "poly_kernel_deg2"):
        return backend.ops.numpy.poly_kernel_deg2(x, y, c=c)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    if len(x.shape) < 2:
        x = backend.ops.numpy.reshape(x, (1, -1))
    if len(y.shape) < 2:
        y = backend.ops.numpy.reshape(y, (1, -1))
    g = backend.ops.numpy.matmul(x, backend.ops.numpy.swapaxes(y, -2, -1))
    return backend.ops.numpy.square(backend.ops.numpy.add(g, backend.ops.cast(c, dtype)))''',
    ),
    dict(
        name="sigmoid_kernel_mat", module="numpy", signature="x, y, alpha=0.5, c=0.0", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Hyperbolic tangent (sigmoid) kernel matrix `tanh(alpha * (x @ y^T) + c)`.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n    alpha: Scale.\n    c: Bias.\n\nReturns:\n    Kernel matrix tensor.",
        ref="(lambda a, b: np.tanh(0.5 * np.matmul(a, np.swapaxes(b, -2, -1))))(x.astype(np.result_type(x, y, np.float32)) if x.ndim >= 2 else x.astype(np.result_type(x, y, np.float32))[None, :], y.astype(np.result_type(x, y, np.float32)) if y.ndim >= 2 else y.astype(np.result_type(x, y, np.float32))[None, :]).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Composition: tanh(alpha * matmul(x, swapaxes(y, -2, -1)) + c).",
        code='''def _sigmoid_kernel_mat(x, y, alpha=0.5, c=0.0):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sigmoid_kernel_mat"):
        return backend.ops.numpy.sigmoid_kernel_mat(x, y, alpha=alpha, c=c)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    if len(x.shape) < 2:
        x = backend.ops.numpy.reshape(x, (1, -1))
    if len(y.shape) < 2:
        y = backend.ops.numpy.reshape(y, (1, -1))
    g = backend.ops.numpy.matmul(x, backend.ops.numpy.swapaxes(y, -2, -1))
    return backend.ops.numpy.tanh(
        backend.ops.numpy.add(backend.ops.numpy.multiply(backend.ops.cast(alpha, dtype), g), backend.ops.cast(c, dtype))
    )''',
    ),
    dict(
        name="row_dot_self", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Diagonal of `x @ x^T`, i.e., squared L2 norm of each row `sum(x**2, axis=-1)`.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Row squared-norm tensor.",
        ref="np.sum(np.square(x.astype(np.result_type(x, np.float32))), axis=-1).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: sum(square(x), axis=-1).",
        code='''def _row_dot_self(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "row_dot_self"):
        return backend.ops.numpy.row_dot_self(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=-1)''',
    ),
    dict(
        name="col_dot_self", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Diagonal of `x^T @ x`, i.e., squared L2 norm of each column `sum(x**2, axis=-2)` (or axis -1 for 1D).\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Column squared-norm tensor.",
        ref="np.sum(np.square(x.astype(np.result_type(x, np.float32))), axis=-2 if x.ndim >= 2 else -1).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Shapes: reduces sum(square(x)) along axis -2 for rank >= 2, else -1.",
        code='''def _col_dot_self(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "col_dot_self"):
        return backend.ops.numpy.col_dot_self(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    ax = -2 if len(x.shape) >= 2 else -1
    return backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=ax)''',
    ),
    dict(
        name="bilinear_hadamard_sum", module="numpy", signature="x, y", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Frobenius inner product `sum(x * y)` over the last two axes (or axis -1 for 1D).\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n\nReturns:\n    Frobenius inner product tensor.",
        ref="np.sum(x.astype(np.result_type(x, y, np.float32)) * y.astype(np.result_type(x, y, np.float32)), axis=(-2, -1) if x.ndim >= 2 else -1).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Shapes: reduces sum(x * y) over (-2, -1) for rank >= 2, else -1.",
        code='''def _bilinear_hadamard_sum(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "bilinear_hadamard_sum"):
        return backend.ops.numpy.bilinear_hadamard_sum(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    axes = (-2, -1) if len(x.shape) >= 2 else -1
    return backend.ops.numpy.sum(backend.ops.numpy.multiply(x, y), axis=axes)''',
    ),
    dict(
        name="frobenius_cosine_sim", module="numpy", signature="x, y", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Matrix cosine similarity `<x, y>_F / (||x||_F ||y||_F)` over the last two axes, returning `0` on zero matrices.\n\n"
                  "Arguments:\n    x: First tensor.\n    y: Second tensor.\n\nReturns:\n    Matrix cosine similarity tensor.",
        ref="(lambda a, b, ax: (lambda d, p: np.where(p == 0, 0.0, d / np.sqrt(np.where(p == 0, 1.0, p))))(np.sum(a * b, axis=ax), np.sum(a * a, axis=ax) * np.sum(b * b, axis=ax)))(x.astype(np.result_type(x, y, np.float32)), y.astype(np.result_type(x, y, np.float32)), (-2, -1) if x.ndim >= 2 else -1).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(x, y) promoted to float.\n"
             "- Autodiff: double where masks zero Frobenius norm product to 1 before sqrt and division.",
        code='''def _frobenius_cosine_sim(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "frobenius_cosine_sim"):
        return backend.ops.numpy.frobenius_cosine_sim(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    axes = (-2, -1) if len(x.shape) >= 2 else -1
    dot = backend.ops.numpy.sum(backend.ops.numpy.multiply(x, y), axis=axes)
    prod = backend.ops.numpy.multiply(
        backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=axes),
        backend.ops.numpy.sum(backend.ops.numpy.square(y), axis=axes),
    )
    is_zero = backend.ops.numpy.equal(prod, backend.ops.cast(0.0, dtype))
    safe_prod = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(prod), prod)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(dot), backend.ops.numpy.divide(dot, backend.ops.numpy.sqrt(safe_prod)))''',
        naive_code='''def _frobenius_cosine_sim(x, y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "frobenius_cosine_sim"):
        return backend.ops.numpy.frobenius_cosine_sim(x, y)
    x = backend.ops.convert_to_tensor(x)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))
    x = backend.ops.cast(x, dtype)
    y = backend.ops.cast(y, dtype)
    axes = (-2, -1) if len(x.shape) >= 2 else -1
    dot = backend.ops.numpy.sum(backend.ops.numpy.multiply(x, y), axis=axes)
    den = backend.ops.numpy.sqrt(backend.ops.numpy.multiply(backend.ops.numpy.sum(backend.ops.numpy.square(x), axis=axes), backend.ops.numpy.sum(backend.ops.numpy.square(y), axis=axes)))
    return backend.ops.numpy.where(backend.ops.numpy.equal(den, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(dot), backend.ops.numpy.divide(dot, den))''',
    ),
    dict(
        name="scaled_dot_attn_scores", module="numpy", signature="q, k", arity=2, domain="any",
        differentiable=True, float_output=True,
        docstring="Scaled dot-product attention scores `(q @ k^T) / sqrt(d_k)` where `d_k = shape(q)[-1]`.\n\n"
                  "Arguments:\n    q: Query tensor.\n    k: Key tensor.\n\nReturns:\n    Scaled score matrix.",
        ref="(lambda a, b: np.matmul(a, np.swapaxes(b, -2, -1)) / np.sqrt(float(a.shape[-1])))(x.astype(np.result_type(x, y, np.float32)) if x.ndim >= 2 else x.astype(np.result_type(x, y, np.float32))[None, :], y.astype(np.result_type(x, y, np.float32)) if y.ndim >= 2 else y.astype(np.result_type(x, y, np.float32))[None, :]).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(q, k) promoted to float.\n"
             "- Shapes: reads d_k = backend.ops.shape(q)[-1], divides q @ k^T by sqrt(cast(d_k, dtype)).",
        code='''def _scaled_dot_attn_scores(q, k):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "scaled_dot_attn_scores"):
        return backend.ops.numpy.scaled_dot_attn_scores(q, k)
    q = backend.ops.convert_to_tensor(q)
    k = backend.ops.convert_to_tensor(k)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(q.dtype, k.dtype))
    q = backend.ops.cast(q, dtype)
    k = backend.ops.cast(k, dtype)
    if len(q.shape) < 2:
        q = backend.ops.numpy.reshape(q, (1, -1))
    if len(k.shape) < 2:
        k = backend.ops.numpy.reshape(k, (1, -1))
    d_k = backend.ops.cast(backend.ops.shape(q)[-1], dtype)
    return backend.ops.numpy.divide(
        backend.ops.numpy.matmul(q, backend.ops.numpy.swapaxes(k, -2, -1)),
        backend.ops.numpy.sqrt(d_k),
    )''',
    ),
    dict(
        name="diag_scale_rows_vec", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Scale each row of `x` by its row index `(i + 1)` along axis `-2` (or axis 0 for 1D).\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Row-scaled tensor.",
        ref="(x.astype(np.result_type(x, np.float32)) * (np.arange(1, x.shape[-2] + 1, dtype=np.result_type(x, np.float32))[:, None] if x.ndim >= 2 else np.arange(1, x.shape[0] + 1, dtype=np.result_type(x, np.float32)))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Shapes: builds 1..m via arange(1, m + 1) reshaped to (m, 1) for rank >= 2.",
        code='''def _diag_scale_rows_vec(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "diag_scale_rows_vec"):
        return backend.ops.numpy.diag_scale_rows_vec(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    if len(x.shape) < 2:
        w = backend.ops.numpy.arange(1, backend.ops.shape(x)[0] + 1, dtype=dtype)
        return backend.ops.numpy.multiply(x, w)
    m = backend.ops.shape(x)[-2]
    w = backend.ops.numpy.expand_dims(backend.ops.numpy.arange(1, m + 1, dtype=dtype), axis=-1)
    return backend.ops.numpy.multiply(x, w)''',
    ),
    dict(
        name="diag_scale_cols_vec", module="numpy", signature="x", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Scale each column of `x` by its column index `(j + 1)` along the last axis.\n\n"
                  "Arguments:\n    x: Input tensor.\n\nReturns:\n    Column-scaled tensor.",
        ref="(x.astype(np.result_type(x, np.float32)) * np.arange(1, x.shape[-1] + 1, dtype=np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Shapes: builds 1..n via arange(1, shape(x)[-1] + 1) and broadcasts along the last axis.",
        code='''def _diag_scale_cols_vec(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "diag_scale_cols_vec"):
        return backend.ops.numpy.diag_scale_cols_vec(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    n = backend.ops.shape(x)[-1]
    w = backend.ops.numpy.arange(1, n + 1, dtype=dtype)
    return backend.ops.numpy.multiply(x, w)''',
    ),

    # =========================================================================
    # FAMILY F: Extra High-Value Array Creation / Offset / Image Ops (20 tasks)
    # =========================================================================
    dict(
        name="ones_scaled_like", module="numpy", signature="x, scale=2.0, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Create a tensor with the same shape as `x` filled with `scale`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    scale: Fill value.\n    dtype: Optional float output dtype.\n\nReturns:\n    Constant tensor.",
        ref="np.full(x.shape, 2.0, dtype=np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Composition: multiply(ones_like(cast(x, out_dtype)), cast(scale, out_dtype)).",
        code='''def _ones_scaled_like(x, scale=2.0, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "ones_scaled_like"):
        return backend.ops.numpy.ones_scaled_like(x, scale=scale, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    return backend.ops.numpy.multiply(
        backend.ops.numpy.ones_like(backend.ops.cast(x, out_dtype)),
        backend.ops.cast(scale, out_dtype),
    )''',
    ),
    dict(
        name="causal_strict_lower_mask", module="numpy", signature="x, k=-1, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create an `(n, n)` strict causal mask `(i - j >= -k)` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    k: Negative diagonal offset.\n    dtype: Optional output dtype.\n\nReturns:\n    2D mask tensor `(n, n)`.",
        ref="(np.arange(x.shape[-1])[:, None] - np.arange(x.shape[-1])[None, :] >= 1).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Shapes: compares row - col >= -k over arange(n) and casts to out_dtype.",
        code='''def _causal_strict_lower_mask(x, k=-1, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "causal_strict_lower_mask"):
        return backend.ops.numpy.causal_strict_lower_mask(x, k=k, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype="int32")
    diff = backend.ops.numpy.subtract(backend.ops.numpy.expand_dims(idx, 1), backend.ops.numpy.expand_dims(idx, 0))
    return backend.ops.cast(backend.ops.numpy.greater_equal(diff, backend.ops.cast(-k, "int32")), out_dtype)''',
    ),
    dict(
        name="circulant_index_grid", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=False,
        docstring="Create an `(n, n)` circulant index matrix `(j - i) % n` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional output dtype.\n\nReturns:\n    2D circulant index matrix.",
        ref="((np.arange(x.shape[-1])[None, :] - np.arange(x.shape[-1])[:, None]) % x.shape[-1]).astype(x.dtype)",
        spec="- Dtype: defaults to x.dtype when dtype is None.\n"
             "- Shapes: computes mod(mod(j - i, n) + n, n) over arange(n) cast to out_dtype.",
        code='''def _circulant_index_grid(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "circulant_index_grid"):
        return backend.ops.numpy.circulant_index_grid(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = x.dtype if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype="int32")
    diff = backend.ops.numpy.subtract(backend.ops.numpy.expand_dims(idx, 0), backend.ops.numpy.expand_dims(idx, 1))
    nt = backend.ops.cast(n, "int32")
    grid = backend.ops.numpy.mod(backend.ops.numpy.add(backend.ops.numpy.mod(diff, nt), nt), nt)
    return backend.ops.cast(grid, out_dtype)''',
    ),
    dict(
        name="pascal_sum_ratio_grid", module="numpy", signature="x, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Create an `(n, n)` grid `(i + 1) / (i + j + 2)` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    dtype: Optional float output dtype.\n\nReturns:\n    2D matrix `(n, n)`.",
        ref="((np.arange(x.shape[-1], dtype=np.result_type(x, np.float32))[:, None] + 1.0) / (np.arange(x.shape[-1], dtype=np.result_type(x, np.float32))[:, None] + np.arange(x.shape[-1], dtype=np.result_type(x, np.float32))[None, :] + 2.0)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Shapes: builds (i + 1) / (i + j + 2) over arange(n, dtype=out_dtype).",
        code='''def _pascal_sum_ratio_grid(x, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "pascal_sum_ratio_grid"):
        return backend.ops.numpy.pascal_sum_ratio_grid(x, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype=out_dtype)
    r = backend.ops.numpy.add(backend.ops.numpy.expand_dims(idx, 1), backend.ops.cast(1.0, out_dtype))
    c = backend.ops.numpy.add(backend.ops.numpy.expand_dims(idx, 0), backend.ops.cast(1.0, out_dtype))
    return backend.ops.numpy.divide(r, backend.ops.numpy.add(r, c))''',
    ),
    dict(
        name="cauchy_matrix_like", module="numpy", signature="x, offset=1.0, dtype=None", arity=1, domain="any",
        differentiable=False, float_output=True,
        docstring="Create an `(n, n)` shifted Cauchy matrix `1 / (i + j + offset)` where `n = shape(x)[-1]`.\n\n"
                  "Arguments:\n    x: Reference tensor.\n    offset: Positive shift.\n    dtype: Optional float output dtype.\n\nReturns:\n    2D Cauchy matrix.",
        ref="(1.0 / (np.arange(x.shape[-1], dtype=np.result_type(x, np.float32))[:, None] + np.arange(x.shape[-1], dtype=np.result_type(x, np.float32))[None, :] + 1.0)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x.dtype) when dtype is None.\n"
             "- Shapes: 1 / (i + j + offset) over arange(n, dtype=out_dtype).",
        code='''def _cauchy_matrix_like(x, offset=1.0, dtype=None):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "cauchy_matrix_like"):
        return backend.ops.numpy.cauchy_matrix_like(x, offset=offset, dtype=dtype)
    x = backend.ops.convert_to_tensor(x)
    out_dtype = dtypes.promote_to_float_dtype(x.dtype) if dtype is None else dtype
    n = backend.ops.shape(x)[-1]
    idx = backend.ops.numpy.arange(n, dtype=out_dtype)
    den = backend.ops.numpy.add(
        backend.ops.numpy.add(backend.ops.numpy.expand_dims(idx, 1), backend.ops.numpy.expand_dims(idx, 0)),
        backend.ops.cast(offset, out_dtype),
    )
    return backend.ops.numpy.divide(backend.ops.cast(1.0, out_dtype), den)''',
    ),
    dict(
        name="channel_l1_prob_img", module="numpy", signature='images, data_format="channels_last"', arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Normalize non-negative image pixels to sum to 1 across channels, returning `0` on all-zero pixels.\n\n"
                  "Arguments:\n    images: Non-negative image tensor.\n    data_format: `channels_last` or `channels_first`.\n\nReturns:\n    Channel-probability image tensor.",
        ref="(lambda a: (lambda s: np.where(s == 0, 0.0, a / np.where(s == 0, 1.0, s)))(np.sum(a, axis=-1, keepdims=True)))(x.astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(images).\n"
             "- Autodiff: double where masks zero channel sum to 1 before dividing.",
        code='''def _channel_l1_prob_img(images, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "channel_l1_prob_img"):
        return backend.ops.numpy.channel_l1_prob_img(images, data_format=data_format)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(images.shape) >= 3 else 0)
    s = backend.ops.numpy.sum(images, axis=c_axis, keepdims=True)
    is_zero = backend.ops.numpy.equal(s, backend.ops.cast(0.0, dtype))
    safe_s = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(s), s)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(images), backend.ops.numpy.divide(images, safe_s))''',
        naive_code='''def _channel_l1_prob_img(images, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "channel_l1_prob_img"):
        return backend.ops.numpy.channel_l1_prob_img(images, data_format=data_format)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    c_axis = -1 if data_format == "channels_last" else (-3 if len(images.shape) >= 3 else 0)
    s = backend.ops.numpy.sum(images, axis=c_axis, keepdims=True)
    return backend.ops.numpy.where(backend.ops.numpy.equal(s, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(images), backend.ops.numpy.divide(images, s))''',
    ),
    dict(
        name="spatial_l2_norm_img", module="numpy", signature='images, data_format="channels_last", keepdims=False', arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Per-channel spatial L2 norm with a zero-norm autodiff guard.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `channels_last` or `channels_first`.\n    keepdims: Keep spatial axes.\n\nReturns:\n    Spatial L2 norm tensor.",
        ref="np.sqrt(np.sum(np.square(x.astype(np.result_type(x, np.float32))), axis=tuple(range(x.ndim - 1)) if x.ndim >= 2 else 0)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(images).\n"
             "- Autodiff: double where masks zero spatial squared norm to 1 before sqrt.",
        code='''def _spatial_l2_norm_img(images, data_format="channels_last", keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "spatial_l2_norm_img"):
        return backend.ops.numpy.spatial_l2_norm_img(images, data_format=data_format, keepdims=keepdims)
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
    s2 = backend.ops.numpy.sum(backend.ops.numpy.square(images), axis=axes, keepdims=keepdims)
    is_zero = backend.ops.numpy.equal(s2, backend.ops.cast(0.0, dtype))
    safe_s2 = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(s2), s2)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(s2), backend.ops.numpy.sqrt(safe_s2))''',
        naive_code='''def _spatial_l2_norm_img(images, data_format="channels_last", keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "spatial_l2_norm_img"):
        return backend.ops.numpy.spatial_l2_norm_img(images, data_format=data_format, keepdims=keepdims)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    ndim = len(images.shape)
    axes = 0 if ndim < 2 else (tuple(range(ndim - 1)) if data_format == "channels_last" else tuple(range(1, ndim)))
    return backend.ops.numpy.sqrt(backend.ops.numpy.sum(backend.ops.numpy.square(images), axis=axes, keepdims=keepdims))''',
    ),
    dict(
        name="spatial_l1_norm_img", module="numpy", signature='images, data_format="channels_last", keepdims=False', arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Per-channel spatial L1 norm according to `data_format`.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `channels_last` or `channels_first`.\n    keepdims: Keep spatial axes.\n\nReturns:\n    Spatial L1 norm tensor.",
        ref="np.sum(np.abs(x.astype(np.result_type(x, np.float32))), axis=tuple(range(x.ndim - 1)) if x.ndim >= 2 else 0).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(images).\n"
             "- Data format: sums abs(images) over resolved spatial axes.",
        code='''def _spatial_l1_norm_img(images, data_format="channels_last", keepdims=False):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "spatial_l1_norm_img"):
        return backend.ops.numpy.spatial_l1_norm_img(images, data_format=data_format, keepdims=keepdims)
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
    return backend.ops.numpy.sum(backend.ops.numpy.abs(images), axis=axes, keepdims=keepdims)''',
    ),
    dict(
        name="spatial_standardize_img", module="numpy", signature='images, data_format="channels_last"', arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Instance-standardize each channel over spatial axes `(x - mu) / std`, returning `0` on constant channels.\n\n"
                  "Arguments:\n    images: Input image tensor.\n    data_format: `channels_last` or `channels_first`.\n\nReturns:\n    Standardized image tensor.",
        ref="(lambda a, ax: (lambda c, v: np.where(v == 0, 0.0, c / np.sqrt(np.where(v == 0, 1.0, v))))(a - np.mean(a, axis=ax, keepdims=True), np.var(a, axis=ax, keepdims=True)))(x.astype(np.result_type(x, np.float32)), tuple(range(x.ndim - 1)) if x.ndim >= 2 else 0).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(images).\n"
             "- Autodiff: double where masks zero spatial variance to 1 before sqrt and division.",
        code='''def _spatial_standardize_img(images, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "spatial_standardize_img"):
        return backend.ops.numpy.spatial_standardize_img(images, data_format=data_format)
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
    c = backend.ops.numpy.subtract(images, backend.ops.numpy.mean(images, axis=axes, keepdims=True))
    var = backend.ops.numpy.mean(backend.ops.numpy.square(c), axis=axes, keepdims=True)
    is_zero = backend.ops.numpy.equal(var, backend.ops.cast(0.0, dtype))
    safe_var = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(var), var)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(c), backend.ops.numpy.divide(c, backend.ops.numpy.sqrt(safe_var)))''',
        naive_code='''def _spatial_standardize_img(images, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "spatial_standardize_img"):
        return backend.ops.numpy.spatial_standardize_img(images, data_format=data_format)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    ndim = len(images.shape)
    axes = 0 if ndim < 2 else (tuple(range(ndim - 1)) if data_format == "channels_last" else tuple(range(1, ndim)))
    c = backend.ops.numpy.subtract(images, backend.ops.numpy.mean(images, axis=axes, keepdims=True))
    sd = backend.ops.numpy.std(images, axis=axes, keepdims=True)
    return backend.ops.numpy.where(backend.ops.numpy.equal(sd, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(c), backend.ops.numpy.divide(c, sd))''',
    ),
    dict(
        name="image_exposure_scale", module="numpy", signature='images, stops=1.0, data_format="channels_last"', arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Scale image intensity by exposure factor `2**stops` (`exp(stops * log(2)) * images`).\n\n"
                  "Arguments:\n    images: Non-negative image tensor.\n    stops: Exposure stop shift.\n    data_format: `channels_last` or `channels_first`.\n\nReturns:\n    Exposure-scaled tensor.",
        ref="(2.0 * x.astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(images).\n"
             "- Composition: multiplies images by cast(2.0 ** stops, dtype).",
        code='''def _image_exposure_scale(images, stops=1.0, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "image_exposure_scale"):
        return backend.ops.numpy.image_exposure_scale(images, stops=stops, data_format=data_format)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    gain = backend.ops.cast(2.0 ** stops, dtype)
    return backend.ops.numpy.multiply(images, gain)''',
    ),
    dict(
        name="image_reinhard_tonemap", module="numpy", signature='images, data_format="channels_last"', arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Reinhard tone-mapping operator `images / (1 + images)` for non-negative HDR images.\n\n"
                  "Arguments:\n    images: Non-negative HDR image tensor.\n    data_format: `channels_last` or `channels_first`.\n\nReturns:\n    Tone-mapped tensor in [0, 1).",
        ref="(x.astype(np.result_type(x, np.float32)) / (1.0 + x.astype(np.result_type(x, np.float32)))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(images).\n"
             "- Composition: divide(images, add(1.0, images)).",
        code='''def _image_reinhard_tonemap(images, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "image_reinhard_tonemap"):
        return backend.ops.numpy.image_reinhard_tonemap(images, data_format=data_format)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    return backend.ops.numpy.divide(images, backend.ops.numpy.add(backend.ops.cast(1.0, dtype), images))''',
    ),
    dict(
        name="image_log_tonemap", module="numpy", signature='images, data_format="channels_last"', arity=1, domain="nonneg",
        differentiable=True, float_output=True,
        docstring="Logarithmic HDR compression `log1p(images) / log(2)`.\n\n"
                  "Arguments:\n    images: Non-negative HDR image tensor.\n    data_format: `channels_last` or `channels_first`.\n\nReturns:\n    Log-compressed tensor.",
        ref="(np.log1p(x.astype(np.result_type(x, np.float32))) / np.log(2.0)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(images).\n"
             "- Composition: log1p(images) * (1 / log(2)).",
        code='''def _image_log_tonemap(images, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "image_log_tonemap"):
        return backend.ops.numpy.image_log_tonemap(images, data_format=data_format)
    images = backend.ops.convert_to_tensor(images)
    dtype = dtypes.promote_to_float_dtype(images.dtype)
    images = backend.ops.cast(images, dtype)
    inv_log2 = backend.ops.cast(1.0 / python_math.log(2.0), dtype)
    return backend.ops.numpy.multiply(backend.ops.numpy.log1p(images), inv_log2)''',
    ),
    dict(
        name="image_psnr_pair", module="numpy", signature='img1, img2, data_format="channels_last"', arity=2, domain="unit",
        differentiable=True, float_output=True,
        docstring="Per-image PSNR proxy `-10 * log10(mean((img1 - img2)**2) + 1e-6)` over all elements.\n\n"
                  "Arguments:\n    img1: First `[0, 1]` image tensor.\n    img2: Second `[0, 1]` image tensor.\n    data_format: `channels_last` or `channels_first`.\n\nReturns:\n    Scalar PSNR value.",
        ref="(-10.0 * np.log10(np.mean(np.square(x.astype(np.result_type(x, y, np.float32)) - y.astype(np.result_type(x, y, np.float32)))) + 1e-6)).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(img1, img2) promoted to float.\n"
             "- Stability: adds 1e-6 floor inside log10 so identical images remain finite and differentiable.",
        code='''def _image_psnr_pair(img1, img2, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "image_psnr_pair"):
        return backend.ops.numpy.image_psnr_pair(img1, img2, data_format=data_format)
    img1 = backend.ops.convert_to_tensor(img1)
    img2 = backend.ops.convert_to_tensor(img2)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(img1.dtype, img2.dtype))
    img1 = backend.ops.cast(img1, dtype)
    img2 = backend.ops.cast(img2, dtype)
    mse = backend.ops.numpy.mean(backend.ops.numpy.square(backend.ops.numpy.subtract(img1, img2)))
    return backend.ops.numpy.multiply(
        backend.ops.cast(-10.0, dtype),
        backend.ops.numpy.log10(backend.ops.numpy.add(mse, backend.ops.cast(1e-6, dtype))),
    )''',
    ),
    dict(
        name="image_screen_blend", module="numpy", signature='img1, img2, data_format="channels_last"', arity=2, domain="unit",
        differentiable=True, float_output=True,
        docstring="Screen blend mode `1 - (1 - img1) * (1 - img2)` for `[0, 1]` images.\n\n"
                  "Arguments:\n    img1: First image tensor.\n    img2: Second image tensor.\n    data_format: `channels_last` or `channels_first`.\n\nReturns:\n    Screen-blended tensor.",
        ref="(1.0 - (1.0 - x.astype(np.result_type(x, y, np.float32))) * (1.0 - y.astype(np.result_type(x, y, np.float32)))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(img1, img2) promoted to float.\n"
             "- Composition: 1 - (1 - img1) * (1 - img2).",
        code='''def _image_screen_blend(img1, img2, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "image_screen_blend"):
        return backend.ops.numpy.image_screen_blend(img1, img2, data_format=data_format)
    img1 = backend.ops.convert_to_tensor(img1)
    img2 = backend.ops.convert_to_tensor(img2)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(img1.dtype, img2.dtype))
    img1 = backend.ops.cast(img1, dtype)
    img2 = backend.ops.cast(img2, dtype)
    one = backend.ops.cast(1.0, dtype)
    return backend.ops.numpy.subtract(
        one,
        backend.ops.numpy.multiply(backend.ops.numpy.subtract(one, img1), backend.ops.numpy.subtract(one, img2)),
    )''',
    ),
    dict(
        name="image_multiply_blend", module="numpy", signature='img1, img2, data_format="channels_last"', arity=2, domain="unit",
        differentiable=True, float_output=True,
        docstring="Multiply blend mode `img1 * img2` for `[0, 1]` images.\n\n"
                  "Arguments:\n    img1: First image tensor.\n    img2: Second image tensor.\n    data_format: `channels_last` or `channels_first`.\n\nReturns:\n    Blended tensor.",
        ref="(x.astype(np.result_type(x, y, np.float32)) * y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(img1, img2) promoted to float.\n"
             "- Composition: multiply(img1, img2).",
        code='''def _image_multiply_blend(img1, img2, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "image_multiply_blend"):
        return backend.ops.numpy.image_multiply_blend(img1, img2, data_format=data_format)
    img1 = backend.ops.convert_to_tensor(img1)
    img2 = backend.ops.convert_to_tensor(img2)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(img1.dtype, img2.dtype))
    img1 = backend.ops.cast(img1, dtype)
    img2 = backend.ops.cast(img2, dtype)
    return backend.ops.numpy.multiply(img1, img2)''',
    ),
    dict(
        name="image_difference_blend", module="numpy", signature='img1, img2, data_format="channels_last"', arity=2, domain="unit",
        differentiable=True, float_output=True,
        docstring="Difference blend mode `|img1 - img2|` for `[0, 1]` images.\n\n"
                  "Arguments:\n    img1: First image tensor.\n    img2: Second image tensor.\n    data_format: `channels_last` or `channels_first`.\n\nReturns:\n    Absolute difference image.",
        ref="np.abs(x.astype(np.result_type(x, y, np.float32)) - y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(img1, img2) promoted to float.\n"
             "- Composition: abs(subtract(img1, img2)).",
        code='''def _image_difference_blend(img1, img2, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "image_difference_blend"):
        return backend.ops.numpy.image_difference_blend(img1, img2, data_format=data_format)
    img1 = backend.ops.convert_to_tensor(img1)
    img2 = backend.ops.convert_to_tensor(img2)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(img1.dtype, img2.dtype))
    img1 = backend.ops.cast(img1, dtype)
    img2 = backend.ops.cast(img2, dtype)
    return backend.ops.numpy.abs(backend.ops.numpy.subtract(img1, img2))''',
    ),
    dict(
        name="image_exclusion_blend", module="numpy", signature='img1, img2, data_format="channels_last"', arity=2, domain="unit",
        differentiable=True, float_output=True,
        docstring="Exclusion blend mode `img1 + img2 - 2 * img1 * img2` for `[0, 1]` images.\n\n"
                  "Arguments:\n    img1: First image tensor.\n    img2: Second image tensor.\n    data_format: `channels_last` or `channels_first`.\n\nReturns:\n    Exclusion-blended tensor.",
        ref="(x.astype(np.result_type(x, y, np.float32)) + y.astype(np.result_type(x, y, np.float32)) - 2.0 * x.astype(np.result_type(x, y, np.float32)) * y.astype(np.result_type(x, y, np.float32))).astype(np.result_type(x, y, np.float32))",
        spec="- Dtype: result_type(img1, img2) promoted to float.\n"
             "- Composition: img1 + img2 - 2 * img1 * img2.",
        code='''def _image_exclusion_blend(img1, img2, data_format="channels_last"):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "image_exclusion_blend"):
        return backend.ops.numpy.image_exclusion_blend(img1, img2, data_format=data_format)
    img1 = backend.ops.convert_to_tensor(img1)
    img2 = backend.ops.convert_to_tensor(img2)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(img1.dtype, img2.dtype))
    img1 = backend.ops.cast(img1, dtype)
    img2 = backend.ops.cast(img2, dtype)
    return backend.ops.numpy.subtract(
        backend.ops.numpy.add(img1, img2),
        backend.ops.numpy.multiply(backend.ops.cast(2.0, dtype), backend.ops.numpy.multiply(img1, img2)),
    )''',
    ),
    dict(
        name="axis_running_ratio_pos", module="numpy", signature="x, axis=-1", arity=1, domain="positive",
        differentiable=True, float_output=True,
        docstring="Fraction of cumulative sum `cumsum(x, axis) / sum(x, axis, keepdims=True)` for positive `x`.\n\n"
                  "Arguments:\n    x: Positive tensor.\n    axis: Axis to accumulate.\n\nReturns:\n    Empirical CDF tensor in (0, 1].",
        ref="(np.cumsum(x.astype(np.result_type(x, np.float32)), axis=-1) / np.sum(x.astype(np.result_type(x, np.float32)), axis=-1, keepdims=True)).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Composition: cumsum(x, axis) / sum(x, axis, keepdims=True).",
        code='''def _axis_running_ratio_pos(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "axis_running_ratio_pos"):
        return backend.ops.numpy.axis_running_ratio_pos(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.divide(
        backend.ops.numpy.cumsum(x, axis=axis),
        backend.ops.numpy.sum(x, axis=axis, keepdims=True),
    )''',
    ),
    dict(
        name="axis_detrend_linear_endpoints", module="numpy", signature="x, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Subtract the linear ramp connecting the first and last endpoints along `axis`.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to detrend.\n\nReturns:\n    Endpoint-detrended tensor (0 at both endpoints).",
        ref="(lambda a: a - (a[..., :1] + (a[..., -1:] - a[..., :1]) * (np.arange(a.shape[-1], dtype=a.dtype) / max(a.shape[-1] - 1, 1))))(x.astype(np.result_type(x, np.float32))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Shapes: moves `axis` to -1, builds unit ramp via arange(n) / max(n - 1, 1), subtracts endpoint ramp, moves back.",
        code='''def _axis_detrend_linear_endpoints(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "axis_detrend_linear_endpoints"):
        return backend.ops.numpy.axis_detrend_linear_endpoints(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    ax = canonicalize_axis(axis, len(x.shape))
    y = backend.ops.numpy.moveaxis(x, ax, -1)
    n = backend.ops.shape(y)[-1]
    denom = backend.ops.numpy.maximum(backend.ops.cast(n - 1, dtype), backend.ops.cast(1.0, dtype))
    t = backend.ops.numpy.divide(backend.ops.numpy.arange(n, dtype=dtype), denom)
    first = y[..., :1]
    last = y[..., -1:]
    ramp = backend.ops.numpy.add(first, backend.ops.numpy.multiply(backend.ops.numpy.subtract(last, first), t))
    return backend.ops.numpy.moveaxis(backend.ops.numpy.subtract(y, ramp), -1, ax)''',
    ),
    dict(
        name="axis_cumulative_energy_frac", module="numpy", signature="x, axis=-1", arity=1, domain="any",
        differentiable=True, float_output=True,
        docstring="Cumulative energy fraction `cumsum(x**2, axis) / sum(x**2, axis, keepdims=True)`, returning `0` on zero slices.\n\n"
                  "Arguments:\n    x: Input tensor.\n    axis: Axis to accumulate.\n\nReturns:\n    Cumulative energy tensor in [0, 1].",
        ref="(lambda e: (lambda s: np.where(s == 0, 0.0, np.cumsum(e, axis=-1) / np.where(s == 0, 1.0, s)))(np.sum(e, axis=-1, keepdims=True)))(np.square(x.astype(np.result_type(x, np.float32)))).astype(np.result_type(x, np.float32))",
        spec="- Dtype: promote_to_float_dtype(x).\n"
             "- Autodiff: double where masks zero total energy to 1 before dividing, returning 0 on zero slices.",
        code='''def _axis_cumulative_energy_frac(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "axis_cumulative_energy_frac"):
        return backend.ops.numpy.axis_cumulative_energy_frac(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    e = backend.ops.numpy.square(x)
    tot = backend.ops.numpy.sum(e, axis=axis, keepdims=True)
    is_zero = backend.ops.numpy.equal(tot, backend.ops.cast(0.0, dtype))
    safe_tot = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(tot), tot)
    out = backend.ops.numpy.divide(backend.ops.numpy.cumsum(e, axis=axis), safe_tot)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(out), out)''',
        naive_code='''def _axis_cumulative_energy_frac(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "axis_cumulative_energy_frac"):
        return backend.ops.numpy.axis_cumulative_energy_frac(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    e = backend.ops.numpy.square(x)
    tot = backend.ops.numpy.sum(e, axis=axis, keepdims=True)
    return backend.ops.numpy.where(backend.ops.numpy.equal(tot, backend.ops.cast(0.0, dtype)), backend.ops.numpy.zeros_like(e), backend.ops.numpy.divide(backend.ops.numpy.cumsum(e, axis=axis), tot))''',
    ),
]
