"""Template-generated synthetic tasks (catalog for synth_build.py).

Builds deterministic, verifiable compositions of building blocks, each written
in Keras backend-agnostic style. Families:
  affine      a * u(b * x) + c
  compose     u1(u2(x))
  product     u1(x) * u2(x)
  binary      u1(x) + c * u2(y)        (arity 2, broadcasting)
  ratio       u(k * x) / x with its limit at 0   (double-where; naive_code)
  reduce      mean|sum|max|min of u(x) along axis=-1
  normalize   u(x) / sum(u(x), -1), uniform 1/n where the sum is 0  (double-where; naive_code)
  piecewise   where(x > t, u1(x), u2(x))
Names avoid every eval op / near-duplicate (sin-ratio = sinc, log-sum-exp,
max-min range, 1/sqrt are excluded by construction) and existing keras.ops names.

  python synth_build.py --catalog synth_templates --out ../data/synth_rows_templates.jsonl
"""
import itertools
import random

# name: (keras expr on {v}, numpy expr on {v}, safe on all of R incl. +/-inf?)
U = {
    "sin": ("backend.ops.numpy.sin({v})", "np.sin({v})"),
    "cos": ("backend.ops.numpy.cos({v})", "np.cos({v})"),
    "tanh": ("backend.ops.numpy.tanh({v})", "np.tanh({v})"),
    "arctan": ("backend.ops.numpy.arctan({v})", "np.arctan({v})"),
    "square": ("backend.ops.numpy.square({v})", "np.square({v})"),
    "abs": ("backend.ops.numpy.abs({v})", "np.abs({v})"),
    "sigmoid": ("backend.ops.nn.sigmoid({v})", "sp.special.expit({v})"),
    "softplus": ("backend.ops.nn.softplus({v})", "np.logaddexp(0.0, {v})"),
    "erf": ("backend.ops.math.erf({v})", "sp.special.erf({v})"),
    "log1p_abs": ("backend.ops.numpy.log1p(backend.ops.numpy.abs({v}))", "np.log1p(np.abs({v}))"),
    "expm1_neg_abs": ("backend.ops.numpy.expm1(backend.ops.numpy.negative(backend.ops.numpy.abs({v})))",
                      "np.expm1(-np.abs({v}))"),
    "gauss": ("backend.ops.numpy.exp(backend.ops.numpy.negative(backend.ops.numpy.square({v})))",
              "np.exp(-np.square({v}))"),
}
WORDS = {
    "sin": "sine", "cos": "cosine", "tanh": "hyperbolic tangent", "arctan": "arctangent",
    "square": "square", "abs": "absolute value", "sigmoid": "logistic sigmoid", "softplus": "softplus",
    "erf": "error function", "log1p_abs": "`log(1 + |v|)`", "expm1_neg_abs": "`exp(-|v|) - 1`",
    "gauss": "Gaussian bump `exp(-v**2)`",
}
# u(k x)/x limits at 0 (u(0) = 0): k * u'(0). sin excluded (sinc family is an eval op).
RATIO = {"tanh": 1.0, "arctan": 1.0, "erf": 1.1283791670955126, "log1p_abs": None}
POSITIVE = ["square", "abs", "softplus", "sigmoid", "gauss"]
PREAMBLE = ('    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "{name}"):\n'
            '        return backend.ops.numpy.{name}({call})\n')
UNARY_HEAD = ("    x = backend.ops.convert_to_tensor(x)\n"
              "    dtype = dtypes.promote_to_float_dtype(x.dtype)\n"
              "    x = backend.ops.cast(x, dtype)\n")
BINARY_HEAD = ("    x = backend.ops.convert_to_tensor(x)\n"
               "    y = backend.ops.convert_to_tensor(y)\n"
               "    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, y.dtype))\n"
               "    x = backend.ops.cast(x, dtype)\n"
               "    y = backend.ops.cast(y, dtype)\n")
FLOAT_SPEC = "- Dtype: `dtypes.promote_to_float_dtype` so ints -> floatx; float16/bfloat16/float64 kept."
BIN_SPEC = "- Dtype: `dtypes.result_type(x, y)` promoted to float; inputs broadcast."


def k(u, v):
    return U[u][0].format(v=v)


def n(u, v):
    return U[u][1].format(v=v)


def fmt(c):
    return repr(float(c))


def doc(body, args=("x",), returns="Output tensor."):
    a = "\n".join(f"    {x}: Input tensor." for x in args)
    return f"{body}\n\nArguments:\n{a}\n\nReturns:\n    {returns}"


def task(name, sig, docstring, ref, code_body, spec, arity=1, domain="any", diff=True, naive=None,
         call="x"):
    pre = PREAMBLE.format(name=name, call=call)
    head = UNARY_HEAD if arity == 1 else BINARY_HEAD
    t = dict(name=name, module="numpy", signature=sig, docstring=docstring, ref=ref, arity=arity,
             domain=domain, differentiable=diff, float_output=True,
             code=f"def _{name}({sig}):\n{pre}{head}{code_body}", spec=spec)
    if naive:
        t["naive_code"] = f"def _{name}({sig}):\n{pre}{head}{naive}"
    return t


def build(seed=0, caps=None):
    caps = caps or dict(affine=24, compose=30, product=18, binary=18, ratio=8, reduce=24, normalize=5, piecewise=14)
    rng = random.Random(seed)
    names = list(U)
    fams = {f: [] for f in caps}

    for u in names:  # affine
        for a, b, c in [(2.0, 0.5, 1.0), (-1.5, 2.0, 0.25)]:
            nm = f"affine_{u}_{len(fams['affine'])}"
            fams["affine"].append(task(
                nm, "x", doc(f"Compute `{a} * {u}({b} * x) + {c}` elementwise, where {u} is the {WORDS[u]}."),
                f"{fmt(a)} * {n(u, f'{fmt(b)} * x')} + {fmt(c)}",
                f"    return backend.ops.numpy.add(backend.ops.numpy.multiply({fmt(a)}, "
                f"{k(u, f'backend.ops.numpy.multiply(x, {fmt(b)})')}), {fmt(c)})",
                f"{FLOAT_SPEC}\n- Elementwise: python-float constants stay weakly typed, so the dtype is kept."))

    for u1, u2 in itertools.permutations(names, 2):  # compose
        nm = f"{u1}_of_{u2}"
        fams["compose"].append(task(
            nm, "x", doc(f"Compute `{u1}({u2}(x))` elementwise: the {WORDS[u1]} of the {WORDS[u2]} of `x`."),
            n(u1, n(u2, "x")), f"    return {k(u1, k(u2, 'x'))}",
            f"{FLOAT_SPEC}\n- Elementwise composition of two backend ops; no singular points."))

    for u1, u2 in itertools.combinations(names, 2):  # product
        nm = f"{u1}_times_{u2}"
        fams["product"].append(task(
            nm, "x", doc(f"Compute `{u1}(x) * {u2}(x)` elementwise."),
            f"{n(u1, 'x')} * {n(u2, 'x')}",
            f"    return backend.ops.numpy.multiply({k(u1, 'x')}, {k(u2, 'x')})",
            f"{FLOAT_SPEC}\n- Elementwise product of two backend ops; no singular points."))

    for u1, u2 in itertools.permutations(names, 2):  # binary
        c = rng.choice([0.5, 2.0, -1.0, 3.0])
        nm = f"{u1}_x_plus_{u2}_y"
        fams["binary"].append(task(
            nm, "x, y", doc(f"Compute `{u1}(x) + {c} * {u2}(y)` elementwise with broadcasting.", ("x", "y")),
            f"{n(u1, 'x')} + {fmt(c)} * {n(u2, 'y')}",
            f"    return backend.ops.numpy.add({k(u1, 'x')}, backend.ops.numpy.multiply({fmt(c)}, {k(u2, 'y')}))",
            f"{BIN_SPEC}\n- Elementwise; no singular points.", arity=2, call="x, y"))

    for u, lim in RATIO.items():  # ratio with double where
        for scale in (1.0, 2.0):
            if u == "log1p_abs":
                continue  # |x| is not differentiable at 0; limit is +/-1 one-sided
            limit = scale * lim
            nm = f"{u}_ratio_{int(scale)}"
            body = ("    is_zero = backend.ops.numpy.equal(x, 0)\n"
                    "    safe_x = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(x), x)\n"
                    f"    out = backend.ops.numpy.divide({k(u, f'backend.ops.numpy.multiply(safe_x, {fmt(scale)})')}, safe_x)\n"
                    f"    return backend.ops.numpy.where(is_zero, backend.ops.numpy.full_like(out, {fmt(limit)}), out)")
            naive = (f"    out = backend.ops.numpy.divide({k(u, f'backend.ops.numpy.multiply(x, {fmt(scale)})')}, x)\n"
                     f"    return backend.ops.numpy.where(backend.ops.numpy.equal(x, 0), "
                     f"backend.ops.numpy.full_like(out, {fmt(limit)}), out)")
            ref = (f"np.where(x == 0, {fmt(limit)}, {n(u, f'{fmt(scale)} * np.where(x == 0, 1.0, x)')} "
                   f"/ np.where(x == 0, 1.0, x))")
            fams["ratio"].append(task(
                nm, "x", doc(f"Compute `{u}({scale} * x) / x`, taking its limit `{limit:.6g}` at `x == 0`."),
                ref, body,
                f"{FLOAT_SPEC}\n- Autodiff: double `where` with a safe denominator of 1 at `x == 0`, so 0/0 "
                "never reaches the gradient.", naive=naive))

    reducers = {"mean": "np.mean", "sum": "np.sum", "max": "np.max", "min": "np.min"}
    for u in names:  # reduce
        for r in rng.sample(list(reducers), 2):
            nm = f"{r}_{u}_last_axis"
            fams["reduce"].append(task(
                nm, "x, axis=-1, keepdims=False",
                doc(f"Reduce `{u}(x)` with `{r}` along `axis` (default: the last axis).\n\n"
                    "`axis` selects the reduced axis; `keepdims` keeps it with size 1."),
                f"{reducers[r]}({n(u, 'x')}, axis=-1)",
                f"    return backend.ops.numpy.{r}({k(u, 'x')}, axis=axis, keepdims=keepdims)",
                f"{FLOAT_SPEC}\n- Axis: passed straight to `backend.ops.numpy.{r}`; static shapes only.",
                call="x, axis=axis, keepdims=keepdims"))

    for u in POSITIVE:  # normalize with uniform fallback
        nm = f"{u}_share_last_axis"
        guard = u in ("square", "abs")
        body = (f"    w = {k(u, 'x')}\n"
                "    total = backend.ops.numpy.sum(w, axis=-1, keepdims=True)\n"
                "    is_zero = backend.ops.numpy.equal(total, 0)\n"
                "    safe_total = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(total), total)\n"
                "    share = backend.ops.numpy.divide(w, safe_total)\n"
                "    uniform = backend.ops.numpy.divide(backend.ops.numpy.ones_like(w), "
                "backend.ops.cast(backend.ops.shape(x)[-1], w.dtype))\n"
                "    return backend.ops.numpy.where(is_zero, uniform, share)")
        naive = (f"    w = {k(u, 'x')}\n"
                 "    total = backend.ops.numpy.sum(w, axis=-1, keepdims=True)\n"
                 "    share = backend.ops.numpy.divide(w, total)\n"
                 "    uniform = backend.ops.numpy.divide(backend.ops.numpy.ones_like(w), "
                 "backend.ops.cast(backend.ops.shape(x)[-1], w.dtype))\n"
                 "    return backend.ops.numpy.where(backend.ops.numpy.equal(total, 0), uniform, share)") if guard else None
        ref = (f"np.where(np.sum({n(u, 'x')}, -1, keepdims=True) == 0, 1.0 / x.shape[-1], "
               f"{n(u, 'x')} / np.where(np.sum({n(u, 'x')}, -1, keepdims=True) == 0, 1.0, "
               f"np.sum({n(u, 'x')}, -1, keepdims=True)))")
        fams["normalize"].append(task(
            nm, "x", doc(f"Share of `{u}(x)` along the last axis: `{u}(x) / sum({u}(x), -1)`; "
                         "rows whose sum is 0 get the uniform value `1 / n`."),
            ref, body,
            f"{FLOAT_SPEC}\n- Shapes: `backend.ops.shape(x)[-1]` for n, keepdims sum for broadcasting.\n"
            "- Autodiff: double `where` with a safe total of 1 for all-zero rows.", naive=naive))

    for u1, u2 in itertools.permutations(names, 2):  # piecewise
        t0 = rng.choice([0.0, 0.5, -1.0])
        nm = f"{u1}_above_{u2}_below"
        fams["piecewise"].append(task(
            nm, "x", doc(f"Piecewise: `{u1}(x)` where `x > {t0}`, otherwise `{u2}(x)`."),
            f"np.where(x > {fmt(t0)}, {n(u1, 'x')}, {n(u2, 'x')})",
            f"    return backend.ops.numpy.where(backend.ops.numpy.greater(x, {fmt(t0)}), {k(u1, 'x')}, {k(u2, 'x')})",
            f"{FLOAT_SPEC}\n- Both branches are finite everywhere, so a single `where` is safe for gradients."))

    out = []
    for f, items in fams.items():
        rng.shuffle(items)
        out.extend(items[: caps[f]])
    return out


TASKS = build()
