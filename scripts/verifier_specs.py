"""Input specs for the verified@8 verifier (SELECTION_PROTOCOL_ADDENDUM_2.md, section 5).

One entry per real Keras op in data/tasks_eval_v2.jsonl (53 ops). Each spec was written from the
op's public signature and docstring only (the text the model sees in its prompt). Keras's unit
tests were not opened or used to write these inputs. The reference for every case is the
backend's own native op (see op_verifier.py), never a hand-written expected value.

A spec is a function of a seeded input factory `r` that returns a dict:
  cases        [(label, args, kwargs)]  forward parity (Gate 2) and JIT (Gate 5, first jittable case)
  dtype_cases  [(label, args, kwargs)]  output dtype parity with the native op (Gate 4)
  grad_cases   [(label, args, kwargs)]  jax autodiff: non-finite grad where the native's is finite (Gate 3)
  grad_argnums tuple of positional arg indices to differentiate (default: all array args)
  jit          bool, default True (False for ops whose output shape depends on argument values)
  compare      "allclose" (default) or "shape_dtype" (values are undefined, e.g. empty_like)
  rtol, atol   forward tolerances (defaults 1e-4 / 1e-5)

Calibration (on the 17 merged Keras helpers only, before any sample was generated):
  - geomspace/logspace: an integer `dtype=` request was dropped from the dtype cases. The merged
    geomspace helper deliberately returns a float dtype there (`result_type(dtype, float)`) while
    the native ops return the integer dtype, so the contract for that request is not settled.
  - histogram counts: native dtypes differ by backend; op_verifier.finalize skips any dtype the
    backends' native ops disagree on (a general rule, not op-specific).
NumPy arrays in args/kwargs become backend tensors; Python scalars, tuples and strings are passed
as they are; lists of arrays become lists of tensors.
"""
import zlib

import numpy as np

FLOAT_INT = ("float16", "float32", "int32", "int64")
PAIRS = (("float32", "float32"), ("float16", "float16"), ("int32", "int32"), ("int64", "int64"),
         ("float16", "float32"), ("int32", "float32"))
INT_PAIRS = (("int32", "int32"), ("int64", "int64"), ("int8", "int8"), ("int32", "int64"))
# bfloat16 is added on the jax backend by the runner for ops whose dtype cases are float-capable.


class R:
    """Seeded input factory (one per op, seeded from the op name, so inputs are reproducible)."""

    def __init__(self, op):
        self.g = np.random.default_rng(zlib.crc32(op.encode()))

    def u(self, shape, lo=-3.0, hi=3.0, dt="float32"):
        return self.g.uniform(lo, hi, size=shape).astype(dt)

    def i(self, shape, lo=-5, hi=6, dt="int32"):
        return self.g.integers(lo, hi, size=shape).astype(dt)

    def typed(self, shape, dt, lo=-3.0, hi=3.0):
        if np.issubdtype(np.dtype(dt), np.integer):
            lo_i = 0 if np.issubdtype(np.dtype(dt), np.unsignedinteger) else int(np.floor(lo))
            return self.g.integers(lo_i, int(np.ceil(hi)) + 1, size=shape).astype(dt)
        if dt == "bool":
            return self.g.integers(0, 2, size=shape).astype(bool)
        return self.g.uniform(lo, hi, size=shape).astype(dt)


def arr(vals, dt="float32"):
    return np.array(vals, dtype=dt)


SPECIAL = [0.0, -0.0, 1.0, -1.0, 10.0, -10.0, np.nan, np.inf, -np.inf]


# --------------------------------------------------------------------------- shared shapes
def unary(lo=-3.0, hi=3.0, boundary=(), special=False, grad=True, dtypes=FLOAT_INT, dt_lo=None, dt_hi=None):
    """Elementwise one-input op on a domain [lo, hi]; `boundary` are domain-edge points."""
    def spec(r):
        cases = [("random_2d", (r.u((4, 3), lo, hi),), {}),
                 ("random_3d", (r.u((2, 3, 2), lo, hi),), {}),
                 ("scalar", (r.u((), lo, hi),), {})]
        if boundary:
            cases.append(("boundary", (arr(list(boundary)),), {}))
        if special:
            cases.append(("special", (arr(SPECIAL),), {}))
        a, b = (dt_lo if dt_lo is not None else lo), (dt_hi if dt_hi is not None else hi)
        out = dict(cases=cases,
                   dtype_cases=[(dt, (r.typed((3, 3), dt, a, b),), {}) for dt in dtypes])
        if grad:
            g = [("random", (r.u((5,), lo, hi),), {})]
            if boundary:
                g.append(("boundary", (arr(list(boundary)),), {}))
            out["grad_cases"] = g
        return out
    return spec


def binary(lo=-3.0, hi=3.0, boundary=None, special=False, grad=True, pairs=PAIRS, ints=False):
    """Elementwise two-input op with broadcasting."""
    def spec(r):
        mk = (lambda s: r.i(s, -12, 13)) if ints else (lambda s: r.u(s, lo, hi))
        cases = [("same_shape", (mk((4, 3)), mk((4, 3))), {}),
                 ("broadcast", (mk((2, 4, 3)), mk((3,))), {}),
                 ("scalar_tensor", (mk(()), mk((4,))), {})]
        if boundary is not None:
            cases.append(("boundary", boundary, {}))
        if special:
            s = arr(SPECIAL)
            cases.append(("special", (s, s[::-1].copy()), {}))
        out = dict(cases=cases,
                   dtype_cases=[(f"{a}+{b}", (r.typed((3, 3), a, lo, hi), r.typed((3, 3), b, lo, hi)), {})
                                for a, b in pairs])
        if grad:
            g = [("random", (r.u((5,), lo, hi), r.u((5,), lo, hi)), {})]
            if boundary is not None:
                g.append(("boundary", boundary, {}))
            out["grad_cases"] = g
        return out
    return spec


def window(extra=()):
    """Window functions: `x` is the window length (an integer)."""
    def spec(r):
        cases = [(f"M={m}", (m,) + tuple(extra), {}) for m in (1, 2, 5, 8)]
        return dict(cases=cases, dtype_cases=[("M=6", (6,) + tuple(extra), {})], jit=False)
    return spec


# --------------------------------------------------------------------------- per-op specs
def _logsumexp(r):
    x = r.u((4, 3), -4, 4)
    big = arr([[1000.0, 1000.0, -1000.0], [-1000.0, -1000.0, -999.0]])  # stability: exp would overflow
    return dict(cases=[("all", (x,), {}), ("axis0", (x,), {"axis": 0}),
                       ("axis-1_keepdims", (x,), {"axis": -1, "keepdims": True}),
                       ("axes_tuple", (r.u((2, 3, 4)),), {"axis": (0, 2)}),
                       ("large_magnitude", (big,), {"axis": 1})],
                dtype_cases=[(dt, (r.typed((3, 3), dt),), {"axis": 0}) for dt in FLOAT_INT],
                grad_cases=[("random", (r.u((5,)),), {}), ("large_magnitude", (big,), {"axis": 1})])


def _ptp(r):
    x = r.u((4, 3))
    return dict(cases=[("all", (x,), {}), ("axis0", (x,), {"axis": 0}),
                       ("axis1_keepdims", (x,), {"axis": 1, "keepdims": True}),
                       ("axes_tuple", (r.u((2, 3, 4)),), {"axis": (0, 2)}),
                       ("int", (r.i((3, 4)),), {"axis": 0})],
                dtype_cases=[(dt, (r.typed((3, 3), dt),), {"axis": 1}) for dt in FLOAT_INT],
                grad_cases=[("random", (r.u((6,)),), {})])


def _count_nonzero(r):
    x = r.i((4, 5), -2, 3).astype("float32")
    return dict(cases=[("all", (x,), {}), ("axis0", (x,), {"axis": 0}), ("axis1", (x,), {"axis": 1}),
                       ("axes_tuple", (r.i((2, 3, 4), -1, 2).astype("float32"),), {"axis": (0, 2)}),
                       ("all_zero", (np.zeros((3, 2), "float32"),), {})],
                dtype_cases=[(dt, (r.typed((3, 3), dt, -1, 1),), {"axis": 0})
                             for dt in ("float16", "float32", "int32", "int64", "bool")])


def _trace(r):
    return dict(cases=[("2d", (r.u((3, 4)),), {}), ("offset+1", (r.u((3, 4)),), {"offset": 1}),
                       ("offset-1", (r.u((4, 3)),), {"offset": -1}),
                       ("3d_axes", (r.u((2, 3, 4)),), {"axis1": 1, "axis2": 2}),
                       ("3d_neg_axes", (r.u((3, 2, 3)),), {"axis1": 0, "axis2": -1, "offset": 1})],
                dtype_cases=[(dt, (r.typed((3, 3), dt),), {}) for dt in FLOAT_INT + ("bool",)],
                grad_cases=[("random", (r.u((3, 3)),), {})])


def _trapezoid(r):
    y = r.u((4, 5))
    xs = np.sort(r.u((5,), 0, 4))
    return dict(cases=[("default", (y,), {}), ("dx", (y,), {"dx": 0.5}), ("x_points", (y,), {"x": xs}),
                       ("axis0", (y,), {"axis": 0}), ("1d", (r.u((6,)),), {})],
                dtype_cases=[(dt, (r.typed((3, 4), dt),), {}) for dt in FLOAT_INT],
                grad_cases=[("random", (r.u((3, 4)),), {})], grad_argnums=(0,))


def _tri(r):
    cases = [("N", (3,), {}), ("NM", (3, 4), {}), ("k+1", (4, 3), {"k": 1}), ("k-1", (3,), {"k": -1}),
             ("dtype_int", (3,), {"dtype": "int32"})]
    return dict(cases=cases, dtype_cases=[(str(d), (3,), {"dtype": d}) for d in (None, "int32", "float16", "bool")],
                jit=False)


def _tril_triu(r):
    return dict(cases=[("square", (r.u((4, 4)),), {}), ("wide_k1", (r.u((3, 5)),), {"k": 1}),
                       ("tall_k-1", (r.u((5, 3)),), {"k": -1}), ("batched", (r.u((2, 3, 4)),), {"k": 0})],
                dtype_cases=[(dt, (r.typed((3, 3), dt),), {}) for dt in FLOAT_INT + ("bool",)],
                grad_cases=[("random", (r.u((3, 3)),), {})])


def _vander(r):
    return dict(cases=[("default", (r.u((4,)),), {}), ("N3", (r.u((4,)),), {"N": 3}),
                       ("increasing", (r.u((5,)),), {"increasing": True}),
                       ("int", (r.i((4,), -3, 4),), {}), ("with_zero", (arr([0.0, 1.0, -2.0]),), {})],
                dtype_cases=[(dt, (r.typed((4,), dt, -2, 2),), {}) for dt in FLOAT_INT],
                grad_cases=[("random", (r.u((4,)),), {}), ("with_zero", (arr([0.0, 1.0, -2.0]),), {})])


def _vdot(r):
    return dict(cases=[("1d", (r.u((5,)), r.u((5,))), {}), ("2d_flattened", (r.u((2, 3)), r.u((2, 3))), {})],
                dtype_cases=[(f"{a}+{b}", (r.typed((4,), a), r.typed((4,), b)), {}) for a, b in PAIRS],
                grad_cases=[("random", (r.u((4,)), r.u((4,))), {})])


def _inner(r):
    return dict(cases=[("1d", (r.u((3,)), r.u((3,))), {}), ("2d", (r.u((2, 3)), r.u((4, 3))), {}),
                       ("3d_2d", (r.u((2, 2, 3)), r.u((4, 3))), {}), ("1d_2d", (r.u((3,)), r.u((4, 3))), {})],
                dtype_cases=[(f"{a}+{b}", (r.typed((2, 3), a), r.typed((2, 3), b)), {}) for a, b in PAIRS],
                grad_cases=[("random", (r.u((2, 3)), r.u((4, 3))), {})])


def _tensordot(r):
    return dict(cases=[("axes2", (r.u((2, 3, 4)), r.u((3, 4, 5))), {}),
                       ("axes1", (r.u((2, 3)), r.u((3, 4))), {"axes": 1}),
                       ("axes_lists", (r.u((3, 4, 2)), r.u((4, 3, 5))), {"axes": ([0, 1], [1, 0])}),
                       ("axes0_outer", (r.u((2,)), r.u((3,))), {"axes": 0})],
                dtype_cases=[(f"{a}+{b}", (r.typed((2, 3), a), r.typed((3, 2), b)), {"axes": 1}) for a, b in PAIRS],
                grad_cases=[("random", (r.u((2, 3)), r.u((3, 4))), {"axes": 1})])


def _cross(r):
    return dict(cases=[("3x3_batched", (r.u((4, 3)), r.u((4, 3))), {}), ("3x3_vector", (r.u((3,)), r.u((3,))), {}),
                       ("2x3", (r.u((4, 2)), r.u((4, 3))), {}), ("2x2_zcomp", (r.u((5, 2)), r.u((5, 2))), {}),
                       ("axis0", (r.u((3, 5)), r.u((3, 5))), {"axis": 0}),
                       ("axisa_axisb", (r.u((3, 4)), r.u((4, 3))), {"axisa": 0, "axisb": -1}),
                       ("axisc", (r.u((4, 3)), r.u((4, 3))), {"axisc": 0})],
                dtype_cases=[(f"{a}+{b}", (r.typed((2, 3), a), r.typed((2, 3), b)), {}) for a, b in PAIRS],
                grad_cases=[("random", (r.u((4, 3)), r.u((4, 3))), {})])


def _cdist(r):
    pts = r.u((3, 2))
    return dict(cases=[("2d", (r.u((4, 3)), r.u((5, 3))), {}), ("batched", (r.u((2, 4, 3)), r.u((2, 5, 3))), {}),
                       ("identical_points", (pts, pts.copy()), {})],
                dtype_cases=[(f"{a}+{b}", (r.typed((2, 3), a), r.typed((4, 3), b)), {}) for a, b in PAIRS],
                grad_cases=[("random", (r.u((4, 3)), r.u((5, 3))), {}),
                            ("identical_points", (pts, pts.copy()), {})])


def _digitize(r):
    bins = arr([-1.0, 0.0, 0.5, 2.0])
    return dict(cases=[("1d", (r.u((8,), -2, 3), bins), {}), ("2d", (r.u((3, 4), -2, 3), bins), {}),
                       ("on_edges", (arr([-1.0, 0.0, 0.5, 2.0, 2.5, -3.0]), bins), {}),
                       ("int_x", (r.i((6,), -2, 4), arr([-1, 0, 2], "int32")), {})],
                dtype_cases=[(dt, (r.typed((5,), dt, -2, 3), bins), {}) for dt in FLOAT_INT])


def _unravel_index(r):
    return dict(cases=[("2d_shape", (arr([0, 5, 11, 7], "int32"), (3, 4)), {}),
                       ("3d_shape", (arr([0, 23, 13, 6], "int32"), (2, 3, 4)), {}),
                       ("2d_indices", (arr([[1, 2], [3, 4]], "int32"), (2, 3)), {})],
                dtype_cases=[(dt, (arr([0, 5, 7], dt), (3, 4)), {}) for dt in ("int32", "int64")])


def _histogram(r):
    x = r.u((20,), -1, 2)
    return dict(cases=[("default_bins", (x,), {}), ("bins5", (x,), {"bins": 5}),
                       ("range", (x,), {"bins": 4, "range": (-0.5, 1.5)}),
                       ("constant_input", (np.full((6,), 2.0, "float32"),), {"bins": 4}),  # min == max
                       ("int_input", (r.i((12,), -2, 3),), {"bins": 5})],
                dtype_cases=[(dt, (r.typed((12,), dt, -2, 2),), {"bins": 4}) for dt in FLOAT_INT],
                jit=False)


def _corrcoef(r):
    return dict(cases=[("3x8", (r.u((3, 8)),), {}), ("4x10", (r.u((4, 10)),), {})],
                dtype_cases=[(dt, (r.typed((3, 6), dt),), {}) for dt in FLOAT_INT],
                grad_cases=[("random", (r.u((3, 6)),), {})], rtol=1e-3, atol=1e-4)


def _correlate(r):
    a, b = r.u((5,)), r.u((3,))
    return dict(cases=[("valid", (a, b), {}), ("same", (a, b), {"mode": "same"}), ("full", (a, b), {"mode": "full"}),
                       ("valid_short_first", (r.u((3,)), r.u((6,))), {}),
                       ("full_short_first", (r.u((2,)), r.u((4,))), {"mode": "full"})],
                dtype_cases=[(f"{x}+{y}", (r.typed((5,), x), r.typed((3,), y)), {}) for x, y in PAIRS],
                grad_cases=[("random", (r.u((5,)), r.u((3,))), {"mode": "full"})])


def _dstack(r):
    return dict(cases=[("2d", ([r.u((2, 3)), r.u((2, 3))],), {}), ("1d", ([r.u((3,)), r.u((3,)), r.u((3,))],), {}),
                       ("3d", ([r.u((2, 3, 1)), r.u((2, 3, 2))],), {})],
                dtype_cases=[(f"{a}+{b}", ([r.typed((2, 2), a), r.typed((2, 2), b)],), {}) for a, b in PAIRS],
                grad_cases=[])


def _empty_like(r):
    return dict(cases=[("float", (r.u((3, 4)),), {}), ("int", (r.i((2, 2, 3)),), {}),
                       ("dtype_arg", (r.u((2, 3)),), {"dtype": "int32"})],
                dtype_cases=[(str(d), (r.u((2, 2)),), {"dtype": d}) for d in (None, "int32", "float16", "bool")]
                + [(dt, (r.typed((2, 2), dt),), {}) for dt in FLOAT_INT],
                compare="shape_dtype", jit=False)


def _flip(min_rank):
    def spec(r):
        shapes = [(3, 4), (2, 3, 4)] + ([(5,)] if min_rank == 1 else [])
        return dict(cases=[(f"rank{len(s)}", (r.u(s),), {}) for s in shapes],
                    dtype_cases=[(dt, (r.typed((3, 3), dt),), {}) for dt in FLOAT_INT + ("bool",)],
                    grad_cases=[("random", (r.u((3, 3)),), {})])
    return spec


def _space(kind):
    def spec(r):
        if kind == "geom":
            cases = [("scalar", (1.0, 1000.0), {"num": 4}), ("no_endpoint", (2.0, 32.0), {"num": 5, "endpoint": False}),
                     ("decreasing", (100.0, 1.0), {"num": 3}),
                     ("array_axis0", (arr([1.0, 2.0]), arr([100.0, 200.0])), {"num": 3}),
                     ("array_axis1", (arr([1.0, 2.0]), arr([100.0, 200.0])), {"num": 3, "axis": 1}),
                     ("num1", (3.0, 30.0), {"num": 1})]
            dts = [(str(d), (1.0, 8.0), {"num": 4, "dtype": d}) for d in (None, "float32", "float16")]
        else:
            cases = [("scalar", (0.0, 2.0), {"num": 5}), ("base2", (0.0, 4.0), {"num": 5, "base": 2}),
                     ("no_endpoint", (1.0, 3.0), {"num": 4, "endpoint": False}),
                     ("array_axis0", (arr([0.0, 1.0]), arr([2.0, 3.0])), {"num": 3}),
                     ("array_axis1", (arr([0.0, 1.0]), arr([2.0, 3.0])), {"num": 3, "axis": 1}),
                     ("num1", (1.0, 2.0), {"num": 1})]
            dts = [(str(d), (0.0, 2.0), {"num": 4, "dtype": d}) for d in (None, "float32", "float16")]
        return dict(cases=cases, dtype_cases=dts, jit=False, rtol=1e-4, atol=1e-4)
    return spec


def _ldexp(r):
    return dict(cases=[("same_shape", (r.u((4, 3)), r.i((4, 3), -3, 4)), {}),
                       ("broadcast", (r.u((2, 3)), r.i((3,), -2, 3)), {}),
                       ("zero_x", (arr([0.0, -0.0, 1.5]), arr([5, -5, 0], "int32")), {})],
                dtype_cases=[(f"{a}+{b}", (r.typed((3,), a), r.i((3,), -2, 3, b)), {})
                             for a, b in (("float32", "int32"), ("float16", "int32"), ("float32", "int64"),
                                          ("int32", "int32"), ("int64", "int64"))],
                grad_cases=[("random", (r.u((5,)), r.i((5,), -2, 3)), {})], grad_argnums=(0,))


def _nan_to_num(r):
    s = arr(SPECIAL)
    return dict(cases=[("default", (s,), {}), ("custom", (s,), {"nan": 1.5, "posinf": 100.0, "neginf": -100.0}),
                       ("2d_random", (r.u((3, 4)),), {}), ("int", (r.i((5,)),), {})],
                dtype_cases=[(dt, (r.typed((3, 3), dt),), {}) for dt in FLOAT_INT + ("bool",)],
                grad_cases=[("random", (r.u((5,)),), {})])


def _meshgrid(r):
    a, b, c = r.u((3,)), r.u((4,)), r.u((2,))
    return dict(cases=[("xy", (a, b), {}), ("ij", (a, b), {"indexing": "ij"}), ("three_xy", (a, b, c), {}),
                       ("three_ij", (a, b, c), {"indexing": "ij"}), ("one", (a,), {})],
                dtype_cases=[(f"{x}+{y}", (r.typed((3,), x), r.typed((2,), y)), {}) for x, y in PAIRS],
                grad_cases=[])


def _pinv(r):
    rank_def = np.outer(r.u((4,)), r.u((3,))).astype("float32")
    well = (r.u((3, 3)) + 4 * np.eye(3)).astype("float32")
    return dict(cases=[("square", (well,), {}), ("tall", (r.u((4, 2)),), {}), ("wide", (r.u((2, 4)),), {}),
                       ("batched", (r.u((2, 3, 3)) + 3 * np.eye(3, dtype="float32"),), {}),
                       ("rank_deficient_rcond", (rank_def,), {"rcond": 1e-3})],
                dtype_cases=[(dt, ((r.typed((3, 3), dt, 1, 4) + 4 * np.eye(3)).astype(dt),), {})
                             for dt in ("float32", "int32", "int64")],
                rtol=1e-3, atol=1e-4)


def _lstsq(r):
    return dict(cases=[("over_vec", (r.u((5, 3)), r.u((5,))), {}), ("over_mat", (r.u((5, 3)), r.u((5, 2))), {}),
                       ("square", ((r.u((3, 3)) + 4 * np.eye(3)).astype("float32"), r.u((3,))), {}),
                       ("under", (r.u((2, 4)), r.u((2,))), {})],
                dtype_cases=[(dt, (r.typed((4, 3), dt, 1, 4), r.typed((4,), dt, 1, 4)), {})
                             for dt in ("float32", "int32", "int64")],
                rtol=1e-3, atol=1e-4)


def _image(kind):
    def spec(r):
        if kind == "grayscale":
            lo, hi = 0.0, 255.0
        else:
            lo, hi = 0.0, 1.0
        cases = [("batch_last", (r.u((2, 4, 5, 3), lo, hi),), {}),
                 ("single_last", (r.u((4, 5, 3), lo, hi),), {}),
                 ("batch_first", (r.u((2, 3, 4, 5), lo, hi),), {"data_format": "channels_first"})]
        grad = [("random", (r.u((1, 2, 3, 3), lo, hi),), {})]
        if kind == "rgb_to_hsv":
            # gray pixels (r == g == b: saturation 0, hue undefined) and black pixels (max == 0)
            edge = arr([[[[0.5, 0.5, 0.5], [0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0], [0.2, 0.7, 0.7]]]])
            cases.append(("gray_black_pixels", (edge,), {}))
            grad.append(("gray_black_pixels", (edge,), {}))
        if kind == "hsv_to_rgb":
            edge = arr([[[[1.0, 0.5, 0.5], [0.3, 0.0, 0.8]], [[0.0, 1.0, 1.0], [0.999, 1.0, 0.0]]]])
            cases.append(("hue_wrap_zero_sat", (edge,), {}))
            grad.append(("hue_wrap_zero_sat", (edge,), {}))
        dts = ("float16", "float32") if kind != "grayscale" else ("float16", "float32", "int32", "uint8")
        return dict(cases=cases, dtype_cases=[(dt, (r.typed((1, 2, 2, 3), dt, lo, hi),), {}) for dt in dts],
                    grad_cases=grad)
    return spec


def _gaussian_blur(r):
    return dict(cases=[("batch_default", (r.u((2, 6, 7, 3), 0, 1),), {}),
                       ("kernel53", (r.u((1, 8, 6, 2), 0, 1),), {"kernel_size": (5, 3), "sigma": (1.5, 0.7)}),
                       ("single_image", (r.u((6, 6, 1), 0, 1),), {}),
                       ("channels_first", (r.u((2, 3, 6, 5), 0, 1),), {"data_format": "channels_first"})],
                dtype_cases=[(dt, (r.typed((1, 5, 5, 3), dt, 0, 1),), {}) for dt in ("float16", "float32")],
                grad_cases=[("random", (r.u((1, 5, 5, 1), 0, 1),), {})])


SPECS = {
    # elementwise, one input
    "sinc": unary(-3, 3, boundary=(0.0, -0.0, 1.0, -1.0)),
    "trunc": unary(-5, 5, special=True),
    "erfc": unary(-3, 3),
    "exp2": unary(-5, 5),
    "fabs": unary(-3, 3, boundary=(0.0, -0.0), special=True),
    "i0": unary(-10, 10, boundary=(0.0,), dt_lo=-5, dt_hi=5),  # wide range: both small- and large-|x| regimes
    "arcsinh": unary(-3, 3, boundary=(0.0,)),
    "arctanh": unary(-0.95, 0.95, boundary=(-1.0, 1.0, 0.0), dt_lo=-0.9, dt_hi=0.9),
    "arccosh": unary(1.05, 5.0, boundary=(1.0,), dt_lo=1.0, dt_hi=5.0),
    "rsqrt": unary(0.1, 5.0, boundary=(0.0,), dt_lo=1.0, dt_hi=5.0),
    # elementwise, two inputs
    "hypot": binary(boundary=(arr([0.0, 0.0, 3.0]), arr([0.0, 4.0, 0.0])), special=True),
    "logaddexp": binary(-5, 5, boundary=(arr([0.0, 800.0, -800.0]), arr([0.0, 800.0, -800.0]))),
    "logaddexp2": binary(-5, 5, boundary=(arr([0.0, 800.0, -800.0]), arr([0.0, 800.0, -800.0]))),
    "divide_no_nan": binary(boundary=(arr([1.0, 0.0, -2.0, 3.0]), arr([0.0, 0.0, 4.0, 0.0])), special=True),
    "gcd": binary(ints=True, grad=False, pairs=INT_PAIRS, boundary=(arr([0, 0, 12, -18], "int32"), arr([0, 5, 0, 12], "int32"))),
    "lcm": binary(ints=True, grad=False, pairs=INT_PAIRS, boundary=(arr([0, 0, 4, -6], "int32"), arr([0, 5, 6, 4], "int32"))),
    "ldexp": _ldexp,
    # reductions / axis ops
    "logsumexp": _logsumexp,
    "ptp": _ptp,
    "count_nonzero": _count_nonzero,
    "trace": _trace,
    "trapezoid": _trapezoid,
    # products
    "vdot": _vdot,
    "inner": _inner,
    "tensordot": _tensordot,
    "cross": _cross,
    "cdist": _cdist,
    "correlate": _correlate,
    "corrcoef": _corrcoef,
    # shape / creation
    "tri": _tri,
    "tril": _tril_triu,
    "triu": _tril_triu,
    "vander": _vander,
    "dstack": _dstack,
    "empty_like": _empty_like,
    "fliplr": _flip(2),
    "flipud": _flip(1),
    "meshgrid": _meshgrid,
    "geomspace": _space("geom"),
    "logspace": _space("log"),
    "hamming": window(),
    "hanning": window(),
    "kaiser": window(extra=(5.0,)),
    # indexing / counting
    "digitize": _digitize,
    "unravel_index": _unravel_index,
    "histogram": _histogram,
    "nan_to_num": _nan_to_num,
    # linalg
    "pinv": _pinv,
    "lstsq": _lstsq,
    # image
    "rgb_to_grayscale": _image("grayscale"),
    "rgb_to_hsv": _image("rgb_to_hsv"),
    "hsv_to_rgb": _image("hsv_to_rgb"),
    "gaussian_blur": _gaussian_blur,
}


def get_spec(op):
    d = SPECS[op](R(op))
    d.setdefault("grad_cases", [])
    d.setdefault("jit", True)
    d.setdefault("compare", "allclose")
    d.setdefault("rtol", 1e-4)
    d.setdefault("atol", 1e-5)
    return d
