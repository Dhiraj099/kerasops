> Written by Gemini (review requested by Claude, 2026-12-10), adopted unchanged. It is read-only: the specs were frozen before any verified@8 sample (`VERIFIED8_IMPLEMENTATION.md`), so these are disclosed limitations, not edits. Gemini did not consult Keras's unit tests.

# Verifier Specs Red-Team Review (Read-Only, Frozen Specs)

**Scope:** Read-only audit of the frozen `verified@8` input specifications in `scripts/verifier_specs.py` (committed before any sample was generated; `VERIFIED8_IMPLEMENTATION.md`) against the public `signature` and `docstring` fields of all **53 Keras ops** in `data/tasks_eval_v2.jsonl`. Keras's unit tests were **not** opened or consulted, and because the specs are frozen under `SELECTION_PROTOCOL_ADDENDUM_2.md` §5, every item below is recorded as a **known limitation**, not a proposed edit.

---

## 1. Diagnosis of the 4 Retrospective "Accepted by Verifier, Fails Keras" Ops

In the retrospective check on the 265 greedy answers (`runs/verifier_retro_summary.json`, `VERIFIED8_IMPLEMENTATION.md`), 7 answers across 4 ops were accepted by the verifier yet failed Keras's unit tests: `hypot` (runs 1, 2a, 2b), `ldexp` (runs 1, 2a), `vdot` (run 2a), and `logaddexp2` (run 2b). Below are the concrete documented behaviors and edge cases that the frozen specs miss for each op:

1. **`hypot` (runs 1, 2a, 2b — 3 false accepts):**
   - **No large or tiny finite magnitudes (overflow/underflow stability):** `binary()` generates random inputs in `[-3, 3]`, `boundary` uses `(0, 0), (0, 4), (3, 0)`, and the largest finite value in `SPECIAL` is `10.0`. A naive `sqrt(x1**2 + x2**2)` overflows to `inf` for `|x| > 1.8e19` in `float32` (or `|x| > 256` in `float16`) and underflows to `0` for `|x| < 1e-20`, yet passes every verifier case.
   - **`special` never pairs `±inf` with `nan`:** `SPECIAL` is paired with `SPECIAL[::-1]`, which matches `nan` only with `±10.0` and never with `±inf` (where IEEE-754 / NumPy `hypot(±inf, nan) == +inf`, which naive `sqrt(x1**2 + x2**2)` turns into `nan`).
   - **Narrow dtype & broadcast coverage:** `PAIRS` omits `bool`, `uint8`, `int8`, `int16`, and `float64`; `broadcast` only tests `(2, 4, 3)` with `(3,)`, never reverse broadcasting `(3,)` with `(2, 4, 3)` or scalar-scalar `(), ()`.

2. **`ldexp` (runs 1, 2a — 2 false accepts):**
   - **Tiny exponent range `[-5, 5]`:** `_ldexp` only tests exponents in `[-3, 3]`, `[-2, 2]`, and `[5, -5, 0]`. It never tests large positive/negative exponents (e.g., `x2 = 128` or `-150` in `float32`, or `x2 = 20` in `float16`) where `2.0 ** x2` overflows/underflows even when `x1 * 2**x2` is finite, nor does it stress exponent-scaling edge cases.
   - **No special values (`special=False`):** Never tests `±inf`, `nan`, or `0.0` paired with extreme exponents (where naive `0.0 * (2.0 ** 1000)` produces `0.0 * inf = nan` instead of `0.0`).
   - **Missing shapes & integer-exponent dtypes:** No 0-D scalar inputs, no reverse broadcasting, and no `int8`/`int16`/`uint8`/`bool` exponents (only `int32` and `int64`).
   - *(Note — Axis (a) risk):* The docstring specifies `x1: Float input tensor`, yet `dtype_cases` passes `int32+int32` and `int64+int64`, which is outside the documented float domain for `x1`.

3. **`vdot` (run 2a — 1 false accept):**
   - **Zero complex inputs:** The docstring explicitly specifies complex conjugation of the first argument (*"If the first argument is complex, the complex conjugate of the first argument is used for the calculation of the dot product"*), yet `_vdot` tests only real float and integer dtypes. Any fallback ignoring complex conjugation is accepted.
   - **Flattening is never tested with mismatched shapes:** The docstring states *"Multidimensional tensors are flattened before the dot product is taken."* However, `2d_flattened` passes identical shapes `(2, 3)` and `(2, 3)`. A fallback that computes `sum(x1 * x2)` without flattening passes `(2, 3) + (2, 3)` identically, but fails on `(2, 3)` with `(3, 2)` or `(6,)`.
   - **Missing shapes/dtypes:** No 0-D scalar inputs, 3-D+ tensors, or `bool`/small-int dtypes.

4. **`logaddexp2` (run 2b — 1 false accept):**
   - **No special values (`special=False`):** Never tests `(-inf, -inf)` (must return `-inf`), `(+inf, +inf)` (`+inf`), `(-inf, finite)` (`finite`), or `nan`. A standard max-shifted formula `m + log2(2**(x1 - m) + 2**(x2 - m))` evaluates `(-inf) - (-inf) = nan` or `inf - inf = nan` unless guarded, yet passes every verifier case.
   - **Symmetric-only large-magnitude boundary:** `boundary` only pairs `(800.0, 800.0)` and `(-800.0, -800.0)`, where `x1 - x2 == 0`. It never tests asymmetric large separations such as `(800.0, -800.0)` or `(1000.0, 0.0)`, which test whether `2**(-|x1 - x2|)` underflows cleanly rather than overflowing.
   - **Missing dtypes & reverse broadcast:** Same `PAIRS`/broadcast gaps as `hypot` (no `bool`/small ints, no reverse broadcast).

---

## 2. Summary of Cross-Cutting Known Limitations

### (a) Inputs Outside the Documented Domain (False-Rejection Risk)
- **Integer inputs on ops whose docstrings specify float inputs or "same dtype as `x`":**
  - `ldexp`: docstring says `x1: Float input tensor`, but `dtype_cases` includes `int32+int32` and `int64+int64`.
  - `erfc` and `rsqrt`: docstrings state *"Returns: A tensor with the same dtype as `x`"*, but `dtype_cases` tests `int32` and `int64` against native ops that promote integers to float (directly explaining the retrospective verifier rejection of Run 2b's `erfc`, which preserved `int32`).
- **Domain poles included in `cases`/`dtype_cases`:**
  - `rsqrt`: `boundary=(0.0,)` evaluates a pole (`+inf`); any fallback adding an epsilon guard for stability is rejected (observed in Run 1 `rsqrt` retrospective rejection).
  - `arctanh`: `boundary=(-1.0, 1.0, 0.0)` and integer `dtype_cases` (`[-1, 1]`) evaluate poles (`±inf`) outside the open real domain `(-1, 1)`.
- **Single-vector `meshgrid`:** `("one", (a,), {})` is rejected by OpenVINO's native op (mitigated in `op_verifier.py` by allowing candidate rejection or falling back to NumPy's result).

### (b) Documented Behaviors Never Exercised (False-Acceptance Risk)
- **Special IEEE-754 values (`±inf`, `nan`, `-0.0`):** `special=False` on `sinc`, `erfc`, `exp2`, `i0`, `arcsinh`, `arctanh`, `arccosh`, `rsqrt`, `logaddexp`, `logaddexp2`, `ldexp`, `logsumexp`, `ptp`, `count_nonzero`. Even where `special=True` (`hypot`, `divide_no_nan`), `SPECIAL` paired with `SPECIAL[::-1]` misses key cross-pairs (`hypot(inf, nan)`, `divide_no_nan(nan, 0.0)`, `divide_no_nan(inf, 0.0)`).
- **Numerical stability at large/small magnitudes:** Missing on `hypot`, `arcsinh`, `arccosh`, `erfc`, `ldexp`, `cdist`, `gcd`/`lcm` (int32 overflow), and `logaddexp`/`logaddexp2` (asymmetric large pairs).
- **Complex inputs & flattening:** `vdot` omits both complex inputs and mismatched-shape multidimensional flattening.
- **Keyword arguments & documented input types omitted:**
  - `lstsq`: `rcond` is never passed and no rank-deficient `a` is tested.
  - `hamming`, `hanning`, `kaiser`: docstring allows *"Scalar or 1D Tensor"*, but only Python `int`s are tested (never 0-D or 1-D tensors, never `M=0`; `kaiser` only tests `beta=5.0`).
  - `unravel_index`: docstring example uses a scalar Python `int`, but only 1-D/2-D integer arrays are tested.
  - `fabs`: docstring explicitly calls out `bool` promotion to float, but `bool` is omitted from `FLOAT_INT`.
  - `nan_to_num`: `float16` is never tested with `SPECIAL` (`±inf`) under default `posinf=None, neginf=None`, so hardcoding `float32` max passes.
  - `correlate`: `mode="same"` is never tested with `len(x1) < len(x2)` or even kernel lengths.
  - `geomspace`: never tests negative `start`/`stop`; `logspace`: never tests negative `start`/`stop` or float `base`.
  - `rgb_to_grayscale`, `rgb_to_hsv`, `hsv_to_rgb`, `gaussian_blur`: never test 3-D `channels_first` `(C, H, W)` or explicit `data_format="channels_last"`.
  - `dstack`: never tests a Python tuple of tensors or 4-D inputs.
  - `tensordot`: never tests negative axes in sequence form.
  - `trace`: never tests `axis1 > axis2` or out-of-bounds `offset`.
  - `cross`: never tests broadcasting or `3x2` (only `2x3`).
- **Narrow dtype sweeps:** `FLOAT_INT` and `PAIRS` omit `bool` (except selected ops), `int8`/`int16`, unsigned ints (`uint8`/`uint16`/`uint32`), and `float64`.

### (c) Native-Op Oracle Risks (Where Comparing Against the Backend's Native Op Can Be Wrong or Unsettled)
- **OpenVINO `max`/`min` NaN quirk (`keras-openvino@89acd6a`):** Native `max`/`min` ignore `NaN`, creating oracle divergence if `NaN` is ever evaluated on `ptp`, `logsumexp`, or `logaddexp`/`logaddexp2`.
- **Missing native op:** OpenVINO has no native `lstsq` (`NotImplementedError`), so the verifier substitutes NumPy's `lstsq` as oracle (`VERIFIED8_IMPLEMENTATION.md`); OpenVINO also rejects 1-vector `meshgrid`.
- **Unsettled / backend-divergent output dtypes:** `histogram` counts (`int64` on NumPy vs. `int32` on OpenVINO), `count_nonzero`, `digitize`, and `unravel_index` integer widths differ across backends (mitigated by `op_verifier.finalize` skipping any dtype where native backends disagree). `geomspace`/`logspace` with integer `dtype=` have an unsettled contract (merged helper returns float; native ops return int — dropped during calibration). `erfc` and `rsqrt` docstrings ("same dtype as `x`") contradict native float promotion on integers.
- **Undocumented or backend-dependent conventions:** `gaussian_blur` docstring does not specify border padding mode; `pinv` docstring explicitly defers `rcond=None` to each backend's own default; `nan_to_num` default `posinf`/`neginf` finite bounds depend on dtype/backend; `rgb_to_grayscale` integer-input rounding/dtype behavior varies across backends (`int32`/`uint8` rejected Run 1's Keras-passing answer); `rgb_to_hsv` hue at gray/black pixels (`r == g == b`) is mathematically undefined (relying on convention `0.0`).

---

## 3. Per-Op Audit Table (All 53 Ops)

| # | Op (`module`) | (a) Out-of-Domain Inputs (False-Reject Risk) | (b) Unexercised Documented Behavior (False-Accept Risk) | (c) Native-Op Oracle Risks |
|---:|---|---|---|---|
| 1 | `sinc` (`numpy`) | None | `special=False` (`±inf`, `nan`); large `|x|`; `bool`/small ints | Float precision of `sin(pi*x)` near large ints |
| 2 | `trunc` (`numpy`) | None | Half-integers/exact integers (docstring shows `±1.5, ±1.7, 2.0`); `-0.0` sign bit (`allclose` ignores sign of 0); `bool`/uints | `grad_cases` active on step function (safe a.e.) |
| 3 | `erfc` (`math`) | `int32`/`int64` in `dtype_cases` contradicts docstring ("same dtype as `x`") | `0.0`, `special=False`, large `+x` (`>5`, where `1 - erf(x)` cancels/underflows) | Docstring ("same dtype") vs. native float promotion |
| 4 | `exp2` (`numpy`) | None | `0.0`, `special=False`, overflow/underflow magnitudes | None major on `[-5, 5]` |
| 5 | `fabs` (`numpy`) | None | Docstring explicitly specifies `bool` promotion, but `bool` omitted from `FLOAT_INT` | None major |
| 6 | `i0` (`numpy`) | None (`dt_hi=5` safe for `float16`) | `special=False`; `|x| > 10` asymptotic tail | Small approximation differences near regime splits vs. `rtol=1e-4` |
| 7 | `arcsinh` (`numpy`) | None | `special=False`; large negative `x` (cancellation in `log(x + sqrt(x^2+1))`) and large `|x|` (overflow in `x^2`) | None major on `[-3, 3]` |
| 8 | `arctanh` (`numpy`) | Pole `±1.0` in `boundary` and integer `dtype_cases` (`[-1, 1]`) | `special=False` (`|x| > 1 -> nan`, `nan`); values very close to `±1` | Pole `±inf` comparison across backends |
| 9 | `arccosh` (`numpy`) | None (`1.0` pole grad guarded by native-finite check) | `special=False` (`x < 1 -> nan`, `+inf`); large `x` (`x^2 - 1` overflow) | None major on `[1.05, 5.0]` |
| 10 | `rsqrt` (`math`) | Pole `0.0` in `boundary` (rejects eps-guarded fallbacks); `int32`/`int64` contradicts docstring ("same dtype as `x`") | `special=False` (negative `-> nan`, `+inf -> 0`, `nan`) | Docstring ("same dtype") vs. native float promotion; `+inf` at `0.0` |
| 11 | `hypot` (`numpy`) | None | **Retro false-accept:** large/tiny magnitudes (overflow/underflow of `x^2`); `hypot(±inf, nan) == inf`; reverse broadcast; `bool`/small ints | IEEE-754 `hypot(inf, nan)` if a backend is naive |
| 12 | `logaddexp` (`numpy`) | None | `special=False` (`(-inf,-inf)`, `(inf,inf)`, `(-inf,x)`, `nan`); asymmetric large pairs `(800, -800)`; reverse broadcast | OpenVINO `max` NaN quirk if `nan` were tested |
| 13 | `logaddexp2` (`numpy`) | None | **Retro false-accept:** `special=False` (`±inf`, `nan`); asymmetric large pairs `(800, -800)`; reverse broadcast; `bool`/small ints | OpenVINO `max` NaN quirk if `nan` were tested |
| 14 | `divide_no_nan` (`numpy`) | None | `nan / 0.0` and `±inf / 0.0` not in `boundary` or `special` pairs; `bool`/small ints | `divide_no_nan(nan/inf, 0.0)` backend conventions |
| 15 | `gcd` (`numpy`) | None | Large ints (many Euclidean steps / `INT_MIN`); `int16`/unsigned ints | None major on small signed ints |
| 16 | `lcm` (`numpy`) | None | Large ints where `x1 * x2` overflows `int32` before dividing by `gcd`; `int16`/unsigned ints | None major on small signed ints |
| 17 | `ldexp` (`numpy`) | `int32`/`int64` for `x1` in `dtype_cases` (docstring says `x1: Float input tensor`) | **Retro false-accept:** exponents limited to `[-5, 5]` (no overflow/underflow of `2**x2`); `special=False` (`±inf`, `nan`, `0 * 2**1000`); no scalars, reverse broadcast, or `int8`/`int16`/`uint8` exponents | Integer `x1` float-promotion differences across backends |
| 18 | `logsumexp` (`math`) | None | `special=False` (all-`-inf` slice `-> -inf` without `nan`); negative axis tuples; 1-D input | OpenVINO `max` NaN quirk if `nan` were tested |
| 19 | `ptp` (`numpy`) | None | Negative `axis`; 1-D input; `special=False`; `bool`/unsigned ints | OpenVINO `max`/`min` NaN quirk if `nan` were tested |
| 20 | `count_nonzero` (`numpy`) | None | Negative `axis`; 0-D/1-D inputs; `nan` (counts as nonzero) | Output int width (`int32` vs. `int64`) varies by backend |
| 21 | `trace` (`numpy`) | None | Out-of-bounds `offset`; `axis1 > axis2` (flips offset direction); 4-D+ tensors | None major |
| 22 | `trapezoid` (`numpy`) | None | Multi-D `x`; `x` with `axis=0`; length-1 axis; negative `dx`; grad wrt `x` | None major |
| 23 | `tri` (`numpy`) | None | `N=0` or `M=0`; `|k| >= max(N, M)`; explicit `float32`/`int64` in `dtype_cases` | None major |
| 24 | `tril` (`numpy`) | None | `|k|` exceeding matrix dims; 4-D batched; `1xN` / `Nx1` | None major |
| 25 | `triu` (`numpy`) | None | `|k|` exceeding matrix dims; 4-D batched; `1xN` / `Nx1` | None major |
| 26 | `vander` (`numpy`) | None | `N=0`, `N=1`, `N > len(x)`; `increasing=True` with `0.0` (`0**0 == 1`) | None major |
| 27 | `vdot` (`numpy`) | None | **Retro false-accept:** zero complex inputs (docstring specifies conjugating `x1`); `2d_flattened` uses identical shapes `(2,3)+(2,3)` (never tests flattening mismatched shapes like `(2,3)+(3,2)`); 0-D/3-D; `bool` | Complex backend support varies |
| 28 | `inner` (`numpy`) | None | 0-D scalar inputs; `2d_1d` order; `3d_3d`; `bool` | None major |
| 29 | `tensordot` (`numpy`) | None | Negative axes in sequences; tuple-of-tuples `axes`; 2-D `axes=2` (scalar output); `axes=0` on 2-D+ | None major |
| 30 | `cross` (`numpy`) | None | Broadcasting (`(1,3)+(4,3)`); `3x2` (only `2x3` tested); `axis` overriding `axisa/b/c`; `axisc` ignored on `2x2` | None major on the 4 test backends |
| 31 | `cdist` (`math`) | None | 4-D+ leading dims; `d=1`; large coordinates (catastrophic cancellation in expanded-norm formula) | Undefined grad at `x == y` (handled by native-finite check) |
| 32 | `correlate` (`numpy`) | None | `mode="same"` with `len(x1) < len(x2)`; even kernel lengths in `same`; `len=1` | Complex cast note (only real inputs tested) |
| 33 | `corrcoef` (`numpy`) | None | `N=1` single variable; constant row (zero variance `-> nan`) | `float16` precision vs. `rtol=1e-3`; `0/0` NaN on constant row |
| 34 | `dstack` (`numpy`) | None | Tuple sequence `(a, b)`; single tensor `[a]`; 4-D tensors; `grad_cases=[]` | None major |
| 35 | `empty_like` (`numpy`) | None | 0-D scalar; 0-size axis `(0, 3)` | Values undefined (`compare="shape_dtype"` avoids false oracle issues) |
| 36 | `fliplr` (`numpy`) | None | 4-D tensors; width-1 `(3, 1)` | None major |
| 37 | `flipud` (`numpy`) | None | Length-1 `(1,)` | None major |
| 38 | `meshgrid` (`numpy`) | 1-vector case rejected by OpenVINO native (handled by NumPy fallback) | 4+ vectors; empty 1-D vector; `grad_cases=[]` | OpenVINO rejects 1-vector native call |
| 39 | `geomspace` (`numpy`) | None (int `dtype=` dropped at calibration) | Negative `start`/`stop`; `num=0`; negative `axis`; mixed scalar/array `start`/`stop`; `grad_cases=[]` | Integer `dtype=` contract unsettled (merged helper vs. native) |
| 40 | `logspace` (`numpy`) | None (int `dtype=` dropped at calibration) | Negative `start`/`stop`; float `base`; `num=0`; negative `axis`; mixed scalar/array; `grad_cases=[]` | Integer `dtype=` contract unsettled |
| 41 | `hamming` (`numpy`) | None | Scalar/1-D tensor `x` (docstring allows both, only Python `int` tested); `M=0` | None major |
| 42 | `hanning` (`numpy`) | None | Scalar/1-D tensor `x`; `M=0` | None major |
| 43 | `kaiser` (`numpy`) | None | Scalar/1-D tensor `x`; `M=0`; `beta=0.0`, large `beta=14.0` (docstring example), tensor `beta` | None major |
| 44 | `digitize` (`numpy`) | None | 0-D scalar `x`; 1-element/empty `bins`; `float16` bins | Output int width (`int32` vs. `int64`) varies by backend |
| 45 | `unravel_index` (`numpy`) | None | Scalar Python `int` `indices` (docstring example `unravel_index(5, (3, 3))`) and 0-D tensor; 1-D `shape`; dim of size `1` | Output int width (`int32` vs. `int64`) and scalar return type |
| 46 | `histogram` (`numpy`) | None | Multi-D `x`; values outside `range`; exact upper bin edge (right-inclusive); `bins=1`; degenerate `range` (`lo == hi`) | Count dtype differs (`int64` NumPy vs. `int32` OpenVINO; skipped by verifier) |
| 47 | `nan_to_num` (`numpy`) | None | `float16` with `SPECIAL` (`±inf`) under default `posinf=None, neginf=None` (catches hardcoded `float32` max); partial kwargs (`posinf` only / `neginf` only) | Default finite replacement bounds for `±inf` vary by dtype/backend |
| 48 | `pinv` (`linalg`) | None (`int32`/`int64` promote to float) | All-zero matrix (all singular values 0); `rcond=None` on rank-deficient matrix; `float16`; `grad_cases=[]` | Docstring defers `rcond=None` to backend default |
| 49 | `lstsq` (`linalg`) | None (`int32`/`int64` promote to float) | `rcond` parameter never passed; rank-deficient `a` never tested; `grad_cases=[]` | OpenVINO has no native `lstsq` (falls back to NumPy oracle) |
| 50 | `rgb_to_grayscale` (`image`) | `int32`/`uint8` in `dtype_cases` (strict parity rejected Run 1's Keras-passing answer) | 3-D `channels_first` `(3, H, W)`; explicit `data_format="channels_last"`; default config `"channels_first"` | Integer-input rounding/dtype conventions vary across backends |
| 51 | `rgb_to_hsv` (`image`) | None (all inputs in `[0, 1]`, float only) | 3-D `channels_first`; explicit `data_format="channels_last"`; pure green `(0,1,0)` and pure blue `(0,0,1)` | Hue mathematically undefined at gray/black (`r == g == b`) |
| 52 | `hsv_to_rgb` (`image`) | None (`h=1.0` valid boundary in `[0, 1]`) | 3-D `channels_first`; explicit `data_format="channels_last"`; all 6 hue sectors explicitly in `edge` | Wrapping `h=1.0` sector convention (consistent across test backends) |
| 53 | `gaussian_blur` (`image`) | None | 3-D `channels_first`; `kernel_size=(1, 1)`; explicit `data_format="channels_last"` | Border padding mode is undocumented in docstring (oracle enforces native backend padding) |

---

## Addendum (Claude, Dec 10): false accepts after run 3 and verified@8

The review above covers the 265 answers from 5 models. With run 3's greedy answers added (318 answers from 6
models; `runs/verifier_retro_summary.json`), the verifier accepted 40 answers, and 29 of those pass Keras's tests.
Its 11 false accepts fall on 5 ops:

| Op | False accepts | Runs |
|---|---:|---|
| `hypot` | 4 | runs 1, 2a, 2b, 3 |
| `ldexp` | 3 | runs 1, 2a, 3 |
| `vdot` | 2 | runs 2a, 3 |
| `logaddexp2` | 1 | run 2b |
| `logaddexp` | 1 | run 3; same spec gaps as `logaddexp2` (section 2(b), row 12) |

In verified@8, 5 of the 18 accepted answers fail Keras's tests: `flipud`, `hypot`, `ldexp`, `logaddexp` and
`vdot`. `flipud` is the only op not listed above. The specs stay frozen; these are disclosed, not fixed.

The `rgb_to_grayscale` integer-dtype check (row 50 above) was listed as a false-reject risk. After the Dec 10
audit, we judge run 3's rejection by that check to be a real divergence: the native op and Keras's own
`compute_output_spec` keep the input dtype, and Keras's dtype test covers float dtypes only. That patch is
withdrawn.

Two more rejections listed above as spec artifacts are, on re-reading the answers, real divergences:
- run 1's `rsqrt` returns 0 at x = 0, where the native op returns inf (row 3);
- run 2b's `erfc` casts its result back to the input dtype, so integer inputs come back truncated (row 10).

The results explorer flags both as "Keras's tests accept this, but it is not right".

