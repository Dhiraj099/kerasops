# r1 held-out error analysis (41 of 128 failures)

Method: read-only. For each failure I read r1's answer (`runs/completions_r1.jsonl`) next to the task's NumPy reference and verified helper (`data/tasks_heldout.jsonl`) and the per-backend gate details (`runs/results_r1_heldout.jsonl`). Nothing was executed. Grader facts used below: inputs are mapped by `domain` (positive: |x|+1, nonneg: |x|, unit: x²/(x²+1)), so the "zeros" cases hit exact boundaries. Gate 3 (autodiff) runs only on JAX and compares against the reference helper's gradient. Gate 4 compares the output dtype with the reference helper's on each backend. The tolerances are atol 1e-5 and rtol 1e-4.

## 1. Root causes

| # | Root cause (what r1 got wrong) | n | Grader category | task_ids (`heldout:` omitted) |
|---|---|---|---|---|
| A1 | Wrong algebra or operator nesting | 10 | forward_mismatch | pendulum_period_ratio (x²/16 written as 1/(16x²)), isentropic_pressure_ratio ((γ-1)·2 instead of (γ-1)/2), swamee_jain_friction (log10(t²) instead of log10(t)²), hohmann_transfer_delta_v (drops r2 in sqrt(2r2/(r1+r2))), annuity_present_value_factor (1-expm1(u) instead of -expm1(u)), weak_acid_ph (Ka-sqrt(..) numerator and 2Ka·c, so every output is NaN), gaussian_kl_to_standard (+(1-lv) instead of -(1+lv), diff exactly 1.0), proportion_standard_error (squares p and q), rapp_amplifier_output (saturation branch uses exponent -6 instead of -1/6), a_law_compress (log of signed x instead of \|x\|) |
| A2 | Wrong unit rescaling or constant | 3 | forward_mismatch | van_der_waals_pressure (R=0.0831 without the x100 temperature unit; ref has 8.314), blackbody_exitance (5.67e-4 instead of 5.67e4), khz_to_bark (multiplies kHz by 1000 but keeps 1.96, and subtracts instead of dividing) |
| A3 | Special function not known | 1 | forward_mismatch | black_scholes_call (replaces N(d) with exp(±d/2); the reference uses 0.5·(1+erf(d/√2))) |
| B | Call to a `backend.ops` function that does not exist, or with an invalid signature | 9 | forward_mismatch (runtime error on all 4 backends) | underdamped_free_response, henyey_greenstein_phase (3-argument `multiply`), log_decrement_from_damping (`numpy.pi` + 3-argument `multiply`), total_internal_reflection_angle (`numpy.pi`), kepler_orbital_period (`sqrt(..., dtype=)`), langevin_function (`numpy.coth`), cohens_d (`var(ddof=1)`, also `keepdims=True`), exponential_smoothing (`numpy.reduce_prod`; the algorithm is also wrong, with no recurrence or cumsum), laplace_cdf_std (`backend.ops.ones_like`) |
| C | Code that does not run as Python | 2 | exec_error / forward_mismatch | khz_to_mel (unclosed paren → SyntaxError), student_t3_pdf (undefined name `one`; also multiplies by base² instead of dividing) |
| D | No double-`where` guard at a domain boundary (sqrt or fractional power at 0, or a single outer `where` only) | 8 | autodiff_nan_or_error (JAX only) | torricelli_efflux_speed, debye_huckel_activity_coeff, kleiber_metabolic_rate, dubois_body_surface_area, fiber_numerical_aperture (clamps with `maximum(d, 0)`, which does not guard the gradient), haversine_central_angle, ellipse_perimeter_ramanujan, spectral_flatness (single `where` around g/a) |
| E | Guard present but on the wrong quantity, so the "safe" branch is still singular | 3 | autodiff (2), forward (1) | thin_lens_image_distance (replaces d_o, not the denominator d_o-f), triangle_side_60deg (tests a·b==0 instead of c²==0), wind_chill_index (`safe_v` is computed but never used, and it returns 0 at v=0 instead of 13.12+0.6215T) |
| F | Keras dtype rule not followed | 4 | dtype_promotion_error | projectile_height (`result_type` without `promote_to_float_dtype`, so int stays int), regular_polygon_area (hard-coded `dtype="float32"`), sphere_volume_from_area (`sqrt(python_math.pi)` makes a float32 tensor that upcasts float16), polygon_interior_angle (no cast; pi cast to the input dtype; Python `/` gives float64 on numpy) |
| G | Axis or keepdims handling | 1 | forward_mismatch (shape) | waveform_crest_factor (`keepdims=True` on both reductions: (4,1) vs (4,)) |

Totals: 14 formula (A) + 9 API (B) + 2 broken code (C) + 11 stability guard (D+E) + 4 dtype (F) + 1 shape (G) = 41. Mapped to grader categories this gives forward 26 = A14+B9+C1+E1+G1, autodiff 10 = D8+E2, dtype 4 = F, and exec 1 = C1.

Notes:
- The exact NumPy expression appears in the prompt of all 128 tasks. All 14 group-A errors are transcription or derivation mistakes made with the correct expression in front of the model. In A2, r1 followed the docstring's raw-unit formula instead of the reference's rescaled constants.
- In 6 of the 9 group-B answers, everything except the invalid call matches the reference: underdamped, henyey, log_decrement, total_internal_reflection, kepler and laplace_cdf.
- Some bugs are present but not graded. 32 of the 63 multi-input answers take the dtype from the first argument only, and 24 of those passed. triangle_side_60deg returns 0 for a=0, b>0. polygon_interior_angle uses pi=3 for int inputs.

## 2. Possible grader artifacts

I found no failure where a mathematically correct answer was rejected.
- **Forward (26):** each fails on all 4 backends with identical messages and max_diff values, so no backend quirk is involved. Apart from a_law_compress, the smallest mismatch is 2.5e-2 (proportion_standard_error), far above tolerance.
- **a_law_compress (max_diff 7.7e-08) is not a tolerance failure.** r1 takes `log(87.6*x)` of signed x, which is NaN for x < -1/87.6, about half the random inputs. `allclose(equal_nan=True)` rightly fails. The reported max_diff comes from `np.nanmax`, which drops the NaN elements. The problem is how the result is reported, not how it is graded.
- **polygon_interior_angle fails only on numpy.** This failure is genuine. The answer skips the required cast, and numpy's `/` on float32/int32 gives float64, while jax, mlx and openvino return float32.
- **Autodiff (10):** these fail only on JAX because Gate 3 runs only there. Each contains a real unguarded sqrt, fractional power or divide at the zeros-boundary point. In 5 of them (torricelli, debye_huckel, kleiber, dubois, fiber) the true one-sided derivative is infinite. Their forward math is correct, and they fail by design of prompt rule 5 (finite gradients via double `where`), not because of a grader error.
- **OpenVINO:** none of the 41 fails on OpenVINO alone, and its NaN-in-max/min behaviour plays no part in any failure.

Grader gaps that let bugs through. None of them caused a false failure.
1. The max_diff message uses `nanmax`, so NaN-vs-finite mismatches can show a tiny diff (a_law). It should also report the count of NaN mismatches.
2. Gate 4 gives every argument the same dtype, so taking the dtype from the first argument only is never tested.
3. Gate 2 only uses float32 inputs and, outside domain "any", its only boundary case is all-zeros, so mixed boundaries (a=0, b>0) and integer values are never checked.

## 3. Representative examples

**kleiber_metabolic_rate (D, missing guard).** The reference guards the fractional power. r1 does not:
```python
# reference
safe_mass = where(greater(body_mass, 0), body_mass, ones_like(body_mass))
value = multiply(70.0, power(safe_mass, 0.75)); return where(positive, value, zeros_like(value))
# r1
return multiply(cast(70.0, dtype), power(body_mass, 0.75))
```
The unit domain maps zeros to exactly 0. The derivative 0.75·M^-0.25 is infinite there, while the reference's gradient is 0. The other 7 answers in group D fail the same way.

**thin_lens_image_distance (E, guard on the wrong quantity).** The reference replaces the denominator `d_o - f` with 1. r1 replaces `d_o`:
```python
safe_d = where(is_focal, ones_like(object_distance), object_distance)
return where(is_focal, full_like(object_distance, inf), multiply(f, divide(safe_d, subtract(safe_d, f))))
```
The positive domain maps zeros to 1, so f = d_o = 1. Then `safe_d - f = 0`, the unselected branch is inf, and the JAX gradient is NaN.

**isentropic_pressure_ratio (A1, formula).** The prompt's reference is `np.power(1.0 + 0.2*np.square(x), -3.5)`. r1 writes `add(one, multiply(gamma_minus_1, multiply(two, square(M))))`, which is 1 + 0.8M²: it multiplies by 2 where the formula divides by 2. max_diff is 0.42 on every backend.

**henyey_greenstein_phase (B, invalid API call).** r1 writes `multiply(cast(4.0), cast(3.14159...), power(base, 1.5))`. `backend.ops.numpy.multiply` takes two arguments, so every backend raises "takes 2 positional arguments but 3 were given". The rest of the formula is correct. underdamped_free_response and log_decrement_from_damping make the same mistake.

**a_law_compress (A1, looks like a tolerance failure but is not).** r1 computes `log(multiply(A, where(is_small, ones_like(x), x)))` and then multiplies by `sign(x)`. The reference uses `safe_mag = abs(x)`. Negative large inputs give NaN, and the 7.7e-08 in the report hides that because of `nanmax` (see section 2).

## 4. Comparison with base models

The base Qwen3.5-4B scores 0/128, and none of its answers reaches a semantic check. All 89 of its forward_mismatch failures are runtime errors:
- 65 use the wrong namespace, e.g. `backend.ops.where` instead of `backend.ops.numpy.where`.
- 15 pass a tensor to `dtypes.promote_to_float_dtype(x)` ("unhashable ndarray").
- 9 other runtime errors.

Its 30 exec_errors are mostly made-up imports (`from keras.src import config`/`dtypes`) plus unparseable fenced output. There are also 8 missing_guard and 1 symbolic/JIT lint failure. r1 has essentially fixed this API and contract layer: it has no lint failures on the held-out set (1 Gate-1 contract failure remains on the 53 Keras ops), and only 11 of its 41 failures are runtime or syntax errors (groups B and C). The other 30 are semantic: wrong values, gradients, dtypes or shapes.

**Repeat 4B base run (first mislabeled as 9B).** A second Kaggle base run, meant to be 9B, actually used Qwen3.5-4B: every row of its completions says `model: Qwen/Qwen3.5-4B`, `adapter: None`, because the notebook's MODEL setting was left at 4B. Its files are now `runs/*base4b_repeat*`. Of its 181 outputs, 99 are byte-identical to the first 4B base run; the rest differ through batching and GPU nondeterminism. It scores the same 0/128 on held-out tasks with the same categories (89/30/8/1). It therefore serves as a reproducibility check of the 4B baseline, not as a 9B baseline. A real 9B base run is still to come. The notebooks now refuse a TAG/MODEL mismatch.

## 5. Suggestions for the next training-data iteration

1. **Add forward-fidelity repair rows (group A+C, 16 failures, the largest group).** In `sft_full_v3.jsonl`, 545 of the 618 repair rows (88%) are `contract_violation_api`, 63 are autodiff, only 10 are `forward_mismatch`, and 0 are dtype; v2 has a similar mix (510 repair rows vs. 618 in v3). Generate forward_mismatch repairs by mutating verified code semantically:
   - swap the nesting of two operations (log(square) ↔ square(log));
   - invert a quotient or flip the sign of one term;
   - scale a constant by 10^±k;
   - drop a factor.

   Pair each with the real max_diff report and use the verified code as the completion. Also add `decompose_ref` tasks whose docstring uses raw units while the reference uses rescaled ones (van_der_waals, blackbody and khz_to_bark style), so the model learns to copy constants from the reference.
2. **Add API-surface repair rows (group B+C, 11 failures).** Inject the exact mistakes seen here into verified code:
   - n-ary `multiply`;
   - `backend.ops.numpy.pi` (use `python_math.pi`);
   - `numpy.coth` (use 1/tanh) and `numpy.reduce_prod`;
   - `var(ddof=)` (use an n/(n-1) correction, as the cohens_d reference does);
   - `sqrt(..., dtype=)` (cast instead);
   - `backend.ops.ones_like`;
   - an undefined local and an unclosed paren.

   Use the real runtime error text as the verifier report. When building rows, check every `backend.ops.*` attribute and its arity against the real namespace.
3. **Add targeted boundary-guard rows (D+E, 11 failures, plus F, 4).** Build synthetic families on nonneg/unit domains so the zeros case hits the singular point exactly:
   - fractional power x**p with 0<p<1;
   - sqrt(c·x);
   - sqrt of a quadratic form that is 0 at the origin;
   - a ratio whose denominator is a reduction that can be 0.

   Add repair mutations beyond `naive_single_where`: no guard at all, a `maximum` clamp instead of `where`, and a guard on the input rather than on the singular sub-expression. Also add dtype repair rows (v2 and v3 have none) for three mistakes: a hard-coded float32, a tensor built from a Python constant that upcasts fp16, and `result_type` without `promote_to_float_dtype`.
