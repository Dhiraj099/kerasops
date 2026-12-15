# verified@8: implementation record (addendum 2, section 5)

This commit fixes the verifier, its per-op input specs and the sampler **before any verified@8
sample is generated**. Nothing here is changed after sampling starts; any later fix would be a new,
disclosed commit, and results from the earlier version would be kept.

## Sampling (`scripts/generate.py --verified-k 8`, notebook `notebooks/kaggle_verified8.ipynb`)
- 53 Keras ops (`data/tasks_eval_v2.jsonl`), k = 8, thinking off, at most 1,536 new tokens, batch size 4.
- Slot 0: greedy. Slots 1-7: temperature 0.7, top_p 0.95, **top_k off** (top_k=0), no min_p or
  repetition penalty. The registered sampler is T + top_p only, so the model's `generation_config`
  filters (Qwen sets top_k) are switched off rather than left implicit.
- Seeds: before slot s (1..7), `torch.manual_seed(s)` and `torch.cuda.manual_seed_all(s)`, then all 53
  tasks in file order. Every row records slot, seed, temperature, top_p, top_k and any OOM retry.
- Models: the selected adapter (run 2a or run 3, decided by held-out v2) and base `Qwen/Qwen3.5-4B`.

## Verifier (`scripts/op_verifier.py`, specs in `scripts/verifier_specs.py`)
- **Never reads or runs Keras's unit tests.** Input specs were written from each op's public signature
  and docstring (the text in the prompt). The reference is always the backend's own native op.
- **Gate 1:** the usual lint (`op_gate_checks.run_gate1_lint`), plus two checks: the helper must splice
  into the module, and its fallback path must not just call the native op it replaces
  (`native_passthrough`).
- **Then on each backend (numpy, jax, mlx, openvino):**
  - The candidate is spliced into an in-memory copy of `keras/src/ops/<module>.py`, using the same
    splice as `keras_test_grader.py`.
  - With the agnostic path forced on, the public op is compared with the native op:
    - Gate 2: values and shapes.
    - Gate 2, dispatch: with the agnostic path off, the result must equal native. Tests that force the
      agnostic path cannot see a broken native dispatch.
    - Gate 4: output dtypes, on the dtype cases, on every forward case, and in bfloat16 on jax.
    - jax only, Gate 5: `jax.jit` agreement, where the native op jits.
    - jax only, Gate 3: no non-finite gradient where the native gradient is finite.
- **Where the native op is missing or rejects an input:**
  - A backend with no native op at all (NotImplementedError, e.g. openvino `lstsq`) is compared with
    the NumPy backend's native result.
  - A native op that rejects one input (e.g. openvino `meshgrid` with one vector) lets the candidate
    reject it too. If the candidate returns a value instead, it must match NumPy's.
- **Dtype disagreements between backends:** where the backends' native ops disagree on an output
  dtype for the same input (e.g. histogram counts: int64 on numpy, int32 on openvino), there is no
  single contract, so that dtype is not checked anywhere.
- **Selection** (`op_verifier.py select`): the first candidate in slot order 0..7 that passes every gate
  on every backend is graded once by Keras's tests, strictly (`keras_test_grader.py` plus
  `strict_merge.py`). If no candidate passes, the system abstains, which counts as a fail.
  - verified@k for k in {1, 2, 4, 8} is computed from the same run: the accepted slot must be < k.
  - Precision on accepted candidates is reported.
  - All 8 slots' verifier outcomes are kept.
- **Isolation:** the verifier imports Keras from its own clean checkout (`verify_wt`, pinned 5c5480d),
  checked clean before and after each run.
  - This came up during development. The first calibration ran while `keras_test_grader.py` was
    splicing candidates into the shared `keras_wt`, so some "native" references imported someone
    else's helper.
  - Every number below is from the clean checkout.

## Calibration (before any sample; `runs/verifier_calibration_*`)
- **Merged Keras helpers (17 recent-gold ops):** 17/17 accepted.
- **Mutated merged helpers (`mutations_v4.py`):** 54/55 rejected. The one survivor (`exp2`
  without float promotion) is an equivalent program: `exp` of an int tensor already returns floatx.
- **Harness self-check:** the native op used as the candidate passes every op on every backend.
  The one exception is openvino `lstsq`, which has no native op there (`runs/verifier_selfcheck.json`).
- **Changes made during calibration** (recorded in the `verifier_specs.py` docstring):
  - An integer `dtype=` request was dropped for geomspace/logspace, because the merged helper
    deliberately returns float there.
  - i0's input range was widened to [-10, 10].
  - histogram got constant-input and integer-input cases.
  - The cross-backend dtype rule above was added.
- Only merged helpers and synthetic mutants of them were used. No model output and no Keras test
  result informed the specs.
- **Planned, after this commit:** a retrospective check runs the verifier on the existing greedy
  outputs (base 4B, runs 1/2a/2b) and compares it with their Keras-test results. It is reported as
  agreement and precision, and the verifier is not changed in response.

## Retrospective check (after the implementation commit f58fd00; verifier unchanged)
The verifier was run on the earlier greedy answers of base 4B, base 9B and runs 1/2a/2b
(`runs/verifier_retro_*.jsonl`, `runs/verifier_retro_summary.json`) and compared with their strict
Keras-test results:

| | Base 4B | Base 9B | Run 1 | Run 2b | Run 2a |
|---|---:|---:|---:|---:|---:|
| verifier accepts | 1 | 0 | 6 | 11 | 12 |
| Keras tests pass | 1 | 0 | 7 | 12 | 12 |
| both | 1 | 0 | 4 | 9 | 9 |

- **Pooled over 265 answers:** precision 23/30 (77%), recall 23/32, agreement 249/265.
- **Accepted by the verifier but failing Keras's tests (7):** `hypot` (runs 1/2a/2b), `ldexp` (runs 1/2a),
  `vdot` (run 2a) and `logaddexp2` (run 2b). Keras's tests check cases these specs don't cover.
- **Passing Keras's tests but rejected by the verifier (9):**
  - 5 are fallbacks that call the native op they replace (`native_passthrough`): run 1 `empty_like`;
    run 2a `empty_like`, `gcd`, `cross`; run 2b `gcd`.
  - 4 are stricter checks: run 1 `rsqrt` (value at 0), run 1 `rgb_to_grayscale` (integer dtype),
    run 2b `erfc` (integer dtype), run 2b `lcm` (negative inputs).
- **The passthrough finding changes the Keras-op counts**, under "Finding" in docs/RESEARCH_LOG.md
  (`runs/passthrough_audit.md`). Run 2a's `cross` patch is withdrawn.
