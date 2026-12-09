# HackCulture Submission Draft — The Adaptive Intelligence Challenge

## Project Title
**KerasOps: A Small Open-Weights Model That Makes Adding New ML Hardware Backends Cheaper**

## One-Line Pitch
LoRA fine-tuned `Qwen/Qwen3.5` models trained on Adaption that write verified, backend-agnostic Keras 3 op fallbacks—graded directly by Keras's own test suite across **4 backends (NumPy, JAX, MLX, OpenVINO)** and a **128-task held-out applied-science benchmark**.

## The Problem
Modern ML frameworks are splintering across hardware backends (JAX, PyTorch, MLX for Apple Silicon, OpenVINO for Intel, ONNX Runtime, Paddle). Bringing up a new backend in Keras 3 requires implementing hundreds of operations—unless composable secondary ops have backend-agnostic fallbacks written purely in core `backend.ops.*` primitives (`KERAS_USE_BACKEND_AGNOSTIC_OPS=1`, tracked in `keras-team/keras#24167`).

On our 53-op Keras benchmark, untuned **`Qwen/Qwen3.5-4B` scores 0/32 (0.0%) on the clean unimplemented queue, 0/36 (0.0%) on all queue ops, and 1/17 (5.9%) on recent merged ops** (`fabs` only; **1/53 overall**). Across all 53 tasks, **50 of 52 failures are Keras-internals knowledge or output-discipline failures**: 21 rambling answers cut off at 1,536 tokens, 16 invented internal API paths, 13 forbidden/circular imports, and only 2 logic errors (import ablation on the original 35-op baseline rescues **0 / 11**). On our **128-task held-out applied-science benchmark**, `Base 4B` scores **0/128 (0.0%)**: `89` crash on invented API paths, `30` on forbidden imports, `9` break the contract, and **0** compute a wrong value.

## Our Approach & How We Used Adaption
1. **Execution-Verified Datasets (v2 → v3):**
   - **v2 (`1,494` rows, `510` distinct ops, `25.5%` template share, `34%` repair share):** Grounded in 72 real Keras gold rows (temporal split before `2026-11-04`) + 1,422 synthetic rows verified across 5 gates × 4 real Keras backends.
   - **v3 (`1,818` rows, `618` distinct ops, `21%` template share):** v2 + our Run-2 NumPy-API keyword-argument batch (`axis`, `keepdims`, `dtype`, `k`, `ddof`, `data_format`) targeting our thinnest v2 families identified via Visualize (array creation: 84 rows; integer arithmetic: 75 rows) — **108/108 verified** on 4 backends, **12 near-duplicates excluded**.
   - Following a code-level exposure audit (8 training functions using the stable log-add-exp identity, 2 using the logit form, and `eye`/`band` 2D masks), we kept the training data fixed and marked 4 queue ops (`logaddexp`, `logaddexp2`, `arctanh`, `tri`) as exposed, leaving a **32-op clean headline queue** (`logsumexp`, `tril`, `triu` kept with partial-overlap disclosure).
2. **Adaption AutoScientist & Visualize (Three Controlled Runs):**
   - All runs use SFT LoRA in raw chat mode (`original_prompt` / `original_completion`), `train_on_inputs=False`, **augmentation OFF (`0`)**, and **reasoning training OFF**:
     - **Run 1 (`da0f12cb…`):** `Qwen/Qwen3.5-4B` on v2 (`1,494` rows) — 2/3 rounds done, Adaption win rate **0.62 (interim)**.
     - **Run 2a (`40f3b0b4…`):** `Qwen/Qwen3.5-4B` on v3 (`1,818` rows).
     - **Run 2b (`21dffc53…`):** `Qwen/Qwen3.5-9B` on v3 (`1,818` rows).
   - Built `fix_adaption_qwen_adapter.py` to normalize Adaption's VLM LoRA prefixes onto standard Hugging Face PEFT keys on a separate copy for open-weight release.

## Pre-Registered Model Selection, Benchmarks & Verified Patches
- **Pre-registered model-selection rule:** The final released model is chosen by **held-out synthetic `pass@1` (128 tasks)**, with **Adaption AutoScientist win rate** as tie-breaker. All runs (`Run 1`, `Run 2a`, `Run 2b`, plus matched bases `Base 4B` and `Base 9B`) are reported on all splits; the **32-op clean-queue headline is never used for selection**—this avoids selecting on the test set.
- **Grader calibration (`keras@5c5480d`, `keras-mlx@ccf75b0`, `keras-openvino@89acd6a`):** 49/53 merged helpers pass **2,326/2,326 tests on JAX** and **2,318/2,318 on NumPy**; **17/17** `eval_recent_gold` merged helpers pass on all 4 backends.
- **Summary of Splits (all runs reported once grading completes):**
  - **Headline (`eval_queue_clean`, 32 ops):** Base 4B **0/32** → Run 1 `[TBD]/32`, Run 2a `[TBD]/32`, Base 9B `[TBD]/32`, Run 2b `[TBD]/32`.
  - **All queue (`eval_queue`, 36 ops):** Base 4B **0/36** → Run 1 `[TBD]/36`, Run 2a `[TBD]/36`, Base 9B `[TBD]/36`, Run 2b `[TBD]/36`.
  - **Recent gold (`eval_recent_gold`, 17 ops, separate):** Base 4B **1/17** (`fabs`) → Run 1 `[TBD]/17`, Run 2a `[TBD]/17`, Base 9B `[TBD]/17`, Run 2b `[TBD]/17`.
  - **Held-out applied-science synthetic (`tasks_heldout.jsonl`, 128 ops, selection split, max overlap `0.46`):** Base 4B **0/128** → Run 1 `[TBD]/128`, Run 2a `[TBD]/128`, Base 9B `[TBD]/128`, Run 2b `[TBD]/128`.
- **Verified Keras Patches (`patches/`, ruff-clean, 4 backends default & forced agnostic):**
  - `sinc` (**26/26**) and `rsqrt` (**22/22**): patch pipeline validated with stand-in helpers written by Claude (regenerated from the single selected model's passing outputs once graded).
  - **`squareplus` bug fix (`24/24` vs. `5/13` forced-agnostic baseline on `keras@5c5480d`):** Fixes a real upstream integer-truncation bug surfaced by our verifier (`repro_squareplus.py` exits `1 → 0` on all 4 backends; torch-only `nn_test.py` tests stubbed via `torchless_nn_test_plugin`).
- **Second Upstream Verifier Finding:** Native `keras.ops.max`/`min` on `keras-openvino@89acd6a` ignore `NaN` (`max([1, nan, 3]) == 3.0`), diverging from NumPy, JAX, and MLX.
- **Interactive Tooling:** Self-contained HTML Results Explorer (`explorer/`) and a CPU-only **KerasOps Verifier** Gradio Space (`space/`, self-test 5/5) for 10–16s live Gate-1 + NumPy/JAX verification.

## Open-Weights & Reproducibility Links
- **Hugging Face Model (Selected Final LoRA + Merged):** `[TBD]`
- **Hugging Face Dataset (v2 + v3 + Eval v2 + 128 Held-Out):** `[TBD]`
- **Hugging Face Verifier Space:** `[TBD]`
- **Kaggle 1-Click 4-Backend Reproduction Notebook (`kaggle_reproduce.ipynb`):** `[TBD]`
