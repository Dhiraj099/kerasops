# HackCulture Submission Draft — The Adaptive Intelligence Challenge

## Project Title
**KerasOps: A Small Open-Weights Model That Makes Adding New ML Hardware Backends Cheaper**

## One-Line Pitch
LoRA fine-tuned `Qwen/Qwen3.5` models trained on Adaption that write verified, backend-agnostic Keras 3 op fallbacks—graded directly by Keras's own test suite across **4 backends (NumPy, JAX, MLX, OpenVINO)** and a **128-task held-out applied-science benchmark**.

## The Problem
Modern ML frameworks are splintering across hardware backends (JAX, PyTorch, MLX for Apple Silicon, OpenVINO for Intel, ONNX Runtime, Paddle). Bringing up a new backend in Keras 3 requires implementing hundreds of operations—unless composable secondary ops have backend-agnostic fallbacks written purely in core `backend.ops.*` primitives (`KERAS_USE_BACKEND_AGNOSTIC_OPS=1`, tracked in `keras-team/keras#24167`).

On our 53-op Keras benchmark, untuned **`Qwen/Qwen3.5-4B` scores 0/32 (0.0%) on the clean unimplemented queue, 0/36 (0.0%) on all queue ops, and 1/17 (5.9%) on recent merged ops** (`fabs` only; **1/53 overall**). Across all 53 tasks, **50 of 52 failures are Keras-internals knowledge or output-discipline failures**: 21 rambling answers cut off at 1,536 tokens, 16 invented internal API paths, 13 forbidden/circular imports, and only 2 logic errors (import ablation on the original 35-op baseline rescues **0 / 11**).

## Findings
Before evaluating any trained model, our 4-backend verification harness surfaced three concrete findings. First, the untuned base model fails on Keras internals rather than mathematics: on the 128-task held-out applied-science benchmark, `Qwen/Qwen3.5-4B` scores **0/128**, with **89** crashes on invented API paths, **30** forbidden-import errors, **9** contract breaks, and **0** wrong-value computations. Second, our verifier uncovered a real bug in merged Keras (`keras@5c5480d`): `keras.ops.squareplus` truncates integer inputs to `int32` instead of promoting to `float32` under `KERAS_USE_BACKEND_AGNOSTIC_OPS=1` (pristine forced-agnostic pass rate **5/13**), and our verified `patches/squareplus.patch` brings all 4 backends to **24/24** (`repro_squareplus.py` exits `1 → 0`, with torch-only `nn_test.py` tests stubbed via `torchless_nn_test_plugin`). Third, native `keras.ops.max` and `keras.ops.min` on `keras-openvino@89acd6a` ignore `NaN` (`max([1, nan, 3]) == 3.0`), diverging from NumPy, JAX, and MLX.

## Our Approach & How We Used Adaption
1. **Execution-Verified Datasets (v2 → v3):**
   - **v2 (`1,494` rows, `510` distinct ops, `25.5%` template share, `34%` repair share):** Grounded in 72 real Keras gold rows (temporal split before `2026-11-04`) + 1,422 synthetic rows verified across 5 gates × 4 real Keras backends.
   - **v3 (`1,818` rows, `618` distinct ops, `21%` template share):** v2 + our Run-2 NumPy-API keyword-argument batch (`axis`, `keepdims`, `dtype`, `k`, `ddof`, `data_format`) targeting our thinnest v2 families identified via Visualize (array creation: 84 rows; integer arithmetic: 75 rows) — **108/108 verified** on 4 backends, **12 near-duplicates excluded**.
   - Following a code-level exposure audit (8 training functions using the stable log-add-exp identity, 2 using the logit form, and `eye`/`band` 2D masks), we kept the training data fixed and marked 4 queue ops (`logaddexp`, `logaddexp2`, `arctanh`, `tri`) as exposed, leaving a **32-op clean headline queue** (`logsumexp`, `tril`, `triu` kept with partial-overlap disclosure).
2. **Adaption AutoScientist & Visualize (Three Controlled Runs):**
   - All runs use SFT LoRA in raw chat mode (`original_prompt` / `original_completion`), **augmentation OFF (`0`)**, and **reasoning training OFF**:
     - **Run 1 (`da0f12cb…`):** `Qwen/Qwen3.5-4B` on v2 (`1,494` rows) — succeeded & graded (3/3 rounds, best Adaption LLM-judge win rate **0.6241**, target `0.7`). AutoScientist selected LoRA `r=32`, `alpha=64`, `dropout=0.05` on `q/k/v/o/gate/up/down`, `3` epochs, lr `5e-5` cosine, batch size `8`, and `train_on_inputs=False`.
     - **Run 2a (`40f3b0b4…`):** `Qwen/Qwen3.5-4B` on v3 (`1,818` rows) — trained (3/3 rounds, Adaption win rate 0.6791; LoRA r32, 3 epochs, lr 1e-4); Kaggle generation and grading in progress.
     - **Run 2b (`21dffc53…`):** `Qwen/Qwen3.5-9B` on v3 (`1,818` rows) — trained (3/3 rounds, Adaption win rate 0.6383; LoRA r16, 6 epochs, lr 1e-4); Kaggle generation and grading in progress.
   - `scripts/test_adapter_path.py` verifies our Adaption VLM-to-PEFT adapter key fix end to end on a tiny Qwen3.5 model, and `scripts/generate.py` refuses to run if the adapter only partly loads.

## Pre-Registered Model Selection & Run 1 Results
- **Pre-registered model-selection rule ([`SELECTION_PROTOCOL.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/SELECTION_PROTOCOL.md)):** The final released model is chosen by **held-out synthetic `pass@1` (128 tasks)**, with **Adaption AutoScientist win rate** as tie-breaker. **The final model has not been chosen yet** (Runs 2a and 2b are pending). All runs are reported on all splits; the **32-op clean-queue headline is never used for selection**—this avoids selecting on the test set. `SELECTION_PROTOCOL.md` was committed to [`Bond789/kerasops-backend-agnostic-ops`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops) around 09:08 IST on 2026-12-09 (while private, to be made public at submission), before Run 1 finished and before any trained-model answer existed.
- **Grader calibration (`keras@5c5480d`, `keras-mlx@ccf75b0`, `keras-openvino@89acd6a`):** 49/53 merged helpers pass **2,326/2,326 tests on JAX** and **2,318/2,318 on NumPy**; **17/17** `eval_recent_gold` merged helpers pass on all 4 backends. A Keras op passes only if **every** collected Keras test passes on `numpy`, `jax`, `mlx`, and `openvino` plus Gate 1.
- **Run 1 Results (4B, v2; final selected model `[TBD]` pending Runs 2a & 2b):**
  - **Held-out synthetic (128 tasks, selection metric):** Base 4B **0/128 (0.0%)** → **Run 1: 87/128 (68.0%)** *(Run 2a: `[TBD]`, Base 9B: `[TBD]`, Run 2b: `[TBD]`, Selected: `[TBD]`)*.
  - **Clean-queue headline (`eval_queue_clean`, 32 ops):** Base 4B **0/32 (0.0%)** → **Run 1: 4/32 (12.5%)** (`cdist`, `rgb_to_grayscale`, `rsqrt`, `sinc`) *(Selected: `[TBD]`)*.
  - **All queue (`eval_queue`, 36 ops, incl. 4 exposed):** Base 4B **0/36 (0.0%)** → **Run 1: 4/36 (11.1%)** (`0/4` exposed).
  - **Recent gold (`eval_recent_gold`, 17 ops, separate):** Base 4B **1/17 (5.9%)** → **Run 1: 3/17 (17.6%)** (`divide_no_nan`, `empty_like`, `fabs`).
  - **All 53 Keras ops:** Base 4B **1/53 (1.9%)** → **Run 1: 7/53 (13.2%)** *(Selected: `[TBD]`)*.
  - **Adaption LLM-judge win rate (tie-breaker only, not accuracy):** Run 1 **0.6241** (evaluated by Adaption's LLM judge on its own split of our training data).
  - **Descriptive, not pre-registered:** Mean per-op NumPy Keras test pass rate across the 53 ops rose from **8.0%** to **56.7%**, with **14 near-misses** passing ≥90% of their NumPy tests (e.g., `hypot` 112/114, `ldexp` 68/69).
  - **Repeat 4B base run note:** A Kaggle baseline run initially labeled 9B actually ran `Qwen/Qwen3.5-4B` (`MODEL` left at 4B; `runs/*base4b_repeat*`) and reproduced the 4B baseline exactly (`0/128` held-out, `99/181` outputs byte-identical); there are **no 9B base numbers yet**.
- **Verified Keras Patches (`patches/`, ruff-clean, 4 backends default & forced agnostic):** `sinc` (**26/26**) and `rsqrt` (**22/22**) validate the patch pipeline with stand-in helpers written by Claude (regenerated from the single selected model's passing outputs once final selection finishes), alongside the verified `squareplus` bug fix (**24/24**).
- **Interactive Tooling:** Self-contained HTML Results Explorer (`explorer/`) and a CPU-only **KerasOps Verifier** Gradio Space (`space/`, self-test 5/5) for 10–16s live Gate-1 + NumPy/JAX verification.

## Limitations
- **Mixed-dtype promotion is under-tested in held-out:** Gate 4 gives every input the same dtype, so reading dtype only from the first argument is not tested (`24` of `32` such multi-input Run-1 answers passed).
- **Mixed boundary points are not tested in held-out:** Outside `domain="any"`, Gate 2 only checks all-zeros as a boundary case, so asymmetric boundaries like `a=0, b>0` are untested.
- **Remaining Keras op errors are mostly semantic:** Run 1 eliminates forbidden imports (`13 → 0`) and rambling cut-offs (`21 → 0`), leaving `40` of `46` remaining Keras op failures in wrong logic.

## Open-Weights & Reproducibility Links
- **Selected Final Model (LoRA):** `[TBD — Bond789/kerasops-qwen3.5-4b-lora or Bond789/kerasops-qwen3.5-9b-lora]`
- **Hugging Face Dataset & Protocol:** [`Bond789/kerasops-backend-agnostic-ops`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops) ([`SELECTION_PROTOCOL.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/SELECTION_PROTOCOL.md))
- **Hugging Face Verifier Space:** `[TBD: Bond789/... Space URL]`
- **Kaggle 1-Click 4-Backend Reproduction Notebook (`kaggle_reproduce.ipynb`):** `[TBD]`
