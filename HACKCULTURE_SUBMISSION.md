# HackCulture Submission Draft — The Adaptive Intelligence Challenge

## Project Title
**KerasOps: A Small Open-Weights Model That Makes Adding New ML Hardware Backends Cheaper**

## One-Line Pitch
LoRA fine-tuned `Qwen/Qwen3.5` models trained on Adaption that write verified, backend-agnostic Keras 3 op fallbacks—graded strictly by Keras's own test suite across **4 backends (NumPy, JAX, MLX, OpenVINO)** and two held-out applied-science benchmarks (**v1: 128 tasks**; **v2: 103 tasks**).

## The Problem
Modern ML frameworks are splintering across hardware backends (JAX, PyTorch, MLX for Apple Silicon, OpenVINO for Intel, ONNX Runtime, Paddle). Bringing up a new backend in Keras 3 requires implementing hundreds of operations—unless composable secondary ops have backend-agnostic fallbacks written purely in core `backend.ops.*` primitives (`KERAS_USE_BACKEND_AGNOSTIC_OPS=1`, tracked in `keras-team/keras#24167`).

On our 53-op Keras benchmark, untuned **`Qwen/Qwen3.5-4B` scores 0/32 (0.0%) on the clean unimplemented queue, 0/36 (0.0%) on all queue ops, and 1/17 (5.9%) on recent merged ops** (`fabs` only; **1/53 overall**, genuine **1/53**), and untuned **`Qwen/Qwen3.5-9B` scores 0/53 (0.0%)** (`27` invented API paths, `20` cut off, `3` forbidden imports, `3` wrong logic). Across `Base 4B`'s 52 failures, **50 are Keras-internals knowledge or output-discipline failures**: 21 cut off at 1,536 tokens, 16 invented API paths, 13 forbidden imports, and only 2 logic errors (import ablation on the original 35-op baseline rescues **0 / 11**).

## Findings
Our 4-backend verification harness and frozen `verified@8` verifier surfaced four concrete findings:
1. **Base models fail on Keras internals rather than mathematics:** On held-out v1 (128 tasks), `Base 4B` scores **0/128** (`89` invented API paths, `30` forbidden imports, `9` contract breaks, `0` wrong values) and `Base 9B` scores **0/128** (and **0/103** on held-out v2; `Base 4B` scores **8/103** on v2).
2. **Real bug in merged Keras (`keras@5c5480d`):** `keras.ops.squareplus` truncates integer inputs to `int32` instead of promoting to `float32` under `KERAS_USE_BACKEND_AGNOSTIC_OPS=1` (pristine forced-agnostic pass rate **5/13**). Our verified `patches/squareplus.patch` brings all 4 backends to **24/24** (`repro_squareplus.py` exits `1 → 0`).
3. **OpenVINO `max`/`min` NaN divergence:** Native `keras.ops.max` and `keras.ops.min` on `keras-openvino@89acd6a` ignore `NaN` (`max([1, nan, 3]) == 3.0`), diverging from NumPy, JAX, and MLX.
4. **Native-passthrough blind spot in test-based grading (`runs/passthrough_audit.md`):** Our `verified@8` verifier uncovered a subtle hole in test-based grading: Keras's unit tests force the backend-agnostic fallback path on, but every test backend (`numpy`, `jax`, `mlx`, `openvino`) also has the native op. A generated "fallback" that simply calls `backend.ops.numpy.<op>(...)` therefore passes every Keras test while implementing nothing—and would fail on the exact backend the fallback is meant for. Our verifier's `native_passthrough` lint flagged five earlier greedy passes (`Run 1`: `empty_like`; `Run 2b`: `gcd`; `Run 2a`: `empty_like`, `gcd`, `cross`). We report both **strict Keras-test counts** and **genuine counts** (passes tests AND does its own computation) everywhere below, withdrew Run 2a's `cross` patch (`patches/not_released/cross.patch`), and updated `make_patches.py` to refuse native-passthrough answers.

## Our Approach & How We Used Adaption
1. **Execution-Verified Datasets (v2 → v3 → v4) & Visualize:**
   - **v2 (`1,494` rows, `510` ops, `34%` repair, `25.5%` template share):** 72 real Keras gold rows (temporal split before `2026-11-04`) + 1,422 synthetic rows verified across 5 gates × 4 backends.
   - **v3 (`1,818` rows, `618` ops, `34%` repair, `21%` template share):** v2 + our Run-2 NumPy-API keyword-argument batch (`108/108` verified, `12` near-duplicates excluded) targeting v2's thinnest Visualize families (array creation `84` rows; integer arithmetic `75` rows).
   - **v4 (`2,298` rows, `679` ops, `42.5%` repair):** v3 + `480` new rows (`61×3=183` from `synth_catalog_v4_gemini9.py` + `297` `mutations_v4.py` repairs) designed solely from held-out v1 error analysis (no Keras-op answers used; max overlap with held-out v2 is `0.45`).
   - **Visualize (`data/visualize_v4.csv`, `2,298` rows):** Facets `family`, `data_version`, `kind`, `repair_family`, `source`; charts in `visualize/` (each number checked against the CSV; `visualize/README.md`).
   - **Exposure audit:** 4 queue ops (`logaddexp`, `logaddexp2`, `arctanh`, `tri`) marked exposed and excluded from the **32-op clean headline queue** (`logsumexp`, `tril`, `triu` kept with partial-overlap disclosure).
2. **Adaption AutoScientist (Four Controlled Runs, Raw SFT LoRA, Augmentation OFF, Reasoning OFF):**
   - **Run 1 (`da0f12cb…`):** `Qwen3.5-4B`, v2 (`1,494` rows) — 3/3 rounds, win rate **0.6241** (LoRA `r=32`, `alpha=64`, `dropout=0.05` on `q/k/v/o/gate/up/down`, 3 ep, lr `5e-5` cosine, batch 8, loss on answers only).
   - **Run 2a (`40f3b0b4…`):** `Qwen3.5-4B`, v3 (`1,818` rows) — 3/3 rounds, win rate **0.6791** (LoRA `r=32`, 3 ep, lr `1e-4`).
   - **Run 2b (`21dffc53…`):** `Qwen3.5-9B`, v3 (`1,818` rows) — 3/3 rounds, win rate **0.6383** (LoRA `r=16`, 6 ep, lr `1e-4`).
   - **Run 3 (`ac601297…`):** `Qwen3.5-4B` fresh LoRA, v4 (`2,298` rows) — 2/3 rounds, win rate **0.6602** (LoRA `r=32`, 3 ep, lr `1.5e-4`; target `0.7`); final training run per Addendum 2.
   - `scripts/test_adapter_path.py` verifies our Adaption VLM-to-PEFT adapter key fix end to end, and `scripts/generate.py` refuses to run on partial loads.

## Pre-Registered Model Selection & Results (Greedy `pass@1`)
- **Pre-registered selection ([`SELECTION_PROTOCOL.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/SELECTION_PROTOCOL.md) & [`SELECTION_PROTOCOL_ADDENDUM_2.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/SELECTION_PROTOCOL_ADDENDUM_2.md)):** Phase 1 (committed ~09:08 IST 2026-12-09 before Run 1 finished) selected Run 2a by held-out v1 `pass@1` (`93/128`, `SELECTION_RESULT.md`). Under Addendum 2 §3, held-out v1 is diagnostic and **held-out v2 (103 tasks)** selects between **Run 2a and Run 3 only** (`[R3]`). All models are reported on every split; the **32-op clean-queue headline is never used for selection** (avoids selecting on the test set).
- **Headline counts are strict** (TF-free CI tests plus the 3 TF-referenced image correctness tests re-run with TensorFlow); **TF-free** and **genuine** counts are shown alongside, never instead:
  - **Held-out v2 (103 tasks, Addendum 2 selection):** Base 4B `8/103 (7.8%)`, Run 1 `94/103 (91.3%, +83.5 pp)`, Run 2a `88/103 (85.4%, +77.7 pp)`, Base 9B `0/103 (0.0%)`, Run 2b `86/103 (83.5%, +83.5 pp vs. Base 9B)`, Run 3 `[R3]`, Selected `[R3]`.
  - **Held-out v1 (128 tasks, diagnostic):** Base 4B `0/128 (0.0%)`, Run 1 `87/128 (68.0%)`, Run 2a `93/128 (72.7%)`, Base 9B `0/128 (0.0%)`, Run 2b `89/128 (69.5%, +69.5 pp vs. Base 9B)`, Run 3 `[R3]`.
  - **Clean-queue headline (`eval_queue_clean`, 32 ops, strict):** Base 4B `0/32` (gen `0/32`), Run 1 `4/32 (12.5%)` (gen `4/32`), Run 2a `6/32 (18.8%)` (TF-free `7/32`; gen `5/32`), Base 9B `0/32` (gen `0/32`), Run 2b `7/32 (21.9%, +21.9 pp vs. Base 9B)` (gen `7/32`), Run 3 `[R3]`, Selected `[R3]`.
  - **All queue (`eval_queue`, 36 ops, incl. 4 exposed):** Base 4B `0/36` (gen `0/36`), Run 1 `4/36` (gen `4/36`), Run 2a `6/36 (16.7%)` (TF-free `7/36`; gen `5/36`), Base 9B `0/36` (gen `0/36`), Run 2b `8/36 (22.2%)` (gen `8/36`), Run 3 `[R3]`.
  - **Recent gold (`eval_recent_gold`, 17 ops, separate):** Base 4B `1/17` (gen `1/17`), Run 1 `3/17` (gen `2/17`), Run 2a `6/17 (35.3%)` (gen `4/17`), Base 9B `0/17` (gen `0/17`), Run 2b `4/17 (23.5%)` (gen `3/17`), Run 3 `[R3]`.
  - **All 53 Keras ops (strict):** Base 4B `1/53 (1.9%)` (gen `1/53`), Run 1 `7/53 (13.2%)` (gen `6/53`), Run 2a `12/53 (22.6%)` (TF-free `13/53`; gen `9/53`), Base 9B `0/53 (0.0%)` (gen `0/53`), Run 2b `12/53 (22.6%, +22.6 pp vs. Base 9B)` (gen `11/53`), Run 3 `[R3]`, Selected `[R3]`.
  - **Honest reporting on held-out v2 (`runs/results_heldout_v2_table.md`):** v2 looks easier than v1 (Run 1 `68.0% → 91.3%`; Base 4B `0/128 → 8/103`), Runs 1 and 2a flip order between v1 and v2, and **no pair of runs differs significantly on either set** (exact two-sided McNemar `p` in `0.12–0.87`). Run 1's lead on v2 is reported and not acted on (not a candidate under Addendum 2).
  - **Descriptive, not pre-registered:** Mean per-op NumPy Keras test pass rate (`≥90%` / near-misses): Base 4B `8.0%` (`1/0`), Run 1 `56.7%` (`21/14`), Run 2a `59.2%` (`23/11`), Base 9B `6.8%` (`0/0`), Run 2b `56.7%` (`21/9`), Run 3 `[R3]`.

## System-Level Result: Verified Sampling (`verified@8`)
- **Strictly a system-level result — never the headline and never used for model selection** (`SELECTION_PROTOCOL_ADDENDUM_2.md` §5; greedy `pass@1` stays primary).
- **Method (`VERIFIED8_IMPLEMENTATION.md`):** Sample `k=8` candidates per Keras op (slot 0 greedy; slots 1–7 `T=0.7, top_p=0.95, top_k=0`, seeds `1..7`). Our frozen 4-backend verifier (`scripts/op_verifier.py`, `scripts/verifier_specs.py`, committed before any sample was generated) checks Gate 1 (incl. `native_passthrough`) and Gates 2–5 against each backend's native op—**never touching Keras's unit tests**. The first passing candidate is graded once strictly by Keras's tests (abstention = fail).
- **Calibration & retrospective check:** **17/17** merged helpers accepted, **54/55** mutants rejected; on 265 earlier greedy answers (verifier unchanged), precision **23/30 (77%)** and agreement **249/265**.
- **Results (`verified@k` for `k ∈ {1, 2, 4, 8}`, selected adapter & Base 4B control):** **`[R3]`** (pending).

## Verified Patches & Interactive Tooling
- **Released Keras Patches (`patches/INDEX.md`, ruff-clean, 4 backends default & forced agnostic):** **5 Run 2a queue ops** (`arccosh` `26/26`, `cdist` `80/80`, `hsv_to_rgb` `16/18` TF-free + verified with TF, `rsqrt` `22/22`, `sinc` `26/26`) **+ the hand-written `squareplus` bug fix** (`24/24`). `rgb_to_grayscale` (TF-reference failure) and `cross` (withdrawn: `native_passthrough`) are in `patches/not_released/`.
- **Interactive Tooling:** Self-contained HTML Results Explorer (`explorer/`) and CPU-only **KerasOps Verifier** Gradio Space (`space/`, self-test `5/5`).

## Limitations
- **Mixed-dtype promotion & asymmetric boundaries in held-out:** Gate 4 gives every input the same dtype, and outside `domain="any"` Gate 2 checks all-zeros only.
- **Semantic errors dominate on real Keras ops:** `33` of `41` Run 2a Keras-op failures are wrong logic.
- **Verifier spec coverage:** Known limitations of the frozen `verified@8` specs are cataloged in `VERIFIER_KNOWN_LIMITATIONS.md`.

## Open-Weights & Reproducibility Links
- **Selected Final Model (LoRA):** `Bond789/kerasops-qwen3.5-4b-lora` (selected run: `[R3]`)
- **Hugging Face Dataset & Protocol:** [`Bond789/kerasops-backend-agnostic-ops`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops) ([`SELECTION_PROTOCOL.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/SELECTION_PROTOCOL.md), [`SELECTION_PROTOCOL_ADDENDUM_2.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/SELECTION_PROTOCOL_ADDENDUM_2.md))
- **Hugging Face Verifier Space:** `[TBD: Bond789/... Space URL]`
- **Kaggle 1-Click 4-Backend Reproduction Notebook (`kaggle_reproduce.ipynb`):** `[TBD]`
