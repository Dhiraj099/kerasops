---
base_model: Qwen/Qwen3.5-4B
library_name: peft
license: apache-2.0
language:
- en
tags:
- keras
- keras-3
- backend-agnostic
- code-generation
- lora
- sft
- adaption
- autoscientist
- qwen3.5
pipeline_tag: text-generation
---

# Keras 3 Backend-Agnostic Op Writer (`Qwen3.5` LoRA SFT)

A LoRA adapter for `Qwen/Qwen3.5` (`4B` / `9B`) fine-tuned via [Adaption AutoScientist](https://docs.adaptionlabs.ai/autoscientist/running-autoscientist/) to generate backend-agnostic private helper functions (`def _<op_name>(...):`) for [Keras 3](https://github.com/keras-team/keras/issues/24167) (`keras/src/ops/`).

Every generated helper is evaluated directly inside Keras 3's own unit test suite across **4 backends** (`numpy`, `jax`, `mlx`, `openvino`) with `KERAS_USE_BACKEND_AGNOSTIC_OPS=1`, plus a static AST/convention lint gate (Gate 1) and a **128-task held-out applied-science benchmark**.

## Pre-Registered Model-Selection Rule

> **Selection rule (registered before any trained run completed grading):** The final released model is selected solely by **held-out synthetic `pass@1` (128 tasks)**, with **Adaption AutoScientist win rate** as tie-breaker. All runs (`Run 1`, `Run 2a`, `Run 2b`, plus matched base models `Base 4B` and `Base 9B`) are reported on all splits. The **32-op clean-queue headline is never used for selection**—this avoids selecting on the test set.

## Training Runs (Adaption AutoScientist)

All runs use SFT LoRA in raw chat mode (`original_prompt` / `original_completion`), `train_on_inputs=False`, augmentation OFF (`0`), and reasoning training OFF.

| Run | Base Model | Dataset | Rows (Distinct Ops) | Adaption Run ID | Status / Notes (2026-12-09 09:00 IST) |
| --- | --- | --- | ---: | --- | --- |
| **Run 1** | `Qwen/Qwen3.5-4B` | v2 (`adaption_sft_v2.csv`) | 1,494 (510) | `da0f12cb-b9f5-4d6d-9d61-7b368e87760a` | 2/3 rounds done; Adaption win rate **0.62 (interim)**; due ~11:30 IST |
| **Run 2a** | `Qwen/Qwen3.5-4B` | v3 (`adaption_sft_v3.csv`) | 1,818 (618) | `40f3b0b4…` | Training; due tonight |
| **Run 2b** | `Qwen/Qwen3.5-9B` | v3 (`adaption_sft_v3.csv`) | 1,818 (618) | `21dffc53…` | Training; due tomorrow morning |

### Dataset Summary (v2 → v3)
- **v2 (`1,494` rows, `510` distinct ops):** `984` from-scratch + `510` repair (`34%` repair share), `25.5%` template share (`604` dropped by caps).
- **v3 (`1,818` rows, `618` distinct ops):** v2 + Gemini Run-2 batch (`synth_catalog_gemini_7.py` / `_8.py`, targeting NumPy-API keyword arguments across thinnest families: array creation and integer arithmetic; **108/108 verified** across 4 backends, **12 near-duplicates excluded**). Template share drops to **21%**.

## Evaluation Setup (53 Keras Ops + 128 Held-Out Synthetic Tasks)

- **Headline metric (`eval_queue_clean` — 32 ops):** **`pass@1` / `pass@5`** on 32 clean open queue ops passing Gate 1 and **all** collected Keras unit tests on all 4 backends (`numpy`, `jax`, `mlx`, `openvino`). Never used for model selection.
  - *Partial-overlap note:* `logsumexp`, `tril`, and `triu` have partial technique overlap with training idioms and are retained in the 32-op clean queue with this disclosure.
- **Exposed queue ops (4 ops, excluded from headline and reported in all-36 queue):** `logaddexp`, `logaddexp2`, `arctanh`, and `tri` (8 training functions use the stable log-add-exp identity, 2 use the logit form, and several use `eye`/`band` 2D masks). Training data is kept fixed.
- **All queue ops (`eval_queue` — 36 ops):** `32` clean + `4` exposed.
- **Secondary temporal split (reported separately):** `eval_recent_gold` — 17 ops merged into `keras-team/keras` between `2026-11-04` and `2026-12-07` (reported separately because `hamming` and `hanning` share 59–67% of code tokens with training op `blackman`).
- **Held-out synthetic eval (`data/tasks_heldout.jsonl` — 128 tasks, model-selection split):** 128 applied-science formula tasks (physics, chemistry, finance, statistics, signal processing, geometry, biology), never trained on; max code-token overlap with any training function is **0.46**; graded with `scripts/heldout_eval.py` (5 gates × 4 backends vs. verified reference, with stricter Gate-3 finite-gradient checks).
- **Pinned environment:** `keras@5c5480d` (`2026-12-07`), `keras-mlx@ccf75b0`, `keras-openvino@89acd6a`. Grader calibration: 49/53 merged helpers pass **2,326/2,326** on JAX and **2,318/2,318** on NumPy; **17/17** `eval_recent_gold` pass on all 4 backends.

## Results (All Runs × All Splits)

*Greedy decoding (`temperature=0.0`, `enable_thinking=False`, `max_new_tokens=1536`). Trained runs and Base 9B are pending evaluation (`[TBD]`).*

| Metric / Split | Tasks | Base 4B | Run 1 (4B, v2) | Run 2a (4B, v3) | Base 9B | Run 2b (9B, v3) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`eval_queue_clean` (headline)*** | **32** | **0 / 32 (0.0%)** | `[TBD]` / 32 | `[TBD]` / 32 | `[TBD]` / 32 | `[TBD]` / 32 |
| `eval_queue` (all queue, incl. 4 exposed) | 36 | 0 / 36 (0.0%) | `[TBD]` / 36 | `[TBD]` / 36 | `[TBD]` / 36 | `[TBD]` / 36 |
| `eval_recent_gold` (separate)† | 17 | 1 / 17 (5.9% — `fabs`) | `[TBD]` / 17 | `[TBD]` / 17 | `[TBD]` / 17 | `[TBD]` / 17 |
| **Held-out synthetic (selection split)** | **128** | **0 / 128 (0.0%)** | `[TBD]` / 128 | `[TBD]` / 128 | `[TBD]` / 128 | `[TBD]` / 128 |
| Adaption AutoScientist win rate (tie-breaker) | — | — | **0.62** *(interim, 2/3)* | `[TBD]` | — | `[TBD]` |

*\*Includes `logsumexp`, `tril`, and `triu` (partial overlaps, disclosed). †Reported separately due to `hamming`/`hanning` overlap with `blackman`.*

### Base `Qwen3.5-4B` Failure Breakdown
- **53 Keras eval ops (1/53 passed — `fabs`):** `21` cut off while rambling at 1,536 tokens, `16` invented API paths, `13` forbidden/circular imports, `2` wrong logic, `0` Gate-1-only disqualifications. Import ablation on the original 35-op baseline rescues **0 / 11** (`8` fail on invented API paths, `3` on undefined names).
- **128 held-out applied-science tasks (0/128 passed):** **`89`** crash on invented API paths, **`30`** fail on forbidden imports, **`9`** break the contract; **0** compute a wrong value.

## Verified Keras Patches & Upstream Verifier Findings (`patches/`)

`scripts/make_patches.py` produces idiomatic, ruff-clean Keras patches verified across all 4 backends (flag default and forced on):
- **`sinc` (`patches/sinc.patch`, Claude stand-in):** **26/26** tests passing on all 4 backends, ruff clean.
- **`rsqrt` (`patches/rsqrt.patch`, Claude stand-in):** **22/22** tests passing on all 4 backends, ruff clean.
- **`squareplus` bug fix (`patches/squareplus.patch`):** Fixes integer-input truncation bug in `keras@5c5480d` (`24/24` tests on all 4 backends vs. `5/13` forced-agnostic baseline; `repro_squareplus.py` exits `1 → 0`; torch-only `nn_test.py` tests stubbed via `torchless_nn_test_plugin`).
- **OpenVINO `max`/`min` verifier finding:** Native `keras.ops.max`/`min` on `keras-openvino@89acd6a` ignore `NaN` (`max([1, nan, 3]) == 3.0` vs. `NaN` on NumPy/JAX/MLX).

## Reproduce

```bash
# 1. Train on Adaption (e.g., Run 1 on v2 or Run 2a/2b on v3)
python scripts/adaption_run.py prepare --csv data/adaption_sft_v2.csv --expect-rows 1494
python scripts/adaption_run.py launch --voucher AdaptYourWorld
python scripts/adaption_run.py wait
# For 9B on v3: pass --model Qwen/Qwen3.5-9B --csv data/adaption_sft_v3.csv --expect-rows 1818

# 2. Remap Adaption VLM adapter copy & generate on all 181 tasks (or run kaggle_generate.ipynb)
python scripts/fix_adaption_qwen_adapter.py \
  --input-dir <downloaded_adaption_adapter_dir> \
  --output-dir /kaggle/working/fixed_adapter \
  --target-prefix base_model.model.model.
python scripts/generate.py \
  --tasks data/tasks_r1_all.jsonl \
  --out runs/completions_r1.jsonl \
  --batch-size 4 \
  --adapter /kaggle/working/fixed_adapter

# 3. Grade Keras 53-op suite and 128-task held-out suite across 4 backends
python scripts/keras_test_grader.py grade \
  --repo <path_to_keras_src_at_5c5480d> \
  --ids data/collected_ids.txt \
  --tasks data/tasks_eval_v2.jsonl \
  --completions runs/completions_r1.jsonl \
  --backends numpy,jax,mlx,openvino \
  --out runs/results_r1.jsonl
python scripts/heldout_eval.py grade \
  --tasks data/tasks_heldout.jsonl \
  --completions runs/completions_r1.jsonl \
  --out runs/results_r1_heldout.jsonl
```

## Limitations & Ethical Considerations
- Specialized strictly for Keras 3 backend-agnostic op fallback helpers under `keras/src/ops/`; not intended as a general-purpose coding assistant.
- Generated code should always be executed against the Keras test suite across target backends before merging into production libraries.
