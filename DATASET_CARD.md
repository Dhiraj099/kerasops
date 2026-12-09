---
license: apache-2.0
language:
- en
task_categories:
- text-generation
tags:
- keras
- keras-3
- backend-agnostic
- code-generation
- sft
- repair
- adaption
size_categories:
- 1K<n<10K
---

# Keras 3 Backend-Agnostic Op Fallback Dataset (v2 & v3 + Eval v2 + 128-Task Held-Out Suite)

A curated, 4-backend-verified SFT dataset (**v2: 1,494 rows / 510 ops**; **v3: 1,818 rows / 618 ops**) and dual evaluation suite (**53 Keras ops** + **128 held-out applied-science synthetic tasks**) for training and evaluating models that write backend-agnostic private op helpers (`def _<op_name>(...):`) for [Keras 3](https://github.com/keras-team/keras/issues/24167).

Every synthetic training task and held-out task passed 5 automated verification gates across **4 real Keras 3 backends** (`numpy`, `jax`, `mlx`, `openvino`) on `keras@5c5480d`.

## Dataset Versions (v2 → v3)

| Version | Total Rows | Distinct Target Ops | Template Share | Notes |
| --- | ---: | ---: | ---: | --- |
| **v2** (`adaption_sft_v2.csv`) | **1,494** | **510** | 25.5% (`26%`) | Used for Run 1 (`Qwen3.5-4B`, `da0f12cb…`); `984` from-scratch + `510` repair (`34%` repair share); `604` dropped by caps |
| **v3** (`adaption_sft_v3.csv`) | **1,818** | **618** | **21%** | Used for Run 2a (`Qwen3.5-4B`, `40f3b0b4…`) and Run 2b (`Qwen3.5-9B`, `21dffc53…`); v2 + Run-2 NumPy-API batch (`synth_catalog_gemini_7.py` / `_8.py`: **108/108 verified**, **12 near-duplicates excluded**) |

- **Automated leakage check:** Passed (`no eval op targeted or defined`).
- **Visualize export (`data/visualize_v2.csv`):** Family/feature audit on v2 revealed the thinnest families were array creation (`84` rows) and integer arithmetic (`75` rows), which directly motivated the Run-2 NumPy-API keyword-argument batch (`axis=None`, `keepdims=False`, `dtype=None`, `k=0`, `ddof=0`, `data_format`) in v3.

### v2 Source Breakdown (`1,494` rows) + v3 Addition (`+324` rows)

| Source | Rows | Notes |
| --- | ---: | --- |
| `gold_keras_commit` | 72 | 36 merged Keras 3 backend-agnostic ops (from-scratch + repair) |
| `seed` | 30 | Hand-authored seed tasks (`scripts/synth_catalog_seed.py`) |
| `template` | 381 | Programmatic compositions (`127/139` verified) |
| `gemini_1`–`gemini_3` (Batch 1) | 579 | Elementwise special functions, reductions, shape/layout, NN ops (`193/197` verified, 5 near-dups excluded) |
| `gemini_4`–`gemini_6` (Batch 2) | 432 | Array creation with `dtype`, integer arithmetic, offset/axis, `data_format` image, small linalg (`144/145` verified, 10 near-dups excluded) |
| **v2 Subtotal** | **1,494** | **510 unique target ops** |
| `gemini_7`–`gemini_8` (Run-2 Batch) | +324 | NumPy-API keyword-argument utilities (`axis`, `keepdims`, `dtype`, `k`, `ddof`, `data_format`); **108/108 verified**, **12 near-dups excluded** |
| **v3 Total** | **1,818** | **618 unique target ops (21% template share)** |

### Schema (`data/adaption_sft_v2.csv` / `v3`)
Prepared for Adaption AutoScientist raw chat mode (`data_format="chat"`, `column_mapping={"prompt": "original_prompt", "completion": "original_completion"}`):
- `original_prompt`: System rules, Keras 3 backend-agnostic op specification, signature, and (for repair rows) buggy draft + verifier failure trace.
- `original_completion`: Concise `<spec>...</spec>` block followed by a single `def _<op_name>(...):` Python code block.

## Pre-Registered Model-Selection Rule & Evaluation Suites (181 Tasks)

> **Model selection:** The final released model is chosen by **held-out synthetic `pass@1` (128 tasks)**, with **Adaption AutoScientist win rate** as tie-breaker. All runs (`Run 1`, `Run 2a`, `Run 2b`) are reported on all splits; the **32-op clean-queue headline is never used for selection** (to avoid selecting on the test set).

### 1. Keras Test-Suite Eval (`data/tasks_eval_v2.jsonl` — 53 Tasks)
- **`eval_queue_clean` (32 ops — Headline Metric, Base 4B = 0/32):** Clean open queue ops not yet merged at `keras@5c5480d` (`logsumexp`, `tril`, and `triu` kept with partial-overlap disclosure).
- **`eval_queue_exposed` (4 ops — Excluded from Headline, Base 4B = 0/4):** `numpy.logaddexp`, `numpy.logaddexp2`, `numpy.arctanh`, and `numpy.tri`.
- **`eval_queue` (36 ops — All Queue Ops, Base 4B = 0/36):** `32` clean + `4` exposed.
- **`eval_recent_gold` (17 ops — Reported Separately, Base 4B = 1/17):** Ops merged `2026-11-04` to `2026-12-07` (`hamming`/`hanning` share 59–67% code tokens with training op `blackman`).

### 2. Held-Out Applied-Science Synthetic Eval (`data/tasks_heldout.jsonl` — 128 Tasks, Selection Split)
- **Domain:** 128 applied-science formula tasks (physics, chemistry, finance, statistics, signal processing, geometry, biology), never trained on; max code-token overlap with any training function is **0.46**.
- **Grader (`scripts/heldout_eval.py`):** 5 gates × 4 backends vs. each task's verified reference; Gate 3 flags any non-finite gradient where the verified reference's gradient is finite.
- **Base `Qwen3.5-4B` baseline:** **0 / 128 (0.0%)** — `89` crash on invented API paths, `30` fail on forbidden imports, `9` break the contract; **0** compute a wrong value.

## Near-Duplicate & Exposure Audit

- **Excluded before builds:** 15 tasks in v2 (`NEAR_DUPLICATE_EXCLUDE`) + 12 additional near-duplicates excluded when adding the Run-2 batch to v3.
- **v1.4/v1.5 exposure audit (training data fixed; 4 eval ops marked exposed):**
  - Stable log-add-exp identity (`8` training functions) → `logaddexp`, `logaddexp2` exposed (`logsumexp` partial overlap, disclosed).
  - Logit form (`2` training functions) → `arctanh` exposed.
  - `eye` / `band` 2D mask construction → `tri` exposed (`tril`, `triu` partial overlaps, disclosed).
  - `asinh_over_x` and `inv_gudermannian` call `arcsinh`/`arctanh` directly (API mentions only, no implementation leakage).

## Verified Patches & Verifier Findings (`patches/`)

- **`sinc` (`patches/sinc.patch`, Claude stand-in):** 26/26 tests passing on all 4 backends, ruff clean.
- **`rsqrt` (`patches/rsqrt.patch`, Claude stand-in):** 22/22 tests passing on all 4 backends, ruff clean.
- **`squareplus` fix (`patches/squareplus.patch`):** 24/24 tests on all 4 backends vs. 5/13 forced-agnostic baseline on `keras@5c5480d` (`repro_squareplus.py` exits `1 → 0`; torch-only `nn_test.py` tests stubbed via `torchless_nn_test_plugin`).
- **OpenVINO `max`/`min` finding:** Native `keras.ops.max`/`min` on `keras-openvino@89acd6a` ignore `NaN`.

## Reproduce

```bash
# Train on Adaption (v2: 1,494 rows; v3: 1,818 rows)
python scripts/adaption_run.py prepare --csv data/adaption_sft_v2.csv --expect-rows 1494
python scripts/adaption_run.py launch --voucher AdaptYourWorld
python scripts/adaption_run.py wait

# Generate on all 181 eval tasks (or run kaggle_generate.ipynb)
python scripts/fix_adaption_qwen_adapter.py \
  --input-dir <downloaded_adaption_adapter_dir> \
  --output-dir /kaggle/working/fixed_adapter \
  --target-prefix base_model.model.model.
python scripts/generate.py \
  --tasks data/tasks_r1_all.jsonl \
  --out runs/completions_r1.jsonl \
  --batch-size 4 \
  --adapter /kaggle/working/fixed_adapter

# Grade Keras 53-op suite and 128-task held-out suite across 4 backends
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