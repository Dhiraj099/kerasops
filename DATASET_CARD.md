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

- **Dataset repository:** [`Bond789/kerasops-backend-agnostic-ops`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops)
- **Selected final model repository:** `[TBD — Bond789/kerasops-qwen3.5-4b-lora or Bond789/kerasops-qwen3.5-9b-lora once Runs 2a and 2b are graded]`

Every synthetic training task and held-out task passed 5 automated verification gates across **4 real Keras 3 backends** (`numpy`, `jax`, `mlx`, `openvino`) on `keras@5c5480d`.

## Dataset Versions (v2 → v3)

| Version | Total Rows | Distinct Target Ops | Template Share | Notes |
| --- | ---: | ---: | ---: | --- |
| **v2** (`adaption_sft_v2.csv`) | **1,494** | **510** | 25.5% (`26%`) | Used for Run 1 (`Qwen3.5-4B`, `da0f12cb…`); `984` from-scratch + `510` repair (`34%` repair share); `604` dropped by caps |
| **v3** (`adaption_sft_v3.csv`) | **1,818** | **618** | **21%** | Used for Run 2a (`Qwen3.5-4B`, `40f3b0b4…`) and Run 2b (`Qwen3.5-9B`, `21dffc53…`); `1,200` from-scratch + `618` repair (`34%`); adds Run-2 NumPy-API batch (`synth_catalog_gemini_7/8.py`: **108/108 verified**, **12 near-duplicates excluded**) |

- **Automated leakage check:** Passed across eval v1, eval v2, and held-out names (`no eval op targeted or defined`).
- **Visualize export (`data/visualize_v2.csv`):** Family/feature audit on v2 identified the thinnest families as array creation (`84` rows) and integer arithmetic (`75` rows), motivating the Run-2 batch in v3.

### Source Breakdown (`1,494` v2 → `1,818` v3)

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

## Pre-Registered Model-Selection Rule & Run 1 Benchmark Results

> **Model selection ([`SELECTION_PROTOCOL.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/SELECTION_PROTOCOL.md)):** The final released model is chosen by **held-out synthetic `pass@1` (128 tasks)**, with **Adaption AutoScientist win rate** as tie-breaker. **Final model selection is pending Runs 2a and 2b.** All runs are reported on all splits; the **32-op clean-queue headline is never used for selection** (avoids selecting on the test set). `SELECTION_PROTOCOL.md` was committed to [`Bond789/kerasops-backend-agnostic-ops`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops) around 09:08 IST on 2026-12-09 (while private, to be made public at submission), before Run 1 finished and before any trained-model answer existed.

A Keras op passes only if **every** collected Keras test passes on all 4 backends (`numpy`, `jax`, `mlx`, `openvino`) plus Gate 1:
- **Held-out synthetic (`data/tasks_heldout.jsonl`, 128 tasks, selection metric; max code-token overlap `0.46`):** Base 4B **0/128 (0.0%)** → **Run 1: 87/128 (68.0%)** (Runs 2a/2b & Base 9B: `[TBD]`).
- **Clean queue (`eval_queue_clean`, 32 ops, headline; `logsumexp`, `tril`, `triu` kept with partial-overlap disclosure):** Base 4B **0/32 (0.0%)** → **Run 1: 4/32 (12.5%)** (`cdist`, `rgb_to_grayscale`, `rsqrt`, `sinc`).
- **All queue (`eval_queue`, 36 ops, incl. 4 exposed: `logaddexp`, `logaddexp2`, `arctanh`, `tri`):** Base 4B **0/36 (0.0%)** → **Run 1: 4/36 (11.1%)** (`0/4` exposed).
- **Recent gold (`eval_recent_gold`, 17 ops, separate due to `hamming`/`hanning` overlap with `blackman`):** Base 4B **1/17 (5.9%)** → **Run 1: 3/17 (17.6%)** (`divide_no_nan`, `empty_like`, `fabs`).
- **All 53 Keras ops:** Base 4B **1/53 (1.9%)** → **Run 1: 7/53 (13.2%)**.
- **Descriptive, not pre-registered:** Mean per-op NumPy Keras test pass rate across the 53 ops rose from **8.0%** to **56.7%**, with **14 near-misses** passing at least 90% of their NumPy tests (e.g., `hypot` 112/114, `ldexp` 68/69).
- **Repeat 4B base run note:** A Kaggle baseline run first labeled 9B actually ran `Qwen/Qwen3.5-4B` (`MODEL` left at 4B; `runs/*base4b_repeat*`) and reproduced the 4B baseline exactly (`0/128` held-out, same failure categories, `99/181` outputs byte-identical). There are **no 9B base numbers yet**.

## Limitations

- **Mixed-dtype promotion is under-tested in held-out:** Gate 4 gives every input the same dtype, so reading dtype only from the first argument is not tested (`24` of `32` such multi-input Run-1 answers passed).
- **Mixed boundary points are not tested in held-out:** Outside `domain="any"`, Gate 2 tests all-zeros as the only boundary point, leaving asymmetric boundaries such as `a=0, b>0` untested.
- **Semantic errors dominate on real Keras ops:** Once Run 1 eliminates forbidden imports (`13 → 0`) and rambling cut-offs (`21 → 0`), `40` of `46` remaining Keras op failures are semantic (`wrong logic`).

## Verified Patches & Verifier Findings (`patches/`)

- **`sinc` (`patches/sinc.patch`, Claude stand-in):** 26/26 tests passing on all 4 backends, ruff clean.
- **`rsqrt` (`patches/rsqrt.patch`, Claude stand-in):** 22/22 tests passing on all 4 backends, ruff clean.
- **`squareplus` fix (`patches/squareplus.patch`):** 24/24 tests on all 4 backends vs. 5/13 forced-agnostic baseline on `keras@5c5480d` (`repro_squareplus.py` exits `1 → 0`; torch-only `nn_test.py` tests stubbed via `torchless_nn_test_plugin`).
- **OpenVINO `max`/`min` finding:** Native `keras.ops.max`/`min` on `keras-openvino@89acd6a` ignore `NaN`.