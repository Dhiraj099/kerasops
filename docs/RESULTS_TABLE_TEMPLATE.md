# Multi-Run Results Table — Base 4B / Run 1 / Run 2a / Base 9B / Run 2b

*Pinned eval environment: `keras@5c5480d`, `keras-mlx@ccf75b0`, `keras-openvino@89acd6a`. Decoding: greedy (`temperature=0.0`, `enable_thinking=False`, `max_new_tokens=1536`). A Keras op passes only if **every** collected Keras test passes on `numpy`, `jax`, `mlx`, and `openvino` plus Gate 1.*

> **Pre-registered model-selection rule ([`SELECTION_PROTOCOL.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/SELECTION_PROTOCOL.md)):** The final model is chosen by **held-out synthetic `pass@1` (128 tasks)**, with **Adaption AutoScientist win rate** as tie-breaker. **Final selection is pending Runs 2a and 2b.** All runs are reported on all splits; the **32-op clean-queue headline is never used for selection** (avoids selecting on the test set).

## 1. Runs Overview

| Run | Base Model | Dataset | Rows (Distinct Ops) | Adaption Run ID | Status |
| --- | --- | --- | ---: | --- | --- |
| **Run 1** | `Qwen/Qwen3.5-4B` | v2 | 1,494 (510) | `da0f12cb-b9f5-4d6d-9d61-7b368e87760a` | Succeeded & graded; 3/3 rounds; best Adaption win rate **0.6241** (target 0.7) |
| **Run 2a** | `Qwen/Qwen3.5-4B` | v3 | 1,818 (618) | `40f3b0b4-8f63-4a84-95b4-469abb7f5c2d` | Trained (3/3 rounds, Adaption win rate 0.6791; LoRA r32, 3 epochs, lr 1e-4); Kaggle generation and grading in progress |
| **Run 2b** | `Qwen/Qwen3.5-9B` | v3 | 1,818 (618) | `21dffc53-2890-4327-96ef-cdb83908e360` | Trained (3/3 rounds, Adaption win rate 0.6383; LoRA r16, 6 epochs, lr 1e-4); Kaggle generation and grading in progress |

## 2. Pass@1 & Adaption Win Rate Across All Runs

| Split / Metric | Tasks | Base 4B | **Run 1 (4B, v2)** | Run 2a (4B, v3) | Base 9B‡ | Run 2b (9B, v3) | Selected Model |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Held-out synthetic (selection split)**§ | **128** | 0 / 128 (0.0%) | **87 / 128 (68.0%)** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **`eval_queue_clean` (headline)*** | **32** | 0 / 32 (0.0%) | **4 / 32 (12.5%)** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| — `eval_queue_exposed` (`logaddexp`, `logaddexp2`, `arctanh`, `tri`) | 4 | 0 / 4 (0.0%) | 0 / 4 (0.0%) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `eval_queue` (all queue ops) | 36 | 0 / 36 (0.0%) | **4 / 36 (11.1%)** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `eval_recent_gold` (reported separately)† | 17 | 1 / 17 (5.9% — `fabs`) | **3 / 17 (17.6%)** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **All 53 Keras ops** | **53** | 1 / 53 (1.9%) | **7 / 53 (13.2%)** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **Adaption LLM-judge win rate (tie-breaker only)**¶ | — | — | **0.6241** *(3/3)* | `[TBD]` | — | `[TBD]` | `[TBD]` |

*\*Headline clean queue (32 ops; `logsumexp`, `tril`, `triu` kept with partial-overlap note). Never used for model selection.*
*†Reported separately because `hamming` and `hanning` share 59–67% of code tokens with training op `blackman`.*
*‡No 9B base numbers yet: a prior Kaggle run first labeled 9B actually ran 4B (`MODEL` left at 4B; `runs/*base4b_repeat*`) and reproduced the 4B baseline (`0/128` held-out, `99/181` outputs byte-identical).*
*§128 applied-science formula tasks (max code-token overlap with training: 0.46), graded with `scripts/heldout_eval.py` across 5 gates × 4 backends.*
*¶Adaption's LLM judge on its own internal split of our training data; not accuracy and used only as a tie-breaker.*

*Descriptive, not pre-registered:* Mean per-op NumPy Keras test pass rate across the 53 ops rose from **8.0%** (Base 4B) to **56.7%** (Run 1), with **14 ops** passing ≥90% of their NumPy tests while still failing somewhere (e.g., `hypot` 112/114, `ldexp` 68/69).

## 3. Failure-Cause Breakdown

### A. 53 Keras Eval Ops (`tasks_eval_v2.jsonl`)

| Failure Cause | Base 4B | **Run 1 (4B, v2)** | Run 2a (4B, v3) | Base 9B | Run 2b (9B, v3) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Passed all 4 backends + Gate 1 | 1 (`fabs`) | **7** | `[TBD]` | `[TBD]` | `[TBD]` |
| Rambling cut-off at 1,536 tokens | 21 | **0** | `[TBD]` | `[TBD]` | `[TBD]` |
| Invented API paths | 16 | **5** | `[TBD]` | `[TBD]` | `[TBD]` |
| Forbidden / circular imports | 13 *(0/11 rescued in orig-35 ablation)* | **0** | `[TBD]` | `[TBD]` | `[TBD]` |
| Contract (Gate 1) | 0 | **1** | `[TBD]` | `[TBD]` | `[TBD]` |
| Wrong logic / semantic failure | 2 (`empty_like`, `hanning`) | **40** | `[TBD]` | `[TBD]` | `[TBD]` |
| **Total** | **53** | **53** | **53** | **53** | **53** |

### B. 128 Held-Out Applied-Science Synthetic Tasks (`tasks_heldout.jsonl`)

| Failure Cause (Grader Category) | Base 4B | **Run 1 (4B, v2)** | Run 2a (4B, v3) | Base 9B | Run 2b (9B, v3) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Passed all 5 gates × 4 backends | 0 | **87** | `[TBD]` | `[TBD]` | `[TBD]` |
| Forward mismatch (formula / invalid API / shape) | 89 *(all runtime API crashes)* | **26** *(14 formula, 9 API, 1 undef, 1 guard, 1 shape)* | `[TBD]` | `[TBD]` | `[TBD]` |
| Autodiff (JAX Gate 3 boundary guard) | 0 | **10** | `[TBD]` | `[TBD]` | `[TBD]` |
| Dtype promotion (Gate 4) | 0 | **4** | `[TBD]` | `[TBD]` | `[TBD]` |
| Exec / import / syntax error | 30 *(forbidden imports)* | **1** *(syntax)* | `[TBD]` | `[TBD]` | `[TBD]` |
| Contract / Gate 1 lint | 9 | **0** | `[TBD]` | `[TBD]` | `[TBD]` |
| **Total** | **128** | **128** | **128** | **128** | **128** |
