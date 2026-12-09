# Multi-Run Results Table Template — Base 4B / Run 1 / Run 2a / Base 9B / Run 2b

*Pinned eval environment: `keras@5c5480d`, `keras-mlx@ccf75b0`, `keras-openvino@89acd6a`. Decoding: greedy (`temperature=0.0`, `enable_thinking=False`, `max_new_tokens=1536`).*

> **Pre-registered model-selection rule:** The final model is chosen by **held-out synthetic `pass@1` (128 tasks)**, with **Adaption AutoScientist win rate** as tie-breaker. All runs are reported on all splits; the **32-op clean-queue headline is never used for selection** (it avoids selecting on the test set).

## 1. Runs Overview (Status as of 2026-12-09 09:35 IST)

| Run | Base Model | Dataset | Rows (Distinct Ops) | Adaption Run ID | Status |
| --- | --- | --- | ---: | --- | --- |
| **Run 1** | `Qwen/Qwen3.5-4B` | v2 | 1,494 (510) | `da0f12cb-b9f5-4d6d-9d61-7b368e87760a` | Succeeded 09:14 IST; 3/3 rounds; best win rate **0.6241** (target 0.7) |
| **Run 2a** | `Qwen/Qwen3.5-4B` | v3 | 1,818 (618) | `40f3b0b4…` | Training; due tonight |
| **Run 2b** | `Qwen/Qwen3.5-9B` | v3 | 1,818 (618) | `21dffc53…` | Training; due tomorrow morning |

## 2. Pass@1 & Adaption Win Rate Across All Runs

| Split / Metric | Tasks | Base 4B | Run 1 (4B, v2) | Run 2a (4B, v3) | Base 9B | Run 2b (9B, v3) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`eval_queue_clean` (headline)*** | **32** | **0 / 32 (0.0%)** | `[TBD]` / 32 | `[TBD]` / 32 | `[TBD]` / 32 | `[TBD]` / 32 |
| `eval_queue` (all queue, incl. 4 exposed)† | 36 | 0 / 36 (0.0%) | `[TBD]` / 36 | `[TBD]` / 36 | `[TBD]` / 36 | `[TBD]` / 36 |
| `eval_recent_gold` (reported separately)‡ | 17 | 1 / 17 (5.9% — `fabs`) | `[TBD]` / 17 | `[TBD]` / 17 | `[TBD]` / 17 | `[TBD]` / 17 |
| **Held-out synthetic (selection split)**§ | **128** | **0 / 128 (0.0%)** | `[TBD]` / 128 | `[TBD]` / 128 | `[TBD]` / 128 | `[TBD]` / 128 |
| **Adaption win rate (tie-breaker)** | — | — | **0.62** *(interim, 2/3)* | `[TBD]` | — | `[TBD]` |

*\*Headline clean queue (32 ops; `logsumexp`, `tril`, `triu` kept with partial-overlap note). Never used for model selection.*
*†Includes 4 exposed ops (`logaddexp`, `logaddexp2`, `arctanh`, `tri`).*
*‡Reported separately because `hamming` and `hanning` share 59–67% of code tokens with training op `blackman`.*
*§128 applied-science formula tasks (max code-token overlap with training: 0.46), graded with `scripts/heldout_eval.py` across 5 gates × 4 backends.*

## 3. Failure-Cause Breakdown

### A. 53 Keras Eval Ops (`tasks_eval_v2.jsonl`)

| Failure Cause | Base 4B | Run 1 (4B, v2) | Run 2a (4B, v3) | Base 9B | Run 2b (9B, v3) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Passed all 4 backends + Gate 1 | 1 (`fabs`) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| Rambling cut-off at 1,536 tokens | 21 | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| Invented API paths | 16 | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| Forbidden / circular imports | 13 *(0/11 rescued in orig-35 ablation)* | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| Wrong logic / numerical or shape failure | 2 (`empty_like`, `hanning`) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| Gate-1-only disqualification | 0 | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **Total** | **53** | **53** | **53** | **53** | **53** |

### B. 128 Held-Out Applied-Science Synthetic Tasks (`tasks_heldout.jsonl`)

| Failure Cause | Base 4B | Run 1 (4B, v2) | Run 2a (4B, v3) | Base 9B | Run 2b (9B, v3) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Passed all 5 gates × 4 backends | 0 | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| Invented API paths | 89 | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| Forbidden imports | 30 | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| Contract breaks (Gate 1 / signature / guard) | 9 | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| Wrong value / numerical or autodiff failure | 0 | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **Total** | **128** | **128** | **128** | **128** | **128** |
