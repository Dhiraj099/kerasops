# Keras 3 Backend-Agnostic Op Writer (`Qwen3.5` LoRA SFT)

## Overview
PEFT LoRA adapters for `Qwen/Qwen3.5-4B` and `Qwen/Qwen3.5-9B` trained on [Adaption AutoScientist](https://docs.adaptionlabs.ai/autoscientist/running-autoscientist/) to write backend-agnostic Keras 3 op fallback helpers (`def _<op_name>(...):`) under `keras/src/ops/`.

- **Pre-registered model-selection rule:** The final released model is chosen by **held-out synthetic `pass@1` (128 tasks)**, with **Adaption AutoScientist win rate** as tie-breaker. All runs are reported on all splits; the **32-op clean-queue headline is never used for selection** (avoids selecting on the test set).
- **Training runs (all SFT LoRA, raw chat mode, `train_on_inputs=False`, augmentation OFF, reasoning OFF):**
  - **Run 1 (`da0f12cb…`):** `Qwen/Qwen3.5-4B` on **v2** (`1,494` rows, `510` ops, `25.5%` template share) — 2/3 rounds done, Adaption win rate **0.62 (interim)**, due ~11:30 IST.
  - **Run 2a (`40f3b0b4…`):** `Qwen/Qwen3.5-4B` on **v3** (`1,818` rows, `618` ops, `21%` template share; v2 + 108/108 verified Run-2 NumPy-API batch, 12 near-dups excluded) — training, due tonight.
  - **Run 2b (`21dffc53…`):** `Qwen/Qwen3.5-9B` on **v3** (`1,818` rows, `618` ops) — training, due tomorrow morning.
- **Evaluation suites (`181` tasks, pinned to `keras@5c5480d`, `keras-mlx@ccf75b0`, `keras-openvino@89acd6a`):**
  - `eval_queue_clean` (**32 ops**, headline; `logsumexp`, `tril`, `triu` kept with partial-overlap note) + `eval_queue_exposed` (**4 ops**: `logaddexp`, `logaddexp2`, `arctanh`, `tri`) = **36 queue ops**; `eval_recent_gold` (**17 ops**, separate).
  - Held-out applied-science synthetic (`data/tasks_heldout.jsonl`, **128 tasks**, max code-token overlap `0.46`, graded by `scripts/heldout_eval.py` across 5 gates × 4 backends).
- **Verified patches (`patches/`):** `sinc` (26/26, stand-in), `rsqrt` (22/22, stand-in), and `squareplus` bug fix (24/24 vs. 5/13 forced-agnostic baseline), all ruff-clean on 4 backends.

## Results Summary (All Runs × All Splits)

| Split | Tasks | Base 4B | Run 1 (4B, v2) | Run 2a (4B, v3) | Base 9B | Run 2b (9B, v3) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`eval_queue_clean` (headline)*** | **32** | **0 / 32 (0.0%)** | `[TBD]` / 32 | `[TBD]` / 32 | `[TBD]` / 32 | `[TBD]` / 32 |
| `eval_queue` (all queue) | 36 | 0 / 36 (0.0%) | `[TBD]` / 36 | `[TBD]` / 36 | `[TBD]` / 36 | `[TBD]` / 36 |
| `eval_recent_gold` (separate) | 17 | 1 / 17 (5.9%) | `[TBD]` / 17 | `[TBD]` / 17 | `[TBD]` / 17 | `[TBD]` / 17 |
| **Held-out synthetic (selection)** | **128** | **0 / 128 (0.0%)** | `[TBD]` / 128 | `[TBD]` / 128 | `[TBD]` / 128 | `[TBD]` / 128 |
| Adaption win rate (tie-breaker) | — | — | **0.62** *(interim)* | `[TBD]` | — | `[TBD]` |

*\*Base 4B on 128 held-out tasks: 0/128 (`89` invented API paths, `30` forbidden imports, `9` contract breaks, `0` wrong values). Base 4B import ablation on original 35 Keras ops rescues `0 / 11`.*

## Quick Start (PEFT Inference)

> **Adapter prefix note:** Raw Adaption checkpoints use VLM `language_model.*` parameter names (required if warm-starting a follow-up Adaption run). For local PEFT inference, run `scripts/fix_adaption_qwen_adapter.py` on a copy first.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen3.5-4B"
adapter_dir = "/kaggle/working/fixed_adapter"

tokenizer = AutoTokenizer.from_pretrained(base_id)
model = AutoModelForCausalLM.from_pretrained(
    base_id, torch_dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(model, adapter_dir)
model.eval()
```

## Reproduce

```bash
# 1. Adaption training (v2: 1,494 rows; v3: 1,818 rows)
python scripts/adaption_run.py prepare --csv data/adaption_sft_v2.csv --expect-rows 1494
python scripts/adaption_run.py launch --voucher AdaptYourWorld
python scripts/adaption_run.py wait

# 2. Adapter prefix remap + Eval generation on all 181 tasks (or run kaggle_generate.ipynb)
python scripts/fix_adaption_qwen_adapter.py \
  --input-dir <downloaded_adaption_adapter_dir> \
  --output-dir /kaggle/working/fixed_adapter \
  --target-prefix base_model.model.model.
python scripts/generate.py \
  --tasks data/tasks_r1_all.jsonl \
  --out runs/completions_r1.jsonl \
  --batch-size 4 \
  --adapter /kaggle/working/fixed_adapter

# 3. 4-backend grading (53 Keras ops + 128 held-out applied-science tasks)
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
