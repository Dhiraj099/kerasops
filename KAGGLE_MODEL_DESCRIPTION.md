# Keras 3 Backend-Agnostic Op Writer (`Qwen3.5` LoRA SFT)

## Overview
PEFT LoRA adapters for `Qwen/Qwen3.5-4B` and `Qwen/Qwen3.5-9B` trained on [Adaption AutoScientist](https://docs.adaptionlabs.ai/autoscientist/running-autoscientist/) to write backend-agnostic Keras 3 op fallback helpers (`def _<op_name>(...):`) under `keras/src/ops/`.

- **Selected final model:** `[TBD — Bond789/kerasops-qwen3.5-4b-lora or Bond789/kerasops-qwen3.5-9b-lora once Runs 2a and 2b are graded]`
- **Hugging Face Dataset & Protocol:** [`Bond789/kerasops-backend-agnostic-ops`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops) ([`SELECTION_PROTOCOL.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/SELECTION_PROTOCOL.md))
- **Pre-registered model-selection rule:** The final released model is chosen by **held-out synthetic `pass@1` (128 tasks)**, with **Adaption AutoScientist win rate** as tie-breaker. **Final selection is pending Runs 2a and 2b.** All runs are reported on all splits; the **32-op clean-queue headline is never used for selection** (avoids selecting on the test set). `SELECTION_PROTOCOL.md` was committed to [`Bond789/kerasops-backend-agnostic-ops`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops) around 09:08 IST on 2026-12-09 (while private, to be made public at submission), before Run 1 finished and before any trained-model answer existed.
- **Training runs (all SFT LoRA, raw chat mode, augmentation OFF, reasoning OFF):**
  - **Run 1 (`da0f12cb…`):** `Qwen/Qwen3.5-4B` on **v2** (`1,494` rows, `510` ops) — succeeded & graded (3/3 rounds, best Adaption win rate **0.6241**, target `0.7`). AutoScientist chose LoRA `r=32`, `alpha=64`, `dropout=0.05` on `q/k/v/o/gate/up/down`, `3` epochs, lr `5e-5` cosine, batch size `8`, and loss on answers only (`train_on_inputs=False`); all hyperparameters were chosen by AutoScientist, not manually by us (`runs/run1_adaption_result.json`).
  - **Run 2a (`40f3b0b4…`):** `Qwen/Qwen3.5-4B` on **v3** (`1,818` rows, `618` ops, `21%` template share) — trained (3/3 rounds, Adaption win rate 0.6791; LoRA r32, 3 epochs, lr 1e-4); Kaggle generation and grading in progress.
  - **Run 2b (`21dffc53…`):** `Qwen/Qwen3.5-9B` on **v3** (`1,818` rows, `618` ops) — trained (3/3 rounds, Adaption win rate 0.6383; LoRA r16, 6 epochs, lr 1e-4); Kaggle generation and grading in progress.
- **Win rate vs. evaluation measure:** Adaption's win rate (`0.6241`) comes from Adaption's LLM judge on its own split of our training data—it is **not accuracy** and is used **only as a tie-breaker**. Our evaluation measure is **`pass@1` under the real Keras test suite** (passing requires **every** collected Keras test on `numpy`, `jax`, `mlx`, and `openvino` plus Gate 1).

## Results Summary (Run 1 Graded; Final Model Selection Pending Runs 2a & 2b)

| Split | Tasks | Base 4B | **Run 1 (4B, v2)** | Run 2a (4B, v3) | Base 9B | Run 2b (9B, v3) | Selected Model |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Held-out synthetic (selection)** | **128** | 0 / 128 (0.0%) | **87 / 128 (68.0%)** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **`eval_queue_clean` (headline)*** | **32** | 0 / 32 (0.0%) | **4 / 32 (12.5%)** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `eval_queue` (all queue, incl. 4 exposed) | 36 | 0 / 36 (0.0%) | **4 / 36 (11.1%)** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `eval_recent_gold` (separate) | 17 | 1 / 17 (5.9%) | **3 / 17 (17.6%)** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **All 53 Keras ops** | **53** | 1 / 53 (1.9%) | **7 / 53 (13.2%)** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| Adaption LLM-judge win rate (tie-breaker only)† | — | — | 0.6241 *(3/3)* | `[TBD]` | — | `[TBD]` | `[TBD]` |

*\*Includes `logsumexp`, `tril`, and `triu` (partial overlaps, disclosed). †Adaption LLM judge on its own split of our data; not accuracy.*

- **Descriptive, not pre-registered:** Mean per-op NumPy Keras test pass rate across the 53 ops rose from **8.0%** to **56.7%**, with **14 near-misses** passing ≥90% of their NumPy tests (e.g., `hypot` 112/114, `ldexp` 68/69).
- **Repeat 4B base run note:** A Kaggle baseline run initially labeled 9B actually ran `Qwen/Qwen3.5-4B` (`MODEL` left at 4B; `runs/*base4b_repeat*`) and reproduced the 4B baseline exactly (`0/128` held-out, same failure categories, `99/181` outputs byte-identical). There are **no 9B base numbers yet**.

## Limitations
- **Mixed-dtype promotion is under-tested in held-out:** Gate 4 gives every input the same dtype (`24` of `32` multi-input Run-1 answers that read dtype only from the first argument still passed).
- **Mixed boundary points are not tested in held-out:** Outside `domain="any"`, Gate 2 only checks all-zeros, so asymmetric boundaries like `a=0, b>0` are untested.
- **Remaining Keras op errors are mostly semantic:** Run 1 eliminates forbidden imports (`13 → 0`) and rambling cut-offs (`21 → 0`), leaving `40` of `46` Keras op failures as wrong logic.

## Quick Start (PEFT Inference)

> **Adapter loading note:** Raw Adaption checkpoints use VLM `language_model.*` parameter names (required if warm-starting a follow-up Adaption run). `scripts/test_adapter_path.py` checks the adapter key-remapping fix end to end on a tiny Qwen3.5 model, and generation (`scripts/generate.py`) refuses to run if the adapter only partly loads.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen3.5-4B"
adapter_id = "Bond789/kerasops-qwen3.5-4b-lora"  # or -9b-lora if Run 2b is selected

tokenizer = AutoTokenizer.from_pretrained(base_id)
model = AutoModelForCausalLM.from_pretrained(
    base_id, torch_dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(model, adapter_id)
model.eval()
```
