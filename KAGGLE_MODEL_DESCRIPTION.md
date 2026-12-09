# Keras 3 Backend-Agnostic Op Writer (`Qwen3.5` LoRA SFT)

## Overview
PEFT LoRA adapters for `Qwen/Qwen3.5-4B` (and `Qwen/Qwen3.5-9B`) trained on [Adaption AutoScientist](https://docs.adaptionlabs.ai/autoscientist/running-autoscientist/) to write backend-agnostic Keras 3 op fallback helpers (`def _<op_name>(...):`) under `keras/src/ops/`.

- **Selected final model:** `Bond789/kerasops-qwen3.5-4b-lora` (selected run: `[R3]` — Run 2a vs. Run 3 decided by held-out v2 `pass@1`)
- **Hugging Face Dataset & Protocol:** [`Bond789/kerasops-backend-agnostic-ops`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops) ([`SELECTION_PROTOCOL.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/SELECTION_PROTOCOL.md), [`SELECTION_PROTOCOL_ADDENDUM_2.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/SELECTION_PROTOCOL_ADDENDUM_2.md))
- **Pre-registered model-selection rule:** Phase 1 selected Run 2a over Runs 1 and 2b by held-out v1 `pass@1` (`93/128`, committed in `SELECTION_RESULT.md` before any 2a/2b Keras-op result was graded). Under Addendum 2 §3, held-out v1 is retired to diagnostic status and the final model is chosen between **Run 2a and Run 3 only** by **held-out v2 `pass@1` (103 tasks)**, with Adaption win rate only as tie-breaker (`[R3]`). All models are reported on all splits; the **32-op clean-queue headline is never used for selection** (avoids selecting on the test set).
- **Training runs (all SFT LoRA, raw chat mode, augmentation OFF, reasoning OFF; hyperparameters chosen by AutoScientist):**
  - **Run 1 (`da0f12cb…`):** `Qwen/Qwen3.5-4B` on **v2** (`1,494` rows) — 3/3 rounds, win rate **0.6241** (LoRA `r=32`, `alpha=64`, `dropout=0.05` on `q/k/v/o/gate/up/down`, 3 ep, lr `5e-5` cosine, batch 8, loss on answers only).
  - **Run 2a (`40f3b0b4…`):** `Qwen/Qwen3.5-4B` on **v3** (`1,818` rows) — 3/3 rounds, win rate **0.6791** (LoRA `r=32`, 3 ep, lr `1e-4`).
  - **Run 2b (`21dffc53…`):** `Qwen/Qwen3.5-9B` on **v3** (`1,818` rows) — 3/3 rounds, win rate **0.6383** (LoRA `r=16`, 6 ep, lr `1e-4`).
  - **Run 3 (`ac601297…`):** `Qwen/Qwen3.5-4B` fresh LoRA on **v4** (`2,298` rows) — 2/3 rounds, win rate **0.6602** (LoRA `r=32`, 3 ep, lr `1.5e-4`; target `0.7`); final training run per Addendum 2.
- **Win rate vs. evaluation measure:** Adaption's win rate comes from Adaption's LLM judge on each run's own split of our training data—it is **not accuracy** and is used **only as a tie-breaker**. Our evaluation measure is **`pass@1` under the real Keras test suite** (strictly: every collected Keras test on `numpy`, `jax`, `mlx`, and `openvino` plus the 3 TF-referenced image tests and Gate 1).

## Results Summary (Greedy `pass@1`, Strict First; Genuine & TF-Free Alongside)

| Split | Tasks | Base 4B | Run 1 (4B, v2) | Run 2a (4B, v3) | Run 3 (4B, v4) | Base 9B | Run 2b (9B, v3) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Held-out v2 (selection)** | **103** | 8/103 (7.8%) | 94/103 (91.3%) | 88/103 (85.4%) | `[R3]` | 0/103 (0.0%) | 86/103 (83.5%) |
| Held-out v1 (diagnostic) | 128 | 0/128 (0.0%) | 87/128 (68.0%) | 93/128 (72.7%) | `[R3]` | 0/128 (0.0%) | 89/128 (69.5%) |
| **`eval_queue_clean` (headline, strict)*** | **32** | 0/32 · gen 0/32 | 4/32 · gen 4/32 | 6/32 (18.8%) · TF-free 7/32 · gen 5/32 | `[R3]` | 0/32 · gen 0/32 | 7/32 (21.9%) · gen 7/32 |
| `eval_queue` (all queue, incl. 4 exposed) | 36 | 0/36 · gen 0/36 | 4/36 · gen 4/36 | 6/36 (16.7%) · TF-free 7/36 · gen 5/36 | `[R3]` | 0/36 · gen 0/36 | 8/36 (22.2%) · gen 8/36 |
| `eval_recent_gold` (separate) | 17 | 1/17 · gen 1/17 | 3/17 · gen 2/17 | 6/17 (35.3%) · gen 4/17 | `[R3]` | 0/17 · gen 0/17 | 4/17 (23.5%) · gen 3/17 |
| **All 53 Keras ops (strict)** | **53** | 1/53 · gen 1/53 | 7/53 · gen 6/53 | 12/53 (22.6%) · TF-free 13/53 · gen 9/53 | `[R3]` | 0/53 · gen 0/53 | 12/53 (22.6%) · gen 11/53 |
| Adaption LLM-judge win rate (tie-breaker only) | — | — | 0.6241 | 0.6791 | 0.6602 | — | 0.6383 |

*\*Includes `logsumexp`, `tril`, and `triu` (partial overlaps, disclosed). Matched deltas: Run 1/2a/3 vs. Base 4B; Run 2b vs. Base 9B (`+83.5 pp` held-out v2, `+69.5 pp` held-out v1, `+21.9 pp` clean queue, `+22.6 pp` all 53 Keras ops).*

- **Honest reporting on held-out v2:** v2 looks easier than v1 (Run 1 `68.0% → 91.3%`; Base 4B `0/128 → 8/103`), Runs 1 and 2a flip order between v1 and v2, and **no pair of runs differs significantly on either set** (exact McNemar `p` in `0.12–0.87`). Run 1's lead on v2 is reported and not acted on (Run 1 is not a candidate under Addendum 2).
- **Native-passthrough finding:** Our `verified@8` verifier found a blind spot in test-based grading: Keras's tests force the fallback path on, but every test backend also has the native op, so a "fallback" that simply calls the native op passes while implementing nothing. Five greedy passes were flagged (`Run 1`: `empty_like`; `Run 2b`: `gcd`; `Run 2a`: `empty_like`, `gcd`, `cross`). Both strict and genuine counts are reported above. Run 2a's `cross` patch is **withdrawn**; released patches are now **5 Run 2a ops** (`arccosh`, `cdist`, `hsv_to_rgb`, `rsqrt`, `sinc`) **+ the `squareplus` bug fix**.
- **System-level `verified@8` (never headline, never used for selection):** Samples `k=8` candidates (slot 0 greedy; slots 1–7 `T=0.7, top_p=0.95, top_k=0`) and picks the first passing our frozen 4-backend verifier (which never sees Keras's tests). Calibration: **17/17** merged helpers accepted, **54/55** mutants rejected. Retrospective check on 265 greedy answers: precision **23/30 (77%)**, agreement **249/265**. Results: **`[R3]`** (pending).
- **Descriptive, not pre-registered:** Mean per-op NumPy Keras test pass rate (`≥90%` / near-misses): Base 4B `8.0%` (`1/0`) → Run 1 `56.7%` (`21/14`) → Run 2a `59.2%` (`23/11`); Base 9B `6.8%` (`0/0`) → Run 2b `56.7%` (`21/9`); Run 3 `[R3]`.

## Limitations
- **Mixed-dtype promotion & asymmetric boundaries in held-out:** Gate 4 gives every input the same dtype, and outside `domain="any"` Gate 2 checks all-zeros only.
- **Remaining Keras op errors are mostly semantic:** `33` of `41` Run 2a Keras-op failures are wrong logic.
- **Verifier spec coverage:** Known limitations of the frozen `verified@8` specs are documented in `VERIFIER_KNOWN_LIMITATIONS.md`.

## Quick Start (PEFT Inference)

> **Adapter loading note:** Raw Adaption checkpoints use VLM `language_model.*` parameter names. `scripts/test_adapter_path.py` verifies the key-remapping fix end to end on a tiny Qwen3.5 model, `scripts/generate.py` refuses to run if the adapter only partly loads, and notebooks verify base model and LoRA rank before loading.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen3.5-4B"
adapter_id = "Bond789/kerasops-qwen3.5-4b-lora"

tokenizer = AutoTokenizer.from_pretrained(base_id)
model = AutoModelForCausalLM.from_pretrained(
    base_id, torch_dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(model, adapter_id)
model.eval()
```
