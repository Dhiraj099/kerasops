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

- **Selected final model repository:** `[TBD — Bond789/kerasops-qwen3.5-4b-lora or Bond789/kerasops-qwen3.5-9b-lora once Runs 2a and 2b are graded]`
- **Dataset & protocol repository:** [`Bond789/kerasops-backend-agnostic-ops`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops)

Every generated helper is evaluated directly inside Keras 3's own unit test suite across **4 backends** (`numpy`, `jax`, `mlx`, `openvino`) with `KERAS_USE_BACKEND_AGNOSTIC_OPS=1`, plus a static AST/convention lint gate (Gate 1) and a **128-task held-out applied-science benchmark**. A Keras op passes only if **every** collected Keras test passes on all 4 backends plus Gate 1.

## Pre-Registered Model-Selection Rule

> **Selection rule ([`SELECTION_PROTOCOL.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/SELECTION_PROTOCOL.md)):** The final released model is selected solely by **held-out synthetic `pass@1` (128 tasks)**, with **Adaption AutoScientist win rate** as tie-breaker. **The final model has not been chosen yet**—Runs 2a and 2b are still training/pending grading. All runs (`Run 1`, `Run 2a`, `Run 2b`, plus matched base models `Base 4B` and `Base 9B`) are reported on all splits. The **32-op clean-queue headline is never used for selection**—this avoids selecting on the test set. `SELECTION_PROTOCOL.md` was committed to [`Bond789/kerasops-backend-agnostic-ops`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops) around 09:08 IST on 2026-12-09 (while private, to be made public at submission), before Run 1 finished and before any trained-model answer existed.

## Training Runs & Hyperparameters (Adaption AutoScientist)

All runs use SFT LoRA in raw chat mode (`original_prompt` / `original_completion`), augmentation OFF (`0`), and reasoning training OFF.

| Run | Base Model | Dataset | Rows (Distinct Ops) | Adaption Run ID | Status |
| --- | --- | --- | ---: | --- | --- |
| **Run 1** | `Qwen/Qwen3.5-4B` | v2 (`adaption_sft_v2.csv`) | 1,494 (510) | `da0f12cb-b9f5-4d6d-9d61-7b368e87760a` | Succeeded & graded; 3/3 rounds; best Adaption win rate **0.6241** (target 0.7) |
| **Run 2a** | `Qwen/Qwen3.5-4B` | v3 (`adaption_sft_v3.csv`) | 1,818 (618) | `40f3b0b4-8f63-4a84-95b4-469abb7f5c2d` | Trained (3/3 rounds, Adaption win rate 0.6791; LoRA r32, 3 epochs, lr 1e-4); Kaggle generation and grading in progress |
| **Run 2b** | `Qwen/Qwen3.5-9B` | v3 (`adaption_sft_v3.csv`) | 1,818 (618) | `21dffc53-2890-4327-96ef-cdb83908e360` | Trained (3/3 rounds, Adaption win rate 0.6383; LoRA r16, 6 epochs, lr 1e-4); Kaggle generation and grading in progress |

### Run 1 Best Hyperparameters (`runs/run1_adaption_result.json`)
All training hyperparameters below were chosen automatically by **Adaption AutoScientist** across 3 rounds (not manually tuned by us):
- **LoRA:** `r=32`, `alpha=64`, `dropout=0.05` on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` (adapter archive: `161.0 MB`).
- **Optimization:** `3` epochs, learning rate `5e-5` with cosine schedule (`min_lr_ratio=0.1`, `warmup_ratio=0.05`, `weight_decay=0.01`, `max_grad_norm=1.0`), batch size `8`, loss on answers only (`train_on_inputs=False`).
- **Adaption win rate note:** Run 1's **0.6241** win rate comes from Adaption's LLM judge evaluated on its own internal split of our training data—it is **not accuracy** and is used **only as a tie-breaker** under `SELECTION_PROTOCOL.md`. Our evaluation measure is **`pass@1` under the real Keras test suite** (and the 128-task held-out execution benchmark).
- **Adapter loading verification:** `scripts/test_adapter_path.py` checks the adapter key-remapping fix end to end on a tiny Qwen3.5 model, and generation (`scripts/generate.py`) refuses to run if the adapter only partly loads.

## Results So Far (Run 1 Graded; Final Model Selection Pending Runs 2a & 2b)

*Greedy decoding (`temperature=0.0`, `enable_thinking=False`, `max_new_tokens=1536`). Pinned environment: `keras@5c5480d`, `keras-mlx@ccf75b0`, `keras-openvino@89acd6a`. A Keras op passes only if **every** collected Keras test passes on `numpy`, `jax`, `mlx`, and `openvino` plus Gate 1.*

| Metric / Split | Tasks | Base 4B | **Run 1 (4B, v2)** | Run 2a (4B, v3) | Base 9B | Run 2b (9B, v3) | Selected Final Model |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Held-out synthetic (selection metric)** | **128** | 0 / 128 (0.0%) | **87 / 128 (68.0%)** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **`eval_queue_clean` (headline)*** | **32** | 0 / 32 (0.0%) | **4 / 32 (12.5%)** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| — `eval_queue_exposed` (`logaddexp`, `logaddexp2`, `arctanh`, `tri`) | 4 | 0 / 4 (0.0%) | 0 / 4 (0.0%) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `eval_queue` (all queue ops) | 36 | 0 / 36 (0.0%) | **4 / 36 (11.1%)** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `eval_recent_gold` (separate)† | 17 | 1 / 17 (5.9% — `fabs`) | **3 / 17 (17.6%)** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **All 53 Keras ops** | **53** | 1 / 53 (1.9%) | **7 / 53 (13.2%)** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| Adaption LLM-judge win rate (tie-breaker only)‡ | — | — | 0.6241 *(3/3)* | `[TBD]` | — | `[TBD]` | `[TBD]` |

*\*Includes `logsumexp`, `tril`, and `triu` (partial overlaps, disclosed). Never used for model selection. †Reported separately due to `hamming`/`hanning` overlap with `blackman`. ‡Adaption LLM judge on its own split of our data; not accuracy.*

- **Keras ops passed by Run 1 (7/53):** `cdist`, `rgb_to_grayscale`, `rsqrt`, `sinc` (4/32 clean queue); `divide_no_nan`, `empty_like`, `fabs` (3/17 recent gold).
- **Descriptive, not pre-registered:** Averaged over the 53 Keras ops, the share of an op's Keras tests passing on NumPy rises from **8.0%** (Base 4B) to **56.7%** (Run 1), and **14 ops** are near-misses passing at least 90% of their NumPy tests while still failing somewhere (e.g., `hypot` 112/114, `ldexp` 68/69).
- **Failure causes on 53 Keras ops (Base 4B → Run 1):** passed `1 → 7`, invented API paths `16 → 5`, forbidden imports `13 → 0`, cut off while rambling `21 → 0`, contract (Gate 1) `0 → 1`, wrong logic `2 → 40`. Import ablation on the original 35-op baseline rescues **0 / 11**.
- **Failure causes on 128 held-out tasks:** Base 4B **0/128** (`89` invented API paths, `30` forbidden imports, `9` contract breaks, `0` wrong values) → Run 1 **87/128** (`41` failures: `14` formula/algebra/constant errors, `9` invalid `backend.ops` calls, `2` syntax/undefined-name errors, `11` missing/misplaced boundary guards, `4` dtype-promotion errors, `1` shape/keepdims error).
- **Repeat 4B base run note:** A Kaggle baseline run initially labeled as 9B actually ran `Qwen/Qwen3.5-4B` (`MODEL` was left at 4B; archived under `runs/*base4b_repeat*`). It reproduced the 4B baseline exactly (`0/128` held-out, same failure categories, `99/181` outputs byte-identical). Notebooks now assert `TAG` and `MODEL` agree; **there are no 9B base numbers yet**.

## Verified Keras Patches & Upstream Verifier Findings (`patches/`)

`scripts/make_patches.py` produces idiomatic, ruff-clean Keras patches verified across all 4 backends (flag default and forced on):
- **`sinc` (`patches/sinc.patch`, Claude stand-in):** **26/26** tests passing on all 4 backends, ruff clean.
- **`rsqrt` (`patches/rsqrt.patch`, Claude stand-in):** **22/22** tests passing on all 4 backends, ruff clean.
- **`squareplus` bug fix (`patches/squareplus.patch`):** Fixes integer-input truncation bug in `keras@5c5480d` (`24/24` tests on all 4 backends vs. `5/13` forced-agnostic baseline; `repro_squareplus.py` exits `1 → 0`; torch-only `nn_test.py` tests stubbed via `torchless_nn_test_plugin`).
- **OpenVINO `max`/`min` verifier finding:** Native `keras.ops.max`/`min` on `keras-openvino@89acd6a` ignore `NaN` (`max([1, nan, 3]) == 3.0` vs. `NaN` on NumPy/JAX/MLX).

## Limitations

From our Run 1 error analysis (`runs/r1_heldout_error_analysis.md`) and Keras grading:
- **Mixed-dtype promotion is under-tested in held-out:** Gate 4 gives every input the same dtype, so taking dtype from the first argument only is not caught (`24` of `32` multi-input Run-1 answers with this pattern still passed).
- **Mixed boundary points are not tested in held-out:** Outside `domain="any"`, Gate 2 only checks all-zeros as a boundary case, so asymmetric boundary points such as `a=0, b>0` are not exercised.
- **Remaining Keras op errors are mostly semantic:** Run 1 eliminates forbidden imports (`13 → 0`) and rambling cut-offs (`21 → 0`), leaving `40` of `46` Keras op failures in wrong logic / edge-case semantics rather than API syntax.
- Specialized strictly for Keras 3 backend-agnostic op fallback helpers under `keras/src/ops/`; generated code should always be verified against the Keras test suite before upstream use.

## Reproduce

```bash
# 1. Train on Adaption (Run 1 on v2: 1,494 rows; Run 2a/2b on v3: 1,818 rows)
python scripts/adaption_run.py prepare --csv data/adaption_sft_v2.csv --expect-rows 1494
python scripts/adaption_run.py launch --voucher AdaptYourWorld
python scripts/adaption_run.py wait

# 2. Verify adapter key fix & generate on all 181 tasks (or run kaggle_generate.ipynb)
python scripts/test_adapter_path.py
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
