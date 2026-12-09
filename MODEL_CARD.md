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

A LoRA adapter for `Qwen/Qwen3.5-4B` fine-tuned via [Adaption AutoScientist](https://docs.adaptionlabs.ai/autoscientist/running-autoscientist/) to generate backend-agnostic private helper functions (`def _<op_name>(...):`) for [Keras 3](https://github.com/keras-team/keras/issues/24167) (`keras/src/ops/`).

- **Selected final model repository:** `Bond789/kerasops-qwen3.5-4b-lora` (selected run: `[R3]` — Run 2a vs. Run 3 decided by held-out v2 `pass@1`)
- **Dataset & protocol repository:** [`Bond789/kerasops-backend-agnostic-ops`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops)

Every generated helper is evaluated directly inside Keras 3's own unit test suite across **4 backends** (`numpy`, `jax`, `mlx`, `openvino`) with `KERAS_USE_BACKEND_AGNOSTIC_OPS=1` (strictly, including TensorFlow-referenced image tests re-run with TensorFlow installed), plus a static AST/convention lint gate (Gate 1) and two held-out applied-science benchmarks (**held-out v1: 128 tasks**; **held-out v2: 103 tasks**). A Keras op passes only if **every** collected Keras test passes on all 4 backends plus Gate 1.

## Pre-Registered Model-Selection Rule

> **Selection rule ([`SELECTION_PROTOCOL.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/SELECTION_PROTOCOL.md) & [`SELECTION_PROTOCOL_ADDENDUM_2.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/SELECTION_PROTOCOL_ADDENDUM_2.md)):**
> - **Phase 1 (`SELECTION_PROTOCOL.md`, committed ~09:08 IST 2026-12-09 before Run 1 finished):** Among Runs 1, 2a, and 2b, Run 2a was selected by **held-out v1 `pass@1`** (`93/128` vs. `87/128` and `89/128`; `SELECTION_RESULT.md`, committed before any 2a/2b Keras-op result was graded).
> - **Phase 2 (`SELECTION_PROTOCOL_ADDENDUM_2.md` §3, final selection):** Because held-out v1's error analysis shaped the v4 dataset, v1 is retired to **diagnostic** status. The final released model is chosen between **Run 2a and Run 3 only** by **held-out v2 `pass@1` (103 tasks, 5 gates × 4 backends)**, with Adaption win rate only as tie-breaker. Final selection: **`[R3]`**.
> - All 6 models (`Base 4B`, `Base 9B`, `Run 1`, `Run 2a`, `Run 2b`, `Run 3`) are reported on every split. The **32-op clean-queue headline is never used for selection** (avoids selecting on the test set).

## Training Runs & Hyperparameters (Adaption AutoScientist)

All runs use SFT LoRA in raw chat mode (`original_prompt` / `original_completion`), augmentation OFF (`0`), and reasoning training OFF. All hyperparameters were chosen automatically by **Adaption AutoScientist** (not manually tuned by us).

| Run | Base Model | Dataset | Rows | Adaption Run ID | Result (AutoScientist) |
| --- | --- | --- | ---: | --- | --- |
| **Run 1** | `Qwen/Qwen3.5-4B` | v2 (`adaption_sft_v2.csv`) | 1,494 | `da0f12cb-b9f5-4d6d-9d61-7b368e87760a` | 3/3 rounds; win rate **0.6241** (LoRA `r=32`, `alpha=64`, `dropout=0.05` on `q/k/v/o/gate/up/down`, 3 ep, lr `5e-5` cosine, batch 8, loss on answers only) |
| **Run 2a** | `Qwen/Qwen3.5-4B` | v3 (`adaption_sft_v3.csv`) | 1,818 | `40f3b0b4-8f63-4a84-95b4-469abb7f5c2d` | 3/3 rounds; win rate **0.6791** (LoRA `r=32`, 3 ep, lr `1e-4`); Phase 1 winner |
| **Run 2b** | `Qwen/Qwen3.5-9B` | v3 (`adaption_sft_v3.csv`) | 1,818 | `21dffc53-2890-4327-96ef-cdb83908e360` | 3/3 rounds; win rate **0.6383** (LoRA `r=16`, 6 ep, lr `1e-4`) |
| **Run 3** | `Qwen/Qwen3.5-4B` | v4 (`adaption_sft_v4.csv`) | 2,298 | `ac601297-09c4-4d1e-a620-27028f0a2935` | 2/3 rounds; win rate **0.6602** (LoRA `r=32`, 3 ep, lr `1.5e-4`; target `0.7`); final training run per Addendum 2 |

- **Adaption win rate note:** Win rates come from Adaption's LLM judge on each run's own internal split of our training data—they are **not accuracy**, are not directly comparable across different datasets, and are used **only as a tie-breaker**. Our evaluation measure is **`pass@1` under the real Keras test suite** and held-out execution benchmarks.
- **Adapter loading verification:** `scripts/test_adapter_path.py` checks the adapter key-remapping fix end to end on a tiny Qwen3.5 model, `scripts/generate.py` refuses to run if the adapter only partly loads, and notebooks select the adapter by run name and verify its base model and LoRA rank before loading.

## Results (Greedy `pass@1`, All Models)

*Greedy decoding (`temperature=0.0`, `enable_thinking=False`, `max_new_tokens=1536`). Pinned environment: `keras@5c5480d`, `keras-mlx@ccf75b0`, `keras-openvino@89acd6a`. **Headline Keras-op counts are strict** (TF-free CI tests plus the 3 TensorFlow-referenced image correctness tests re-run with TensorFlow). **Genuine counts** (passes strict Keras tests AND does its own computation without calling the native op) and **TF-free counts** are shown alongside, never instead. Deltas are matched to each model's own base (`4B` vs. `Base 4B`; `9B` vs. `Base 9B`).*

### 4B Model Family (Matched to `Base 4B`)

| Split | Tasks | Base 4B | Run 1 (4B, v2) | Run 2a (4B, v3) | Run 3 (4B, v4) | Selected (`[R3]`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Held-out v2 (Addendum 2 selection)** | **103** | 8/103 (7.8%) | 94/103 (91.3%, +83.5 pp) | 88/103 (85.4%, +77.7 pp) | `[R3]` | `[R3]` |
| Held-out v1 (diagnostic) | 128 | 0/128 (0.0%) | 87/128 (68.0%, +68.0 pp) | 93/128 (72.7%, +72.7 pp) | `[R3]` | `[R3]` |
| **`eval_queue_clean` (headline, strict)*** | **32** | 0/32 (0.0%) · gen 0/32 | 4/32 (12.5%) · gen 4/32 | 6/32 (18.8%) · TF-free 7/32 · gen 5/32 | `[R3]` | `[R3]` |
| — `eval_queue_exposed` (`logaddexp`, `logaddexp2`, `arctanh`, `tri`) | 4 | 0/4 (0.0%) · gen 0/4 | 0/4 (0.0%) · gen 0/4 | 0/4 (0.0%) · gen 0/4 | `[R3]` | `[R3]` |
| `eval_queue` (all queue, strict) | 36 | 0/36 (0.0%) · gen 0/36 | 4/36 (11.1%) · gen 4/36 | 6/36 (16.7%) · TF-free 7/36 · gen 5/36 | `[R3]` | `[R3]` |
| `eval_recent_gold` (separate, strict)† | 17 | 1/17 (5.9%) · gen 1/17 | 3/17 (17.6%) · gen 2/17 | 6/17 (35.3%) · gen 4/17 | `[R3]` | `[R3]` |
| **All 53 Keras ops (strict)** | **53** | 1/53 (1.9%) · gen 1/53 | 7/53 (13.2%) · gen 6/53 | 12/53 (22.6%) · TF-free 13/53 · gen 9/53 | `[R3]` | `[R3]` |
| Adaption LLM-judge win rate (tie-breaker only) | — | — | 0.6241 | 0.6791 | 0.6602 | `[R3]` |

### 9B Model Family (Matched to `Base 9B`)

| Split | Tasks | Base 9B | Run 2b (9B, v3) | Δ vs. Base 9B |
| --- | ---: | ---: | ---: | ---: |
| **Held-out v2 (103)** | **103** | 0/103 (0.0%) | 86/103 (83.5%) | +83.5 pp |
| Held-out v1 (128, diagnostic) | 128 | 0/128 (0.0%) | 89/128 (69.5%) | +69.5 pp |
| **`eval_queue_clean` (headline, strict)*** | **32** | 0/32 (0.0%) · gen 0/32 | 7/32 (21.9%) · gen 7/32 | +21.9 pp |
| — `eval_queue_exposed` | 4 | 0/4 (0.0%) · gen 0/4 | 1/4 (25.0%) · gen 1/4 | +25.0 pp |
| `eval_queue` (all queue, strict) | 36 | 0/36 (0.0%) · gen 0/36 | 8/36 (22.2%) · gen 8/36 | +22.2 pp |
| `eval_recent_gold` (separate, strict)† | 17 | 0/17 (0.0%) · gen 0/17 | 4/17 (23.5%) · gen 3/17 | +23.5 pp |
| **All 53 Keras ops (strict)** | **53** | 0/53 (0.0%) · gen 0/53 | 12/53 (22.6%) · gen 11/53 | +22.6 pp |
| Adaption LLM-judge win rate (tie-breaker only) | — | — | 0.6383 | — |

*\*Includes `logsumexp`, `tril`, and `triu` (partial overlaps, disclosed). Never used for model selection. †Reported separately due to `hamming`/`hanning` overlap with `blackman`. Note: `Base 9B` is now fully graded (`0/128` held-out v1, `0/103` held-out v2, `0/53` Keras ops: `27` invented API paths, `20` cut off, `3` forbidden imports, `3` wrong logic); an earlier mislabeled Kaggle run (`runs/*base4b_repeat*`) had left `MODEL` at 4B and reproduced Base 4B (`99/181` outputs byte-identical).*

### Honest Reporting on Held-Out v2 & Statistical Significance (`runs/results_heldout_v2_table.md`)
- **v2 looks easier than v1:** Run 1 rises from `68.0%` (`87/128`) on v1 to `91.3%` (`94/103`) on v2, and Base 4B rises from `0/128` (`0.0%`) to `8/103` (`7.8%`).
- **Rank reversal and statistical noise:** Runs 1 and 2a flip order between v1 (`87` vs. `93`) and v2 (`94` vs. `88`), and **no pair of trained runs differs significantly on either set** (exact two-sided McNemar test: on v1, `r2a vs r1` `11/5 p=0.21`, `r2a vs r2b` `17/13 p=0.58`, `r1 vs r2b` `17/19 p=0.87`; on v2, `r2a vs r1` `6/12 p=0.24`, `r2a vs r2b` `12/10 p=0.83`, `r1 vs r2b` `14/6 p=0.12`).
- **Protocol rule 4:** Run 1's lead on held-out v2 (`94/103` vs. Run 2a's `88/103`) and Run 2b's higher clean-queue score (`7/32` vs. Run 2a's `6/32` strict / `5/32` genuine) are reported transparently and **not acted on**: Run 1 is not a candidate under Addendum 2 (selection is strictly Run 2a vs. Run 3 on held-out v2).

### Finding: Native-Passthrough Blind Spot in Test-Based Grading (`runs/passthrough_audit.md`)
Our `verified@8` verifier uncovered a subtle blind spot in test-based grading of Keras backend-agnostic fallbacks. Keras's unit tests force the backend-agnostic path on (`KERAS_USE_BACKEND_AGNOSTIC_OPS=1`), but every backend used to run those tests (`numpy`, `jax`, `mlx`, `openvino`) also provides the native op. Consequently, a generated "fallback" that simply calls `backend.ops.numpy.<op>(...)` passes every Keras unit test while implementing nothing—and would fail on the exact hardware backend that lacks the native op. Our verifier's `native_passthrough` lint caught five such greedy passes across our earlier runs: Run 1 `empty_like`; Run 2b `gcd`; and Run 2a `empty_like`, `gcd`, and `cross` (`cross` pads 2-vectors itself and then calls native `cross`). Above, we report both strict Keras-test counts and genuine counts (passes strict Keras tests AND does its own computation). Selection is unaffected because held-out synthetic ops have no native op to call. Run 2a's `cross` patch has been **withdrawn** (`patches/not_released/cross.patch`), and `scripts/make_patches.py` now refuses native-passthrough answers.

### Failure Causes & Descriptive Diagnostics (`RUN_COMPARISON.md`)
- **Failure causes on 53 Keras ops (`Base 4B / Run 1 / Run 2a / Base 9B / Run 2b / Run 3`):** passed (strict) `1 / 7 / 12 / 0 / 12 / [R3]`; invented API paths `16 / 5 / 5 / 27 / 7 / [R3]`; forbidden imports `13 / 0 / 0 / 3 / 0 / [R3]`; cut off `21 / 0 / 1 / 20 / 1 / [R3]`; undefined names `0 / 0 / 2 / 0 / 4 / [R3]`; contract (Gate 1) `0 / 1 / 0 / 0 / 0 / [R3]`; wrong logic `2 / 40 / 33 / 3 / 29 / [R3]`.
- **Descriptive, not pre-registered:** Mean per-op NumPy Keras test pass rate (`≥90%` / near-misses): Base 4B `8.0%` (`1` / `0`) → Run 1 `56.7%` (`21` / `14`) → Run 2a `59.2%` (`23` / `11`); Base 9B `6.8%` (`0` / `0`) → Run 2b `56.7%` (`21` / `9`); Run 3 `[R3]`.

## System-Level Result: Verified Sampling (`verified@8`)

> **Important:** `verified@8` is a **system-level result**, **never the headline** and **never used for model selection** (greedy `pass@1` remains the primary model metric; `SELECTION_PROTOCOL_ADDENDUM_2.md` §5).

- **Method (`VERIFIED8_IMPLEMENTATION.md`):** On the 53 real Keras ops, generate `k=8` candidates (slot 0 greedy; slots 1–7 at `T=0.7`, `top_p=0.95`, `top_k=0`, seeds `1..7`, max 1,536 tokens). A frozen verifier (`scripts/op_verifier.py`, `scripts/verifier_specs.py`, committed before any sample was generated) checks candidates in slot order `0..7` using Gate 1 lint (incl. splice + `native_passthrough`) and Gates 2–5 on `numpy`, `jax`, `mlx`, and `openvino` against each backend's native op—**never reading or running Keras's unit tests**. The first candidate passing all gates on all 4 backends is graded once strictly by Keras's tests; abstention counts as fail.
- **Calibration (before any sample; `runs/verifier_calibration_summary.json`):** **17/17** merged `eval_recent_gold` helpers accepted; **54/55** mutated helpers rejected (the single survivor, `exp2` without float promotion, is an equivalent program).
- **Retrospective check (265 greedy answers, verifier unchanged; `runs/verifier_retro_summary.json`):** Precision **23/30 (77%)**, recall `23/32`, agreement **249/265** (7 accepted-but-fails-Keras across `hypot`, `ldexp`, `vdot`, `logaddexp2`; 9 passes-Keras-but-rejected: 5 `native_passthrough` + 4 stricter checks).
- **Results (`verified@k` for `k ∈ {1, 2, 4, 8}`, selected adapter & Base 4B control):** **`[R3]`** (pending).

## Verified Keras Patches & Upstream Findings (`patches/INDEX.md`)

`scripts/make_patches.py` produces idiomatic, ruff-clean Keras patches verified across all 4 backends (flag default and forced on):
- **Released Run 2a patches (5 ops, greedy `pass@1`; pending `[R3]` if Run 3 is selected):** `arccosh` (`26/26`), `cdist` (`80/80`), `hsv_to_rgb` (`16/18` TF-free, also verified with TensorFlow), `rsqrt` (`22/22`), `sinc` (`26/26`, one unused variable removed for ruff F841).
- **Withdrawn / not released (`patches/not_released/`):** Run 2a's `rgb_to_grayscale` (failed TF-reference test: drops channel axis) and `cross` (withdrawn: `native_passthrough`).
- **`squareplus` bug fix (`patches/squareplus.patch`, hand-written):** Fixes integer-input truncation bug in `keras@5c5480d` (`24/24` on all 4 backends vs. `5/13` forced-agnostic baseline; `repro_squareplus.py` exits `1 → 0`).
- **OpenVINO `max`/`min` finding:** Native `keras.ops.max`/`min` on `keras-openvino@89acd6a` ignore `NaN` (`max([1, nan, 3]) == 3.0` vs. `NaN` on NumPy/JAX/MLX).

## Limitations
- **Mixed-dtype promotion & asymmetric boundaries in held-out:** Gate 4 gives every input the same dtype, and outside `domain="any"` Gate 2 checks all-zeros as the only boundary point.
- **Remaining Keras op errors are mostly semantic:** Fine-tuning eliminates forbidden imports and nearly all cut-offs, leaving `33` of `41` Run 2a Keras-op failures in wrong logic.
- **Verifier spec coverage:** The frozen `verified@8` verifier has `23/30` retrospective precision; edge cases missed by its docstring-derived specs are cataloged in `VERIFIER_KNOWN_LIMITATIONS.md`.
- Specialized strictly for Keras 3 backend-agnostic op fallback helpers under `keras/src/ops/`; generated code should always be verified against the Keras test suite before upstream use.

## Reproduce

```bash
# 1. Train on Adaption AutoScientist (raw mode, SFT LoRA; run 3 on v4 = 2,298 rows)
python scripts/adaption_run.py prepare --csv data/adaption_sft_v4.csv --expect-rows 2298 --state state_v4_4b.json
python scripts/adaption_run.py launch --voucher <YOUR_VOUCHER_CODE> --state state_v4_4b.json
python scripts/adaption_run.py wait --state state_v4_4b.json --out adapter_r3.tar.bin

# 2. Generate on Kaggle (T4 x2): the adapter-key fix, model/rank checks and HF upload are built in
#    kaggle_batch_r3.ipynb (Keras ops + held-out v1 + held-out v2), kaggle_batch_hv2_4b/9b.ipynb,
#    kaggle_verified8.ipynb (verified@8 sampling); locally: scripts/test_adapter_path.py checks the key fix
python scripts/generate.py --tasks data/tasks_r3_all.jsonl --out runs/completions_r3.jsonl \
  --adapter /kaggle/working/fixed_adapter_r3 --batch-size 4

# 3. Grade: held-out v2 first (selection), then the Keras ops (strict) and held-out v1
scripts/grade_hv2.sh runs_r3.zip r3_hv2 r3
python scripts/select_addendum2.py --r2a runs/results_r2a_hv2.jsonl --r3 runs/results_r3_hv2.jsonl
scripts/grade_r3_phase_b.sh          # Keras tests on numpy/jax/mlx/openvino + TF reference tests + held-out v1 + verifier
python scripts/passthrough_audit.py --tasks data/tasks_eval_v2.jsonl --out runs/passthrough_audit \
  --model "Run 3:runs/results_r3_ops_strict.jsonl:runs/completions_r3.jsonl"

# 4. verified@8 (system-level): verify all 8 slots, select the first verified, grade it with Keras's tests
python scripts/op_verifier.py verify --tasks data/tasks_eval_v2.jsonl --completions runs/completions_v8_<tag>.jsonl \
  --repo verify_wt --out runs/verifier_v8_<tag>.jsonl
python scripts/op_verifier.py select --verifier runs/verifier_v8_<tag>.jsonl \
  --completions runs/completions_v8_<tag>.jsonl --out runs/completions_v8_<tag>_selected.jsonl
```

