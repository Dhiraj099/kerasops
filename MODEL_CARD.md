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

# KerasOps: Keras 3 backend-agnostic op writer (Qwen3.5-4B LoRA)

A LoRA adapter for `Qwen/Qwen3.5-4B`, trained with
[Adaption AutoScientist](https://docs.adaptionlabs.ai/autoscientist/running-autoscientist/). It writes the
private backend-agnostic fallback helper (`def _<op>(...)`) for a Keras 3 op, built only from other Keras ops.
That fallback is what a new backend needs when it doesn't implement the op natively
([keras-team/keras#24167](https://github.com/keras-team/keras/issues/24167)).

**How it is graded.** Each answer is spliced into Keras (keras@5c5480d), and **Keras's own test suite** runs on
4 backends: numpy, jax, mlx and openvino. An op passes only if every collected test passes on all 4 backends.

| | Held-out v2 (103 synthetic ops) | Clean Keras op queue (32) | All 53 Keras ops |
|---|---:|---:|---:|
| Base Qwen3.5-4B | 8 (7.8%) | 0 | 1 |
| **This model (run 3), one greedy answer** | **91 (88.3%)** | **5 (15.6%)** | **10 (18.9%); 8 genuine** |
| This model + verified@8 *(system result)* | – | **8 (25.0%)** | **13 (24.5%), all genuine** |

- **Repository:** `Bond789/kerasops-qwen3.5-4b-lora` (AutoScientist run `ac601297-09c4-4d1e-a620-27028f0a2935`).
- **Data, code and every graded result:**
  [`Bond789/kerasops-backend-agnostic-ops`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops).
  Every number here is recomputed from the raw files in `docs/NUMBERS.md`.
- **"Strict"** Keras-op counts include the 3 TensorFlow-referenced image tests, which TensorFlow-free CI skips.
  **"Genuine"** also requires that the fallback do its own computation rather than call the native op
  (see Findings).

## Model details
- **Base:** `Qwen/Qwen3.5-4B`. **Adapter:** LoRA r 32, alpha 64, dropout 0.05, on q/k/v/o/gate/up/down.
  3 epochs, learning rate 1.5e-4 (cosine), loss on answers only.
- **Who chose the settings:** we fixed LoRA (not full fine-tuning) and loss on answers only. AutoScientist
  chose everything else, including the LoRA shape, epochs and learning rate. It stopped after 2 of 3 rounds,
  with an LLM-judge win rate of 0.6602. That win rate is Adaption's own judge on a split of our training data: it is not
  accuracy, and it is not comparable across runs.
- **Training data:** `adaption_sft_v4.csv`, 2,298 rows from 679 tasks. Every task passed 5 checks on 4 backends
  (`DATASET_CARD.md`). No augmentation; reasoning off.
- **Decoding used for every result:** chat template with thinking off; greedy; at most 1,536 new tokens.

## How the model was selected (pre-registered)
- **`SELECTION_PROTOCOL.md`** was committed before any trained model was evaluated. It chose run 2a among
  runs 1, 2a and 2b on held-out v1 (`SELECTION_RESULT.md`).
- **Addendum 2** then retired held-out v1 to diagnostic use, because its error analysis had shaped the v4 data.
  The final choice became run 2a vs run 3, on **held-out v2** only.
- **Result:** run 3 won, 91/103 against 88/103 (exact McNemar p = 0.63). This was recorded in
  `SELECTION_RESULT_2.md` before any run 3 Keras-op result existed.
- **Rule 4:** on the 53 real Keras ops, run 3 scores below runs 2a and 2b:
  - strict 10 vs 12 and 12;
  - genuine 8 vs 9 and 11;
  - clean queue 5 vs 6 and 7.

  No pair of trained runs differs significantly on either held-out set (p = 0.12–0.87). The gap is reported and
  not acted on, so that we never select on the test set.

## Results: one greedy answer per task, all models
Deltas are against each model's own base. Keras-op cells are strict / genuine; the TF-free count is noted where
it differs.

| Split | Base 4B | Run 1 (4B, v2) | Run 2a (4B, v3) | **Run 3 (4B, v4)** | Base 9B | Run 2b (9B, v3) |
|---|---:|---:|---:|---:|---:|---:|
| **Held-out v2 (103)** | 8 | 94 | 88 | **91 (+83 tasks)** | 0 | 86 |
| Held-out v1 (128, diagnostic) | 0 | 87 | 93 | **91** | 0 | 89 |
| **Clean queue (32)** | 0 / 0 | 4 / 4 | 6 / 5 (TF-free 7) | **5 / 5** | 0 / 0 | 7 / 7 |
| Exposed queue (4) | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 0 | 0 / 0 | 1 / 1 |
| Recent gold (17) | 1 / 1 | 3 / 2 | 6 / 4 | 4 / 3 | 0 / 0 | 4 / 3 |
| **All 53 Keras ops** | 1 / 1 | 7 / 6 | 12 / 9 (TF-free 13) | **10 / 8** | 0 / 0 | 12 / 11 |

- **Run 3's passes:**
  - clean queue: `arccosh`, `cdist`, `rgb_to_grayscale`, `rsqrt`, `sinc`;
  - recent gold: `divide_no_nan`, `exp2`, `fabs`, plus `gcd`, which is a passthrough;
  - exposed: `arctanh`, also a passthrough.
- **Splits:**
  - *Clean queue:* 32 Keras ops with no merged helper at keras@5c5480d and no near-duplicate in training.
    `logsumexp`, `tril` and `triu` share part of a technique with training functions; they are kept, with
    that note.
  - *Exposed:* `logaddexp`, `logaddexp2`, `arctanh`, `tri`.
  - *Recent gold:* 17 ops whose helpers were merged after the training cut-off.
  - *Held-out v2:* 103 synthetic ops, frozen in git before any v4 row existed, graded by 5 gates on 4 backends.
- **Held-out v2 looks easier than v1,** and the runs reorder between the two sets. No pair of trained runs
  differs significantly (`runs/results_heldout_v2_table.md`).
- **Descriptive (not pre-registered):** run 3's mean per-op NumPy Keras-test pass rate is 57.0% (base 4B: 8.0%).
  23 ops pass at least 90% of their NumPy tests, 13 of them near-misses.

**Why the remaining ops fail** (53 Keras ops, greedy; `RUN_COMPARISON.md`):

| Cause | Base 4B | Run 3 |
|---|---:|---:|
| passed | 1 | 10 |
| invented API path | 16 | 3 |
| forbidden import | 13 | 0 |
| cut off (ran out of tokens) | 21 | 1 |
| undefined name | 0 | 3 |
| contract (Gate 1) | 0 | 1 |
| wrong logic | 2 | 35 |

Training removes most of the base model's Keras-internals failures (invented API paths, forbidden imports,
running out of tokens). What remains is mostly wrong logic on real-API rules (axes, offsets, indexing modes),
which the mostly synthetic training data covers thinly.

## System results (never the headline, never used for selection)
**verified@8** (`SELECTION_PROTOCOL_ADDENDUM_2.md` section 5; `VERIFIED8_IMPLEMENTATION.md`):
- **Method:** draw 8 answers (slot 0 greedy; slots 1–7 at temperature 0.7, top_p 0.95, top_k off, seeds 1–7).
  Keep the first one our frozen verifier accepts, and grade it once with Keras's tests. If none is accepted, the
  system abstains, which counts as a fail.
- **The verifier** (`scripts/op_verifier.py`, `scripts/verifier_specs.py`) was committed before any sample. It
  never reads or runs Keras's tests. Gate 1 lints the code (including the passthrough check), and Gates 2–5
  compare values, gradients, dtypes and JIT against each backend's native op.

| k | Clean queue (32) | Exposed (4) | Recent gold (17) | All 53 |
|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 3 | 6 |
| 2 | 6 | 0 | 4 | 10 |
| 4 | 7 | 1 | 4 | 12 |
| **8** | **8** | **1** | **4** | **13** |

- **All 13 passes are genuine.** 13 of the 18 answers the verifier accepted pass Keras's tests. With the same
  system, base 4B scores 1/53.
- **Calibration, before any sample:**
  - 17/17 merged Keras helpers were accepted;
  - 54/55 mutated helpers were rejected. The survivor computes the same values: it is an equivalent program.
- **Retrospective, on 318 greedy answers from all 6 models:** the verifier accepted 40, and 29 of those pass
  Keras's tests. It agrees with Keras's tests on 294/318. Its 11 false accepts are concentrated on a few ops: `hypot` (4), `ldexp` (3),
  `vdot` (2), `logaddexp` and `logaddexp2` (`VERIFIER_KNOWN_LIMITATIONS.md`).

**repair@4** (`SELECTION_PROTOCOL_ADDENDUM_4.md`; `REPAIR_RESULT.md`): when the verifier rejects an answer,
its error report goes back to the model, for up to 3 rounds.
- **Result:** run 3 gets 7/53 (clean queue 3/32), all genuine, and 7 of 11 accepted answers pass. Base 4B gets
  2/53. For run 3, repair adds one op, while sampling adds seven.
- **Why:** run 3 mostly hands back the same code: 30 of 43 answers in round 1 were unchanged. Its repair
  training rows fixed small, planted bugs, in which the broken code is 93% identical to the fix.
- **Why repair@4 is below one greedy answer:** the system abstains whenever the verifier says no. The verifier
  rejects 4 of run 3's 10 greedy passes:
  - `gcd` and `arctanh` are passthroughs, so rejecting them is correct;
  - `arccosh` and `rgb_to_grayscale` are false negatives.

## Findings
- **Test-based grading has a blind spot.** Keras's tests force the fallback path on, but every test backend
  also has the native op. So a "fallback" that just calls `backend.ops.numpy.<op>` passes every test while
  implementing nothing, and it would fail on exactly the backend that needs it.
  - The verifier's passthrough check caught these greedy passes: run 1 `empty_like`; run 2a `empty_like`, `gcd`,
    `cross`; run 2b `gcd`; run 3 `gcd`, `arctanh` (`runs/passthrough_audit.md`).
  - We report genuine counts beside strict ones, withdrew run 2a's `cross` patch, and `make_patches.py` refuses
    passthroughs.
- **An open Keras bug, reproduced independently.** With the agnostic path on, `keras.ops.squareplus` returns
  integer inputs as truncated integers, while the native path returns floats. This is tracked upstream in
  [keras-team/keras#23702](https://github.com/keras-team/keras/issues/23702), and the fallback is still
  unfixed on master (checked Dec 10). Our patch takes the forced-agnostic tests from 5/13 to 24/24 on all
  4 backends (`patches/squareplus.patch`, `scripts/repro_squareplus.py`). Claude wrote the patch; it is not
  model output.
- **OpenVINO differs from the other backends.** On keras-openvino@89acd6a, `keras.ops.max` and `keras.ops.min`
  ignore NaN: `max([1, nan, 3])` is 3.0, while numpy, jax and mlx give NaN.
- **A CI gap.** TensorFlow-free CI skips 3 image-op correctness tests that use `tf.image` as the reference. We
  re-run them with TensorFlow, which is why our Keras-op counts are called strict.

## Verified Keras patches (`patches/INDEX.md`)
`scripts/make_patches.py` inserted run 3's greedy answers **unedited** and parameterized the ops' tests over
both paths. Each patch is ruff-clean and passes every test for its op on all 4 backends, with the agnostic flag
at its default and forced on, with TensorFlow installed:

| Patch | Tests passed |
|---|---|
| `arccosh` | 26/26 |
| `cdist` | 80/80 |
| `rgb_to_grayscale` | 16/16 |
| `rsqrt` | 22/22 |
| `sinc` | 26/26 |
| `squareplus` fix (written by Claude) | 24/24 |

Run 2a's earlier patches are archived in `patches/run2a/`.

## Scaling: what we tried and what it needs
- **Same data, larger model.** Run 2b (9B, v3) against run 2a (4B, v3) is a same-data pair. The 9B was one op
  higher on the clean queue and two genuine ops higher on all 53, and lower on held-out.
- **27B.** A pre-registered 27B run on run 3's exact data (`PHASE2_SCALING_PROTOCOL.md`) was refused by
  AutoScientist before any run was created. Qwen3.6-27B, Qwen3.6-35B-A3B, Gemma-4-31B and Nemotron-30B all need
  at least 10,000 training rows; our verified dataset has 2,298 (`PHASE2_LOG.md`). Growing the verified data,
  especially tasks built on real library functions, is the next step.

## Limitations
- **Real-op accuracy is modest:** 10/53 strict with one greedy answer. Always run Keras's test suite on a
  generated helper before using it upstream, and check that it does not just call the native op.
- **Synthetic vs real:** 88% on held-out synthetic tasks, 19% on real Keras ops. The training tasks are mostly
  invented compositions. Real-API rules are under-represented (`DATASET_CARD.md`).
- **Repair:** the model rarely fixes its own code from an error report (repair@4 above).
- **Held-out gates:** Gate 4 gives every input the same dtype, so mixed-dtype promotion is under-tested. Outside
  `domain="any"`, Gate 2 checks all-zeros as the only boundary point.
- **Verifier coverage:** the frozen verifier has known false accepts and false rejects
  (`VERIFIER_KNOWN_LIMITATIONS.md`).
- **Scope:** Keras 3 backend-agnostic helpers under `keras/src/ops/` only.

## Use
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-4B", torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, "Bond789/kerasops-qwen3.5-4b-lora")   # key-fixed run 3 adapter
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
# Prompts follow scripts/dataset_schema_and_dpo.build_prompt; every eval task in data/*.jsonl carries its prompt.
# Decode with the chat template, enable_thinking=False, greedy, max_new_tokens=1536.
```
- **Adapter keys:** Adaption exports Qwen3.5 adapters with VLM parameter names.
  `scripts/fix_adaption_qwen_adapter.py` remaps them, and the released adapter is already fixed.
  `scripts/generate.py` refuses to run if an adapter only partly loads.

## Reproduce
Everything runs on free Kaggle GPUs (generation) and CPU (grading). Training ran on Adaption.

```bash
# 1. Train on Adaption AutoScientist (raw mode, SFT LoRA; run 3 = v4, 2,298 rows)
python scripts/adaption_run.py prepare --csv data/adaption_sft_v4.csv --expect-rows 2298 --state state_v4_4b.json
python scripts/adaption_run.py launch --state state_v4_4b.json --voucher <YOUR_VOUCHER_CODE>
python scripts/adaption_run.py wait --state state_v4_4b.json --out adapter_r3.tar.bin

# 2. Generate on Kaggle (kaggle_batch_r3.ipynb: Keras ops + held-out v1 + v2; kaggle_verified8.ipynb; kaggle_repair.ipynb)
python scripts/generate.py --tasks data/tasks_r3_all.jsonl --out runs/completions_r3.jsonl \
  --adapter /kaggle/working/fixed_adapter_r3 --batch-size 4

# 3. Grade: held-out v2 (selection), then the Keras ops (strict) and held-out v1
scripts/grade_hv2.sh runs_r3.zip r3_hv2 r3
scripts/grade_r3_phase_b.sh

# 4. System results
python scripts/op_verifier.py verify --tasks data/tasks_eval_v2.jsonl --completions runs/completions_v8_r3.jsonl \
  --repo verify_wt --out runs/verifier_v8_r3.jsonl
python scripts/repair_loop.py report --selected runs/completions_repair_r3_selected.jsonl \
  --results runs/results_repair_r3_ops_strict.jsonl --passthrough --out runs/repair_report_r3.json

# 5. Every number on this card
python scripts/final_numbers.py
```
`kaggle_reproduce.ipynb` is the one-click version, about 25 minutes on a free Kaggle T4. It downloads the
released adapter, regenerates run 3's answers for the 32 clean-queue ops (or all 53), and grades them with
Keras's tests on numpy and jax. The full 4-backend grading runs on any CPU machine. Greedy generation repeats:
in a separate session, run 3's answers came out byte for byte the same on all 53 ops.

## Authorship and tools
[AUTHORSHIP]

Pinned: keras@5c5480d, keras-mlx@ccf75b0, keras-openvino@89acd6a. License: Apache-2.0.
