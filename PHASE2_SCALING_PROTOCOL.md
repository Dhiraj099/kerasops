# Phase 2: 27B scaling protocol (pre-registered)

Committed before run 4 was launched and before any output of `Qwen/Qwen3.6-27B`, base or trained, existed.

## 0. Why this phase exists

This phase is a reaction to run 3's results, and we say so plainly:
- 35 of run 3's 43 failures on the 53 Keras ops are wrong logic, not syntax or invented API.
- Verifier-guided repair barely helped: run 3 mostly repeats its own code (`REPAIR_RESULT.md`).

The question is: **does the same verified data, on a larger and newer base model, get past that wall?**

## 1. What does not change

- **Run 3 stays the selected 4B model** (`SELECTION_RESULT_2.md`). This phase selects nothing.
- **Run 4 does not replace run 3.** The two are released as two tiers (4B and 27B), each with its own matched
  base.
- **No result of this phase is used to choose anything.** That includes Keras-op results.

## 2. Design: exactly one variable changes, the base model

**Run 4** is one AutoScientist run with everything else identical to run 3:

| Setting | Run 4 | Same as run 3 |
|---|---|---|
| Model | `Qwen/Qwen3.6-27B` | (run 3: `Qwen/Qwen3.5-4B`) |
| Dataset | `317c408e-efeb-47d2-aabd-4a69dadcbf59` (`data/adaption_sft_v4.csv`, 2,298 rows) | yes, the same uploaded dataset |
| Training method | `instruction` (SFT), `data_format=chat` | yes |
| Columns | `original_prompt` / `original_completion` | yes |
| Augmentation | none (0 domain rows, 0 general rows) | yes |
| Hyperparameters | `train_on_inputs=false`, `training_type=lora`; AutoScientist chooses the rest | yes |
| Iterations, target win rate | `max_iterations=3`, `target_win_rate=0.7` | yes |
| Warm start | none | yes |

- **Why the iteration count and target win rate are passed explicitly.** Run 3 got 3 and 0.7 as platform
  defaults. For larger models the default target is 0.9, which would change when training stops.
- **Exactly one run 4.** The only retry allowed is if the platform fails the run before it produces an
  adapter. Any retry is disclosed.
- **Matched control:** base `Qwen/Qwen3.6-27B` with no adapter.
- **Launch command:** `scripts/adaption_run.py launch --state state_r4.json --dataset-id
  317c408e-efeb-47d2-aabd-4a69dadcbf59 --model Qwen/Qwen3.6-27B --max-iterations 3 --target-win-rate 0.7`
  (plus the voucher, if it applies).

## 3. Evaluation: the same for run 4 and base 27B

**Generation** uses `scripts/generate.py` with the same prompts as the 4B models:
- **Greedy:** `data/tasks_r3_all.jsonl`, 284 tasks: the 53 Keras ops, 128 held-out v1 and 103 held-out v2.
  Greedy, thinking off, `max_new_tokens=1536`.
- **verified@8:** `data/tasks_eval_v2.jsonl`, the 53 ops × 8. Slot 0 greedy; slots 1–7 at temperature 0.7,
  top_p 0.95, top_k off, seeds 1–7.
- **Hardware:** one 80 GB GPU (vast.ai), bf16, batch size 8. The 4B models ran on Kaggle T4s in fp16 with
  batch size 4. The GPU name and library versions are saved with the outputs.

**Grading is unchanged:**
- Keras's own tests on numpy, jax, mlx and openvino (`keras_test_grader.py`), plus the 3 TF-referenced image
  tests and `strict_merge.py`;
- the native-passthrough check;
- `heldout_eval.py` for held-out v1 and v2;
- the frozen op verifier (commit f58fd00) for verified@8.

repair@4 is not run (`REPAIR_RESULT.md`).

## 4. Reported for both models, whatever the outcome

- Held-out v1 and v2.
- Keras ops: strict, genuine and TF-free counts on the clean queue (32), exposed queue (4), recent gold (17) and
  all 53.
- verified@k for k = 1, 2, 4, 8, and the verifier's precision.
- Run 4's AutoScientist record (iterations, best win rate, best hyperparameters), as for runs 1–3.
- **Scaling, read with care.** Two same-data pairs exist:
  - run 3 (4B) against run 4 (27B), both on v4;
  - run 2a (4B) against run 2b (9B), both on v3.

  A single 4B → 9B → 27B line would mix datasets, so it is not drawn.

## 5. Release

Run 4's adapter is released whatever the outcome, as a separate 27B tier on Hugging Face and Kaggle. It
comes with:
- a reproduction script for one 80 GB GPU;
- the recorded outputs.

The 4B tier keeps its free Kaggle T4 reproduction.

## 6. Time box

**Hard stop: Dec 12, 23:59 IST,** for run 4's training, generation and grading. Anything not finished by then
is reported as not completed. There is no extension.

## 7. Fixed after this commit

After this commit, none of these change: the dataset, the AutoScientist settings, the prompts, the generation
settings, the grading or the verifier. Any bug fix to the tooling is disclosed in a later commit, and the
results from both versions are kept.
