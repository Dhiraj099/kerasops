# Phase 2b: a 27B tier (pre-registered)

Committed on Dec 16 at about 04:00 IST, **before launch**. At this point no Qwen3.6-27B output of any kind exists,
base or trained. The only 27B call so far is the free probe in `runs/probe_27b.txt` (`recommend_hyperparams`, which
creates no run).

## 0. Why, and what we reverse

This phase reacts to every result so far, and we say so plainly:
- 35 of run 3's 43 failures on the 53 Keras ops are wrong logic.
- More data of the same kind did not help: run 4-AD scored 9/53, against run 3's 10.
- Going from 4B to 9B on the same data gave no gain either: run 2a and run 2b both scored 12/53.

The 397B scores 18/53, but only after we fixed its paths post hoc. The open question is whether a larger base
model, given our verified data, passes more real ops.

**Phase 2 was closed on Dec 10** (`PHASE2_LOG.md`), because Qwen3.6-27B needs at least 10,000 effective rows
("base + augmentation") and we had 2,298. We reverse one part of that decision:
- **Domain augmentation stays at 0.** Domain rows would be synthetic Keras code that nobody verified. This is
  the reason we refused augmentation on Dec 10, and it still holds.
- **General-diversity rows are now added: 5,784 of them**, the exact gap from 4,216 to 10,000.
  - The SDK describes them as "synthetic general-diversity rows … additional to your own rows, not a
    resampling of them".
  - They contain no Keras fallbacks, so they cannot teach a wrong one. Their role is to meet the platform's
    floor and to act as general replay.
  - We cannot inspect them before training: Adaption generates them. After training, we report whatever the
    platform exposes about them.
- **Our verified data has nearly doubled** since Dec 10: 4,216 rows, which is run 4-AD's training set
  (`SELECTION_PROTOCOL_ADDENDUM_6.md`). So more than 42% of the 10,000 rows are execution-verified Keras rows.

This is another training run after `SELECTION_PROTOCOL_ADDENDUM_2.md` §1 ("No run 4"), like run 4-AD before
it. We state the departure here.

## 1. What does not change
- **Run 3 stays the selected, released 4B model, and its clean-queue greedy result stays the headline.**
- This phase selects nothing, and no result of it is used to choose anything. That includes the Keras-op
  results.
- The 27B is reported as a **separate tier**, with its own matched base model.

## 2. Design
| Setting | Value |
|---|---|
| Model | `Qwen/Qwen3.6-27B` (dense). Not 35B-A3B: it activates about 3B parameters per token, and the original Phase 2 protocol named the 27B. |
| Dataset | `26501f3d-6b73-42f2-9719-c52cc4b45699`: run 4-AD's uploaded dataset, `data/adaption_sft_4ad.csv`, 4,216 rows (reused, not re-uploaded) |
| Augmentation | `augmentation_domain_rows=0`, `augmentation_general_rows=5784` (10,000 effective rows) |
| Method | `instruction` (SFT), `data_format=chat`, columns `original_prompt` / `original_completion`, `train_on_inputs=false`, `training_type=lora` |
| Other hyperparameters | AutoScientist derives them. For round 1 the probe gave LoRA r 8, alpha 8 on `q_proj,v_proj`, 1 epoch, lr 1e-4, warmup 0.1; later rounds may change them, as they did for run 3. We pass no override. |
| Rounds | `max_iterations=3`, `target_win_rate=0.7`, passed explicitly, as for runs 3 and 4-AD (larger models default to a 0.9 target) |
| Warm start | none |

- **Launch:**
  `python scripts/adaption_run.py launch --state state_r27b.json --dataset-id 26501f3d-6b73-42f2-9719-c52cc4b45699 --model Qwen/Qwen3.6-27B --general-rows 5784 --max-iterations 3 --target-win-rate 0.7`
- **Exactly one run.** The only retry allowed is if the platform fails the run before it produces an adapter.
  Any retry is disclosed.
- **Two variables change against run 4-AD:** the base model, and the general rows. The matched control is base
  `Qwen/Qwen3.6-27B` with no adapter. Comparisons with run 3 or run 4-AD are descriptive only.

## 3. Evaluation (fixed now)
- **Generation:**
  - Runs on one 80 GB GPU (bf16) with `scripts/vast_27b.py` as committed here: greedy, thinking off, at most
    1,536 new tokens, batch 8.
  - Base 27B and the fine-tuned 27B each answer:
    - the 284 tasks of `data/tasks_r3_all.jsonl` (53 Keras ops, held-out v1, held-out v2);
    - the 9 fresh ops of `data/tasks_fresh.jsonl`, committed here (ops Keras merged after our Dec 7 pin;
      see `SELECTION_PROTOCOL_ADDENDUM_7.md` once committed).
- **Greedy only.** verified@8 is not run for this tier, to fit the time left.
- **Grading:** identical to run 4-AD (`scripts/grade_4ad.sh`):
  - held-out v2 and v1 gates on numpy, jax, mlx and openvino;
  - strict Keras tests on the 53 ops, including the TF-referenced image tests;
  - the passthrough audit;
  - the frozen verifier;
  - the fresh ops graded at Keras master `a228dc2` with each op's pinned tests, exactly as for the 4B models
    in Addendum 7.
- **Base-model control with paths fixed:** `scripts/reference_path_fix.py`, post-processing only, as for the
  397B and the base 4B.
- **Reported in full, whatever it shows:**
  - held-out v2 and v1 pass@1;
  - Keras-op strict and genuine counts by split (clean queue, exposed queue, recent gold, all 53);
  - verifier verdicts;
  - fresh-op results;
  - exact McNemar tests of the fine-tuned 27B against base 27B.

## 4. Time limit
- If the fine-tuned 27B's generation has not **started by Dec 17, 10:00 IST**, the phase stops.
- We then report it as not completed: training status, rounds, win rate, and any base-27B results already
  graded.
- If generation has started, everything it produces is graded and reported. We never report part of it.

## 5. Release
If it completes, the adapter is released as its own Hugging Face repo and labelled as a separate 27B tier, with
the general-row augmentation stated on its card.
