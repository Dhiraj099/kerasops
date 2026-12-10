# Phase 2 log (`PHASE2_SCALING_PROTOCOL.md`)

- **Dec 10, 19:15 IST: launch refused.** The command in protocol section 2 returned HTTP 400 before any run
  was created, so nothing was trained or billed:

  > Model "Qwen/Qwen3.6-27B" cannot be used for fine-tuning with fewer than 10000 effective training rows
  > (base + augmentation).

  Run 3's verified dataset has 2,298 rows. No Qwen3.6-27B output of any kind exists.

  Not done, by design:
  - adding platform augmentation rows, which are unverified and would change the data;
  - repeating rows to pass the minimum, which would defeat the platform's rule and change the effective
    epochs.

  Next: `scripts/adaption_probe_models.py` asks AutoScientist which larger base models accept the dataset as
  it is. It starts no run.

- **Dec 10, 19:18 IST: probe result** (`scripts/adaption_probe_models.py`, run by Dhiraj; no run created).
  The dataset was the same 2,298 rows each time:

  | Model | Result |
  |---|---|
  | `Qwen/Qwen3.5-4B` | accepted (control) |
  | `Qwen/Qwen3.6-27B` | refused: fewer than 10,000 effective rows |
  | `Qwen/Qwen3.6-35B-A3B` | refused: same reason |
  | `google/gemma-4-31B-it` | refused: same reason |
  | `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` | refused: same reason |
  | `openai/gpt-oss-20b` | accepted |

  The only larger model accepted is gpt-oss-20b. It is a different model family, with a different chat
  format, built-in reasoning and a different default LoRA recipe (r 4 on q_proj and v_proj). So the
  protocol's condition, that only the base model changes, cannot hold for it.

- **Dec 10, 19:40 IST: Phase 2 closed, not run.** Both Claude and Gemini recommended this; Dhiraj
  confirmed it at 19:42:
  - No larger model accepts the verified data as it is, except gpt-oss-20b. For gpt-oss-20b the
    one-variable design cannot hold, and fine-tuning it on completions without reasoning would likely
    suppress its reasoning.
  - Reaching 10,000 verified rows in the time left would mean lowering the data bar.

  No Qwen3.6-27B (or other large-model) output exists. Run 3 stays the released model.
  Reported finding: scaling to 27–35B on AutoScientist needs at least 10,000 effective rows, and our
  verified dataset has 2,298 rows from 679 tasks.

- **Disclosure.** `SELECTION_PROTOCOL_ADDENDUM_2.md` section 1 says there would be no further training run after
  run 3. Phase 2 was a new phase with its own protocol, committed before launch. It would not have changed the
  selection: run 3 stays the selected 4B model, and a 27B would have been a separate tier. The protocol does not
  amend Addendum 2 explicitly, and it should have said so. The question is moot, because run 4 was never
  created.

- **Clarification (Dec 11).** "Verified dataset" in the entries above means the v4 dataset. Its 643 synthetic
  tasks passed our gates; its 36 merged Keras helpers (72 rows) were used as merged (see the dataset card).

