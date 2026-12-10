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
