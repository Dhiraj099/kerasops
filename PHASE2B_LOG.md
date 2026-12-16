# Phase 2b log (`PHASE2B_SCALING_PROTOCOL.md`)

- **Dec 16, 03:56 IST: probe** (`scripts/adaption_probe_27b.py`, run by Dhiraj; nothing launched or billed).
  Qwen3.6-27B is refused at 4,216 rows and accepted with 5,784 general-diversity rows (10,000 effective). The
  probe's derived round-1 hyperparameters are kept in `runs/probe_27b.txt`.
- **Dec 16, 03:58 IST: protocol committed** (d6d513a), before launch.
- **Dec 16, 04:08 IST: launched by Dhiraj** with the protocol's command (the launcher copy he ran is the committed
  `scripts/adaption_run.py`). Run `12d2388c-fc2f-4039-b0f4-20431f896e45`, status `running`. The settings the
  launcher printed before creating the run match the protocol:
  - dataset `26501f3d-6b73-42f2-9719-c52cc4b45699` (status succeeded, 4,216 rows);
  - model `Qwen/Qwen3.6-27B`, `instruction`, `chat`, columns `original_prompt` / `original_completion`;
  - `augmentation_domain_rows: 0`, `augmentation_general_rows: 5784`;
  - `max_iterations: 3`, `target_win_rate: 0.7`;
  - hyperparameters passed: only `train_on_inputs: false`, `training_type: lora` (AutoScientist derives the rest);
  - idempotency key `kerasops-26501f3d-6b73-42f2-9719-c52cc4b45699-Qwen3.6-27B`.
- **Dec 16, 07:37 IST: training finished** (`status`, pasted by Dhiraj at 13:55 IST): `succeeded`, 3 of 3 rounds,
  **best win rate 0.4268**, short of the 0.7 target. Created 22:38:17 UTC, completed 02:07:30 UTC (about 3.5 h);
  download available. For comparison: run 3 reached 0.73 and run 4-AD 0.7343, both stopping after round 2.
  - The win rate is AutoScientist's own judged comparison against the base model on its held-out rows. Here
    those rows can include the general-diversity rows, so it is not directly comparable with the 4B runs'
    win rates, and it is not one of our metrics.
  - As pre-registered, the adapter is evaluated and reported whatever it scores. The best round's
    hyperparameters will be recorded from the `wait` output when the adapter is downloaded.
