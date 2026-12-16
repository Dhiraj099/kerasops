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
  download available. For comparison: run 3 reached 0.6602 and run 4-AD 0.7343, both stopping after round 2 (corrected Dec 16 ~20:00 IST: this line first said 0.73 for run 3).
  - The win rate is AutoScientist's own judged comparison against the base model on its held-out rows. Here
    those rows can include the general-diversity rows, so it is not directly comparable with the 4B runs'
    win rates, and it is not one of our metrics.
  - As pre-registered, the adapter is evaluated and reported whatever it scores. The best round's
    hyperparameters will be recorded from the `wait` output when the adapter is downloaded.
- **Dec 16, 15:00 IST: base 27B generation started** on one rented A100 PCIe 80 GB (vast.ai), from GitHub at
  `0cacd18`: `scripts/vast_27b.py check` (2-task smoke test: code blocks, no thinking text), then `base`.
  - Environment: torch 2.14.1+cu132, transformers 5.27.1, flash-linear-attention 0.6.1 (installed before `base`
    started; causal-conv1d absent).
  - The first `pip install` line had failed silently, so accelerate, peft, zstandard and adaption were missing.
    The base job does not use them. They were installed alongside without restarting it: accelerate 1.16.0,
    peft 0.22.0.
  - Speed: about 8–10 minutes per batch of 8, so roughly 5–6 h for the 293 tasks.
- **Dec 16, ~15:25 IST: fine-tuned 27B generation started on a second, identical A100** (same template), to run
  in parallel instead of after the base. Well inside the Dec 17 10:00 IST cutoff.
  - Pinned to machine 1's versions (transformers 5.27.1, fla 0.6.1, safetensors 0.8.0, accelerate 1.16.0,
    peft 0.22.0), **except torch: 2.15.0+cu132**, which the template now ships.
  - We kept it rather than downgrade torch mid-run (which risks the fla/Triton pairing). A minor torch version
    can change greedy output in rare tokens. Both `runs/env_*.json` files record the exact environments.
  - The adapter was downloaded on that machine with Dhiraj's key, which was then unset.
  - **AutoScientist's best round** (`wait` output): 3 epochs, lr 1.5e-4, batch size max, LoRA r 32 / alpha 64 /
    dropout 0.05 on `q,k,v,o,gate,up,down` projections, cosine schedule, warmup 0.1, `train_on_inputs` false.
    Best win rate 0.4268.
- **Dec 16, ~15:00 IST: generation started** on vast.ai, one A100 PCIe 80 GB per model, bf16, as committed
  (`scripts/vast_27b.py`, repo at `0cacd18`; `PHASE2B_ADDENDUM_1.md` was public on GitHub before any 27B answer
  existed). Training had finished, so the two models were run in parallel on two identical machines to fit the time.
  - **Base 27B:** started about 15:00 IST. torch 2.14.1+cu132, transformers 5.27.1, flash-linear-attention 0.6.1
    (installed before the job started), no causal-conv1d.
  - **Fine-tuned 27B:** started about 15:27 IST on the second machine. Same versions except **torch 2.15.0+cu132**
    (the image's default had moved). We did not reinstall: a torch minor version can change an occasional greedy
    token but favours neither model. Each run's `runs/env_<tag>.json` records its environment.
  - `accelerate 1.16.0` and `peft 0.22.0` were installed on both machines. The first install line had failed on
    machine 1; the base job does not use either.
- **Adapter downloaded** (`adaption_run.py wait`, Dec 16 ~15:27 IST): `succeeded`, 3/3 rounds, best win rate
  0.4268.
  - **Best round's hyperparameters:** LoRA r 32, alpha 64, dropout 0.05, on q/k/v/o/gate/up/down projections,
    3 epochs, lr 1.5e-4, cosine schedule, warmup 0.1, `train_on_inputs` false. This is the configuration run 3
    ended on, far from round 1's r 8 on q/v only.
- **Dec 16, ~15:45 IST: batch size changed from 8 to 16 for both 27B models (a disclosed deviation from §3),**
  decided from timing alone. At batch 8 the base model took 687 s per batch (8/284 at 687 s, 16 at 1,372 s, 24 at
  2,058 s): about 7 h per model. That was too slow for the time and budget left. The base job was stopped at
  24/284; those 24 answers were discarded unread, and the base run was restarted at batch 16. The fine-tuned run
  had not produced any answer yet: its first two starts failed while loading the model.
  - **First failure:** a newer `kernels` package refused to load hub kernels.
  - **Second failure:** with `kernels` removed, transformers required a version in [0.19.1, 0.20.0).
  - **Fix:** machine 2 gets `kernels==0.19.2`, the version machine 1 runs with, so both use the same kernel path.
  - **What the batch size affects:** throughput and padding numerics only. Decoding stays greedy, and the batch
    size is recorded in each `runs/env_<tag>.json`. The 4B runs used batch 4.
- **Correction, Dec 16 ~15:50 IST:** the base run's restarted environment (`runs/env_base27b.json`, 10:19:29 UTC)
  shows **torch 2.15.0+cu132** on machine 1 too. The package install on machine 1 had upgraded torch. Both 27B
  models therefore run on the same torch, transformers 5.27.1, fla 0.6.1 and batch 16 (machine 2 still to confirm).
- **Dec 16, 15:56 IST (10:26:58 UTC): fine-tuned 27B generation started** on machine 2 at batch 16, after
  `kernels==0.19.2` was installed there. Its environment matches the base run: torch 2.15.0+cu132,
  transformers 5.27.1, fla 0.6.1, no causal-conv1d. One difference: the GPU is an A100-SXM4-80GB, where
  machine 1's is an A100 80GB PCIe (the same chip, compute capability 8.0).
  - **Adapter check (`generate.py`):** 159,383,552 LoRA parameters; 256 of 256 `lora_B` tensors non-zero in the
    file and in the loaded model. The adapter records its base as `togethercomputer/Qwen3.6-27B`, the same
    pattern as our 4B adapters (`togethercomputer/Qwen3.5-4B`, loaded onto `Qwen/Qwen3.5-4B`).
  - **Speed:** 16/284 at 243 s, 32/284 at 338 s. Its answers end well before the token limit.
- **Dec 16, 16:40–19:25 IST: grading interrupted.** Grading of the fine-tuned 27B was started in the background
  at 16:38 and stopped about two minutes later, when the session halted background jobs.
  - Held-out v2 (103/103) and v1 (128/128) had finished; the 53 Keras ops had graded 6 of 53.
  - Resumed at 19:12 with the grader's `--resume` (the 6 kept), after restoring the half-spliced worktree file.
  - Nothing was regraded selectively: every task was graded once, by the committed scripts.
- **Dec 16, ~19:22 IST: base 27B answers received** (284 + 9; batch 16, torch 2.15.0, A100 PCIe). Committed before
  grading. Both machines destroyed after their zips were checked.
- **Dec 16, ~20:00 IST: everything graded** as pre-registered. The report is `runs/phase2b_report.md`
  (`scripts/phase2b_report.py`); the fresh ops are in `runs/fresh_report.md`.
