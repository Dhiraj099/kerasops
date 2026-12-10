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
