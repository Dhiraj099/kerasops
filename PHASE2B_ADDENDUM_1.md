# Phase 2b, addendum 1: analyses declared before any 27B answer exists

Committed on Dec 16 at about 14:20 IST.
- **What we had seen:** training had finished (`PHASE2B_LOG.md`: 3/3 rounds, best win rate 0.4268).
- **What did not exist yet:** any 27B answer, base or fine-tuned. Generation had not started.
- **What this adds:** descriptive analyses suggested in an external review (Gemini, Dec 16). It changes nothing in
  `PHASE2B_SCALING_PROTOCOL.md`: same models, tasks, grading, reporting and Dec 17 10:00 IST cutoff.
- **Decision on the win rate:** we evaluate the 27B as pre-registered. We do not stop on the platform's win rate,
  which is not one of our metrics.

## Added analyses (all on the 53 Keras ops, all reported whatever they show)
1. **Failure causes.** Every 53-op answer is classified with our existing classifier
   (`scripts/summarize_results.cause`, as in `RUN_COMPARISON.md`): passed, invented API path, forbidden import,
   cut off, wrong logic, and so on. This is done for:
   - base 27B;
   - base 27B with paths fixed;
   - the fine-tuned 27B;
   - run 3.

   This shows whether the 27B's failures are still mostly wrong logic, and whether fine-tuning removed the
   contract and path failures.
2. **Overlap with run 3.** A paired 2×2 table of the fine-tuned 27B against run 3 (both pass, only 27B, only
   run 3, both fail), for strict, genuine, and strict-and-verifier-accepted. It includes the exact McNemar p,
   and it is descriptive: different base models.
3. **Platform win rate next to our metrics.** A table for runs 1, 2a, 2b, 3, 4-AD and the 27B, giving:
   - AutoScientist's best win rate;
   - held-out v2 pass@1;
   - 53-op strict and genuine counts.

   Six runs: no correlation is claimed. The 27B's win rate was measured on rows that include general-diversity
   rows, unlike the others.

Already in the protocol, restated:
- the paths-fixed base-27B control (§3);
- bf16 and greedy only (§3);
- releasing the adapter and every answer (§5).

The chat template and thinking-off check is the 2-task `scripts/vast_27b.py check`, run before generation.
