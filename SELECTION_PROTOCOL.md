# KerasOps model-selection protocol (pre-registered)

Written and published **before any trained model's evaluation result was seen**: run 1 (`da0f12cb…`) was
still training (2 of 3 rounds done) and no trained-model answers had been generated or graded.
Commit time on the hosting service is the timestamp of record.

## Runs (all reported in full; there are no unreported runs)
| Run | Base model | Training data | Start | Run ID |
|---|---|---|---|---|
| 1 | Qwen/Qwen3.5-4B | v2, 1,494 rows | fresh | da0f12cb-b9f5-4d6d-9d61-7b368e87760a |
| 2a | Qwen/Qwen3.5-4B | v3, 1,818 rows | fresh (not warm-started) | 40f3b0b4-8f63-4a84-95b4-469abb7f5c2d |
| 2b | Qwen/Qwen3.5-9B | v3, 1,818 rows | fresh | 21dffc53-2890-4327-96ef-cdb83908e360 |

All runs: Adaption AutoScientist, raw mode (rows trained as uploaded), SFT, LoRA, augmentation off,
reasoning training off, loss on answers only, chat format, up to 3 rounds, target win rate 0.7.

## Selection rule
1. The final model is the run with the **highest pass@1 on the 128-task held-out synthetic set**
   (`data/tasks_heldout.jsonl`; 5 gates on numpy, jax, mlx and openvino against each task's verified reference).
2. Tie-breaker: Adaption AutoScientist best win rate. Note it is computed on each run's own dataset split, so it
   is not strictly comparable between v2 and v3 runs; it is used only to break ties.
3. **The headline split (clean queue, 32 Keras ops) and the other Keras-op splits are never used for selection.**
   This avoids selecting on the test set. The held-out set (applied-science formulas) and the headline set
   (Keras ops) differ in theme, so selection on the former cannot inflate the latter.
4. The rule stands even if a non-selected run scores higher on the clean queue; that result is reported too.

## Reporting rules
- Every run is reported on every split: clean queue (32), all queue (36), recent-gold (17), held-out (128),
  Adaption win rate, failure causes.
- Gains are reported against the **matched base model only**: base 4B -> run 1 and run 2a; base 9B -> run 2b.
  A 9B result is never compared with the 4B base as if it were a pure fine-tuning gain.
- Released patches (`patches/`) come from the selected model only (one model, greedy pass@1). Any patch taken
  from another run is labelled with that run's ID. Passing ops are never pooled across runs.
- Fixed generation protocol for every model: same prompts, chat template with thinking off, greedy decoding,
  1,536 new tokens, Keras pinned at 5c5480d819bbc0d9c300b1593c6e22b9f9b3337e.
- Exposed eval ops (`logaddexp`, `logaddexp2`, `arctanh`, `tri`) are reported but excluded from the headline;
  `logsumexp`, `tril`, `triu` are partial overlaps kept in the headline with a note.
