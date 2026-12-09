# Model selection result (applies SELECTION_PROTOCOL.md)

Decided 2026-12-09 18:30 IST from the held-out results alone, **before any Keras-op (headline) result for
runs 2a or 2b had been graded**. The git commit that adds this file records that order.

| Run | Base model | Data | Held-out pass@1 (128 tasks, 5 gates x 4 backends) | Adaption win rate |
|---|---|---|---:|---:|
| 1 (`da0f12cb…`) | Qwen/Qwen3.5-4B | v2, 1,494 rows | 87/128 = 68.0% | 0.6241 |
| **2a (`40f3b0b4…`)** | **Qwen/Qwen3.5-4B** | **v3, 1,818 rows** | **93/128 = 72.7%** | **0.6791** |
| 2b (`21dffc53…`) | Qwen/Qwen3.5-9B | v3, 1,818 rows | 89/128 = 69.5% | 0.6383 |
| base | Qwen/Qwen3.5-4B | – | 0/128 = 0.0% | – |

**Selected: run 2a.** It has the highest held-out pass@1 outright, so rule 2's tie-breaker is not needed. It
also has the highest win rate. Released patches come from run 2a only.

Held-out failure categories:
- run 2a: 27 forward_mismatch, 7 autodiff, 1 dtype
- run 2b: 28 forward_mismatch, 8 autodiff, 2 dtype, 1 jit
- run 1: 26 forward_mismatch, 10 autodiff, 4 dtype, 1 exec

Every run is still reported on every split (protocol reporting rules). The 9B base model has not been run
yet; run 2b's gains will be reported against it only.

Answers checked as genuine before grading:
- run 2a: 181 answers from Qwen3.5-4B + its adapter; only 4 of 181 identical to run 1's, so it is not run 1's adapter.
- run 2b: 181 answers from Qwen3.5-9B + its adapter.

## Addendum (after Keras-op grading): TensorFlow reference tests
Three image-op correctness tests need TensorFlow and are skipped in our TF-free grading environment, as they are in Keras's TF-free CI. Re-running exactly those tests with TensorFlow installed shows that run 2a's `rgb_to_grayscale` is wrong (it drops the channel axis).

| Count | Run 2a clean queue | Run 2a all Keras ops |
|---|---:|---:|
| Strict, reported as the headline | 6/32 | 12/53 |
| TF-free | 7/32 | 13/53 |

This does not affect the selection, which uses held-out pass@1 only. Under strict counting, run 2b scores higher on the clean queue (7/32); per protocol rule 4, this is reported and the selection stands.
