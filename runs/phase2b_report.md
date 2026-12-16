# 27B tier (Phase 2b): results

Pre-registered in `PHASE2B_SCALING_PROTOCOL.md` (deviations in `PHASE2B_LOG.md`: batch 16, two A100s). Greedy, thinking off, 1,536 new tokens, bf16.

| Model | Held-out v2 | Held-out v1 | 53 ops strict | genuine | clean queue (32) | recent gold (17) | verifier accepts | strict + verifier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Qwen3.6-27B (as asked) | 17/103 | 21/128 | 3 | 3 | 1 | 2 | 5 | 3 |
| Base 27B, paths fixed (post hoc) | 43/103 | 60/128 | 17 | 17 | 11 | 5 | 21 | 16 |
| 27B tier (fine-tuned) | 98/103 | 111/128 | 18 | 16 | 10 | 6 | 23 | 15 |
| Run 3 (selected 4B) | 91/103 | 91/128 | 10 | 8 | 5 | 4 | 10 | 6 |

Run 3's held-out v2 is from `docs/NUMBERS.md` (91/103); its held-out v1 is from `runs/results_r3_heldout.jsonl`.

## Primary (pre-registered): fine-tuned 27B against base 27B

| Measure | Base -> fine-tuned | Gained / lost | Exact McNemar p |
|---|---:|---:|---:|
| 53 ops, strict | 3 -> 18 | +16 / -1 | 0.00028 |
| 53 ops, genuine | 3 -> 16 | +14 / -1 | 0.00098 |
| Clean queue (32), strict | 1 -> 10 | +10 / -1 | 0.012 |
| Held-out v2 | 17 -> 98 | +81 / -0 | 8.3e-25 |
| Held-out v1 | 21 -> 111 | +92 / -2 | 4.5e-25 |

## Control (post hoc): fine-tuned 27B against base 27B with paths fixed

| Measure | Paths-fixed base -> fine-tuned | Gained / lost | Exact McNemar p |
|---|---:|---:|---:|
| 53 ops, strict | 17 -> 18 | +9 / -8 | 1 |
| 53 ops, genuine | 17 -> 16 | +7 / -8 | 1 |
| Clean queue (32), strict | 11 -> 10 | +6 / -7 | 1 |
| Held-out v2 | 43 -> 98 | +55 / -0 | 5.6e-17 |
| Held-out v1 | 60 -> 111 | +54 / -3 | 4.3e-13 |

## Declared analysis 1: why the 53 answers fail (`summarize_results.cause`)

| Cause | Base Qwen3.6-27B (as asked) | Base 27B, paths fixed (post hoc) | 27B tier (fine-tuned) | Run 3 (selected 4B) |
|---|---:|---:|---:|---:|
| passed | 3 | 17 | 18 | 10 |
| contract (Gate 1) | 0 | 1 | 0 | 1 |
| cut off (rambling) | 14 | 14 | 1 | 1 |
| invented API path | 28 | 9 | 5 | 3 |
| undefined name | 0 | 0 | 0 | 3 |
| wrong logic | 8 | 12 | 29 | 35 |

## Declared analysis 2: fine-tuned 27B against run 3 on the 53 ops (descriptive; different base models)

| Measure | Both pass | Only 27B | Only run 3 | Neither | Exact McNemar p |
|---|---:|---:|---:|---:|---:|
| strict | 7 | 11 | 3 | 32 | 0.057 |
| genuine | 6 | 10 | 2 | 35 | 0.039 |
| strict + verifier | 5 | 10 | 1 | 37 | 0.012 |

## Declared analysis 3: AutoScientist's win rate next to our metrics (6 runs; no correlation claimed)

| Run | Best win rate | Held-out v2 | 53 ops strict | genuine |
|---|---:|---:|---:|---:|
| Run 1 | 0.6241 | 94/103 | 7 | 6 |
| Run 2a | 0.6791 | 88/103 | 12 | 9 |
| Run 2b | 0.6383 | 86/103 | 12 | 11 |
| Run 3 | 0.6602 | 91/103 | 10 | 8 |
| Run 4-AD | 0.7343 | 92/103 | 9 | 8 |
| 27B tier | 0.4268 | 98/103 | 18 | 16 |

The 27B tier's win rate was measured on rows that include 5,784 general-diversity rows; the others' were not.
