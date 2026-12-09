# Held-out v2 (103 tasks, 5 gates x 4 backends), greedy pass@1

| Model | Held-out v2 pass@1 (103) | Δ vs own base | Held-out v1 (128, diagnostic) |
|---|---:|---:|---:|
| Base 4B | 8/103 = 7.8% |  | 0/128 |
| Run 1 (4B, v2) | 94/103 = 91.3% | +83.5 pp | 87/128 |
| Run 2a (4B, v3) | 88/103 = 85.4% | +77.7 pp | 93/128 |
| Base 9B | 0/103 = 0.0% |  | 0/128 |
| Run 2b (9B, v3) | 86/103 = 83.5% | +83.5 pp | 89/128 |
| Run 3 (4B, v4), selected | 91/103 = 88.3% | +80.6 pp | 91/128 |

## Paired comparisons (same tasks)

| Held-out set | Pair | only first passes | only second passes | exact McNemar p (two-sided) |
|---|---|---:|---:|---:|
| v1 | r2a vs r1 | 11 | 5 | 0.21 |
| v1 | r2a vs r2b | 17 | 13 | 0.58 |
| v1 | r1 vs r2b | 17 | 19 | 0.87 |
| v2 | r2a vs r1 | 6 | 12 | 0.24 |
| v2 | r2a vs r2b | 12 | 10 | 0.83 |
| v2 | r1 vs r2b | 14 | 6 | 0.12 |
| v2 | r3 vs r2a (selection, `SELECTION_RESULT_2.md`) | 10 | 7 | 0.63 |

No pair differs significantly on either set, and the order of runs 1 and 2a flips between v1 and v2.
