# Selection result 2 (addendum 2, section 3): run 2a vs run 3

Decided 2026-12-10 01:09 IST, at commit `88496d3`, from held-out v2 only, **before any run 3 Keras-op result existed**
(this script refuses to run if one does).

| Model | Held-out v2 greedy pass@1 (5 gates x 4 backends) | Adaption win rate (tie-break only) |
|---|---:|---:|
| Run 2a (4B, v3) | 88/103 = 85.4% | 0.6791 |
| Run 3 (4B, v4) | 91/103 = 88.3% | 0.6602 |

**Selected: run 3 (ac601297, v4)** (held-out v2 greedy pass@1).

- If run 3 is not selected, run 2a stays the released model even if run 3 scores higher on the Keras ops
  (rule 4 of the original protocol: reported, not acted on).
- Run 3's Keras-op results, its held-out v1 (diagnostic) results and verified@8 are graded after this file
  is committed.

- Paired check (reported, not part of the rule): run 3 alone passes 10 tasks, run 2a alone passes 7; exact McNemar p = 0.63. The difference is not statistically significant; the pre-registered rule picks the higher count.
