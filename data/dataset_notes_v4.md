# v4 training data (run 3)

`data/adaption_sft_v4.csv` / `data/sft_full_v4.jsonl`: **2,298 rows** = v3 (1,818 rows, unchanged) + 480 new rows.
Report: `data/dataset_report_v4.json`. Built by `scripts/assemble_v4.py`.

## New rows
| Source | Rows | What |
|---|---:|---|
| Gemini batch 9 (`synth_catalog_v4_gemini9.py`) | 61 + 61 + 61 | 61 new verified tasks: boundary-singularity families (fractional powers, scaled roots, reduction denominators, guards on combined quantities) and unit-rescale tasks; decompose, decompose-with-reference and one repair row each. 12 of Gemini's 73 tasks were excluded (near-copies of the eval ops `hypot`, `divide_no_nan`, `vdot`/`inner`, or sharing a constant with a held-out v2 task). |
| v4 mutation repairs (`mutations_v4.py`) | 297 | Verified helpers from all training catalogs with one injected mistake that the verifier rejects, paired with the verifier's report and the verified code. At most one per task. |

The mutation repairs, by the held-out v1 error-analysis group they target (`runs/r1_heldout_error_analysis.md`):
- **Wrong formula (140):** swapped operands 32, rescaled constant 34, related-function swap 36, keepdims flip 38.
- **Stability guard (32):** inner `where` removed, giving single-where NaN gradients. That is every candidate available.
- **Invalid `backend.ops` call (50):** wrong namespace 26, invalid keyword 24.
- **Code that does not run (25):** undefined name.
- **Dtype rules (50):** hard-coded float32 24, result_type without float promotion 26.

Repair share overall: 42.5% (v3: 34%). No Keras-op (headline) answer or failure was used to design v4.

## Checks
- No eval op, held-out v1 task, held-out v2 task or excluded held-out v2 concept is a target or is defined in a completion.
- The 61 new tasks' highest code overlap with the 103 held-out v2 tasks is 0.45 (held-out v1's max vs training is 0.57).
- The v3 rows are byte-identical to `sft_full_v3.jsonl`.

## Order of events (held-out v2 vs v4)
| Time (2026-12-09 IST) | Event |
|---|---|
| 21:54:49 | Held-out v2 frozen in git (commit `8ab2329`). Its files have not changed since; sha256 of `data/tasks_heldout_v2.jsonl` is `e1bd4c6c…b9384`. |
| ~22:13 | Gemini batch 9 received. |
| 22:14:47 | First v4 rows written. |
| ~22:20 | The same held-out v2 files (identical bytes) were committed to the HF dataset repo. |

The public HF timestamp therefore came about 6 minutes after v4 row generation began. The held-out v2 content was fixed in git 20 minutes before any v4 row existed.
