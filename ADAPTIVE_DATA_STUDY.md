# Adaptive Data on execution-verified code: a pilot study

**Question.** What does Adaption's Adaptive Data do to training rows whose code has already been verified on
four Keras backends? Can its output go into SFT as it is?

**Short answer.** Adaptive Data substantially improved the written quality of the completions, as Adaption's
evaluator scores it:
- summary grade D (5.0) → A (9.7), detailed grade B (8.9) → A (9.7);
- completion quality 7.93 → 9.48; prompt quality was already high (9.97 → 9.98).

It also produced **107 new, 4-backend-verified code variants** (38% of 281 checkable rewrites). The other 174
rewrites failed execution verification, 148 of them because they use private paths that do not exist, such as
`backend.ops.multiply` instead of `backend.ops.numpy.multiply`. *Post hoc*, with only those paths fixed, 231 of
281 (82%) verify (section below).

A general-purpose judge cannot know which private Keras paths exist. Only executing the code on each backend
can. So for framework-internals code, an execution gate must sit between any LLM rewrite and SFT. Run 3 had
already been trained on raw rows (every synthetic task verified; the 36 merged Keras helpers used as merged)
before this pilot ran. The pilot shows why that was the safer choice.

## Setup (pre-registered in `SELECTION_PROTOCOL_ADDENDUM_3.md` before any adapted row was seen)
- **Data:** a new upload of the v4 training data (`data/adaption_sft_v4.csv`, 2,298 rows) in adapt mode
  (dataset `831aaf21…`). Run 3's dataset was untouched.
- **Adaptive Data `adapt`, 300-row pilot** (output dataset `f9be6990…`; 3 credits; `scripts/adaptive_data.py`):
  - recipes: prompt rephrase on, deduplication on, reasoning traces off;
  - completion length: concise;
  - blueprint: "Each completion is a Keras 3 backend-agnostic op helper: a short <spec> block, then one python
    code block defining `_<op_name>`. Keep the code's behaviour exactly; it has been verified on four backends.
    Use only backend.ops.* calls, keep the `config._use_backend_agnostic_ops()` guard, never import
    numpy/jax/torch/tf."
  - *Fairness note:* this blueprint said `backend.ops.*` rather than naming Keras's private submodules
    (`backend.ops.numpy.*`, `backend.ops.math.*`, `backend.ops.nn.*`, `backend.ops.linalg.*`,
    `backend.ops.image.*`). A tighter blueprint would likely raise the verification yield. An execution gate
    would still be needed for numerical, dtype and gradient parity across backends.
- **Checks** (`scripts/verify_adapted.py`): every adapted row against the original row it came from.
  - **Prompt integrity:** exact signature, module path, rule and behaviour spans, `Returns:` text, the
    reference block, the failing code and the verifier report.
  - **Completion format.**
  - **Code:** changed code goes through Gate 1 + Gates 2-5 on numpy, jax, mlx and openvino, against the task's
    verified reference.

## Results (`runs/adaptive_pilot_check.jsonl`, `runs/adaptive_pilot_check.summary.json`)
| Step | Rows |
|---|---:|
| Pilot rows | 300 |
| Code unchanged | 12 |
| Code rewritten | 288 |
| — with a catalog reference | 281 |
| — pass 4-backend verification | **107 (38%)** |
| — rejected: invented `backend.ops.*` path | 148 |
| — rejected: other wrong values (22), dtype (3) or gradient (1) | 26 |
| — real Keras gold rows changed (no reference; would fall back) | 7 |
| `<spec>` text rewritten | 300 |
| Checks 1 or 3, strict (119 prompt integrity + 1 completion format) | 120 fail (40%) |
| Checks 1 or 3, lenient sensitivity check (computed afterwards) | 30 fail (10%) |
| Repair prompts given a hint that gives away the fix | ≥ 2 of 111 |
| Rows passing every check | 58 |

**Verification by row kind** (from `runs/adaptive_pilot_check.summary.json`). The rewrite survives far more often when the prompt already contains code to
fix, and rarely when it has to be written from the description:
- repair: 68 of 104 checkable rewrites verified;
- decompose: 23 of 87;
- decompose_ref: 16 of 90.

**Adaption's quality evaluation (100-row sample):**
- summary grade D (5.0) → A (9.7); detailed grade B (8.9) → A (9.7) (`runs/adaptive_pilot_evaluation_831aaf21.json`);
- prompt quality 9.97 → 9.98;
- completion quality 7.93 → 9.48.

## Decision
- **The pre-registered gate stopped the ablation training run** (`SELECTION_PROTOCOL_ADDENDUM_3.md` §3):
  - code verification was 38%, below 70%, so completions would have been locked to the original code (rule a);
  - strict checks 1 or 3 failed on 120/300 rows (40%: 119 prompt integrity, 1 completion format), above 30%,
    which stops the ablation at study-only.
- **The lenient 10% figure is reported but not used:** it was computed after the strict result.
- **Run 3 stays the released model, unchanged.**

## What we release from this study
- `data/adaptive_pilot_831aaf21.jsonl`: all 300 adapted rows, with the originals.
- `data/adaptive_pilot_verified.jsonl`: the 107 Adaptive Data rewrites that pass 4-backend verification, each
  with its original. 54 of them also pass the strict prompt check. These are genuinely new, verified variants
  of our rows.
- `runs/adaptive_pilot_check.*`: the per-row checks and the yield table.

## Post hoc: the same rewrites with only their function paths fixed
Planned in `POSTHOC_PLAN_2.md` before it ran; not part of the pre-registered gate. The rewrite is the one used for
the large-model reference (`scripts/reference_path_fix.py`): `backend.ops.<name>` becomes `backend.ops.<sub>.<name>`
only where `<name>` is missing at the top level and exists in exactly one submodule. Only Adaptive Data's completion
changes (722 calls in 169 rows); the checker (`scripts/verify_adapted.py`) is unchanged.

| Rewrites (281 checkable as written) | As written | Paths fixed |
|---|---:|---:|
| Pass 4-backend verification | 107 (38%) | **231 (82%)** |
| Rejected | 174 | 46 |
| Identical to the original code once fixed (only the paths had changed) | – | 4 |

- All 107 that verified as written still verify; 124 of the 174 rejected now verify.
- By row kind, after the fix: repair 94 of 102, decompose 66 of 86, decompose_ref 71 of 89 (before: 68 of 104,
  23 of 87, 16 of 90). These add to 277, not 281: the 4 rewrites that became identical to their original code
  leave the count.
- Rows passing every check, prompt checks included: 58 → 142 of 300. The prompt-integrity failures (119) are
  untouched by a code fix.
- **The gate decision stands.** The stop came from the strict prompt checks (40% of rows fail; bar: 30%), which a
  code fix does not touch. Code verification would now clear the 70% bar, but the fix was applied after the fact.
- Released: `data/adaptive_pilot_verified_pathfix.jsonl` (the 124 rows; 83 of them also pass the strict prompt
  check), `runs/adaptive_pilot_pathfix.jsonl`, `runs/adaptive_pilot_check_pathfix.*`, and
  `scripts/adaptive_pathfix_release.py`, which prints these figures. No model was trained on these rows.

## Run 4-AD: the full training set, with Keras's function layout in the blueprint
Pre-registered in `SELECTION_PROTOCOL_ADDENDUM_6.md` before any Adaptive Data call. Adaptive Data adapted all 2,298
rows of run 3's training data with prompt rephrase and deduplication off and a blueprint that states Keras's
function layout (`scripts/adaptive_data_4ad.py`). The same unchanged checker, `scripts/verify_adapted.py`, checked
every row (`runs/adaptive_4ad_check.*`). `scripts/build_4ad_data.py` prints the yield and row counts,
`scripts/count_invented_paths.py` the invented-path counts; the quality grade is Adaption's own evaluation
(`runs/run4ad_adaption_result.json`).

| | Pilot (300 rows) | Run 4-AD (2,298 rows) |
|---|---:|---:|
| Changed-code rewrites that verify on 4 backends, as written | 107 of 281 (38%) | **1,778 of 2,095 (85%)** |
| Rows whose rewrite calls a `backend.ops` function that does not exist¹ | 164 of 300 (54.7%) | 4 of 2,298 (0.2%) |
| Rows failing our prompt-integrity check | 119 of 300 (40%) | 0 (prompts untouched) |
| Rows failing the format check | 1 | 6 |
| Adaptive Data's own quality grade | D → A | C → A |

¹ Counted over every code block by `scripts/count_invented_paths.py`: 164 pilot rows, of which 159 were rejected and 5 had no reference to check against. The pilot's other two counts measure different things: the checker classified 148 rejected rewrites with a nonexistent path as their failure (the other 11 were classified under a different failure), and the post-hoc fix changed 169 rows because it also rewrites paths written in the spec text.

- By row kind, verified as written: repair 775 of 829, decompose 466 of 630, decompose_ref 537 of 636. The 317
  rejected rewrites fail on values (170), dtype promotion (119), gradients (11), JIT (9 + 3) or execution (5).
- **Go:** 1,918 extra rows passed checks 2 and 3 (the bar was 200): 1,777 verified code changes and 141 rows whose
  code is unchanged and only the spec text was rewritten. So the training set is the 2,298 original
  rows plus those 1,918, each with the original prompt and Adaptive Data's completion (`data/adaption_sft_4ad.csv`;
  Adaptive Data's full output is `data/adaptive_4ad_0b4b7ef0.jsonl`).
- **Trained** with AutoScientist, launched with run 3's settings: run `ab239356`, 2 of 3 rounds. Its search chose
  LoRA rank 64 (run 3: 32), so the ablation changes the data and the rank together
  (`runs/run4ad_adaption_result.json`).
- **Evaluated exactly like run 3** (`scripts/grade_4ad.sh`; answers committed before grading). Paired exact
  McNemar tests against run 3 (run 3 only / run 4-AD only):

  | | Run 3 | Run 4-AD | Paired |
  |---|---:|---:|---|
  | Held-out v2 (103 synthetic ops) | 91 | 92 | 6 / 7, p = 1 |
  | Held-out v1 (128, diagnostic) | 91 | 94 | 14 / 17, p = 0.72 |
  | All 53 Keras ops, strict | 10 | 9 | 3 / 2, p = 1 |
  | ... genuine (not a native passthrough) | 8 | 8 | 1 / 1, p = 1 |
  | ... also passing our verifier | 6 | 7 | 2 / 3, p = 1 |
  | Clean queue (32), strict | 5 (all genuine) | 5 (4 genuine; `cross` is a passthrough) | 1 / 1, p = 1 |

- **A null result: training on Adaptive Data's verified rewrites made no significant difference against run 3.** The
  mix of ops differs. Run 4-AD's `arccosh` uses the natural log and our verifier accepts it, where run 3's used log2;
  its `rgb_to_grayscale` is also accepted. It loses `cdist`, and its `sinc` passes Keras's tests but not our
  verifier. On the clean queue, answers passing both Keras's tests and our verifier are 3 against 3.
- Run 3 stays the released model (addendum 6, section 2). Run 4-AD's adapter is released separately as an
  ablation: [`Bond789/kerasops-qwen3.5-4b-4ad-lora`](https://huggingface.co/Bond789/kerasops-qwen3.5-4b-4ad-lora)
  (`notebooks/kaggle_release_4ad.ipynb`).
- **What it shows:** with the target library's real function layout stated in the blueprint (a few sentences,
  replacing the pilot's "use only `backend.ops.*` calls"), and with prompt rephrase and deduplication off,
  Adaptive Data's verified yield on framework-internal code went from 38% to 85%. The changes were made together,
  so the gain is not attributable to the blueprint alone; the drop in invented paths (54.7% to 0.2% of rows)
  points to it.

## Takeaway for Adaptive Data on code
Adaptive Data's rewrites are fluent and score well, and its repairs of code shown in the prompt are often
correct. For code that targets framework internals, we suggest gating Adaptive Data's output with an
execution check, like our verifier. Nothing in a general judge's view tells `backend.ops.multiply` (does not
exist) from `backend.ops.numpy.multiply` (correct).

The path-fix result makes this concrete: once Keras's private layout is fixed, 82% of the rewrites verify. A
single mechanical check (does every called function exist?) run on Adaptive Data's output, or a short list of the
target library's real function paths in the blueprint, would likely have flagged or prevented most of the rejected
rewrites behind the 38% → 82% gap. Run 4-AD (above) then tested the blueprint change, together with prompt
rephrase and deduplication turned off: 85% of changed-code rewrites verified as written.
