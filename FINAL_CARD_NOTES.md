# Notes for the final card pass (internal; not uploaded)

> **Superseded working notes.** The final cards replace everything here. Some figures in this file were
> corrected later: for example, run 3 releases 3 patches, not 5 (`patches/INDEX.md`).

Gemini's v1.15 review, checked by Claude against the files. Corrections are marked **[corrected]**.

## A. The rule-4 paragraph (MODEL_CARD, KAGGLE_MODEL_DESCRIPTION, HACKCULTURE_SUBMISSION)
> Under our pre-registered selection rule (`SELECTION_PROTOCOL_ADDENDUM_2.md` §3), Run 3 was selected over Run 2a
> on held-out v2 (`91/103` vs. `88/103`, exact McNemar `p = 0.63`; `SELECTION_RESULT_2.md`) before any Run 3
> Keras-op result was graded.
>
> On the 53 real Keras ops, Run 3 scores below Runs 2a and 2b:
> - strict `10/53` vs. `12/53` and `12/53`;
> - genuine `8/53` vs. `9/53` and `11/53`;
> - clean queue `5/32` (genuine `5/32`) vs. `6/32` (`5/32`) and `7/32` (`7/32`).
>
> No pair of trained runs differs significantly on either held-out set (`p = 0.12–0.87`). So we follow
> Protocol Rule 4: this gap is reported and not acted on, and Run 3 stays the released model, to avoid
> selecting on the test set.

Run 2b is named once, in the rule-4 bullet under each results table:
> Among all trained runs, Run 2b (`Qwen/Qwen3.5-9B`, v3) has the highest real Keras-op score (`7/32` clean queue,
> `12/53` strict / `11/53` genuine; `+21.9 pp` / `+22.6 pp` vs. Base 9B). Run 3 remains the pre-registered
> release model under Addendum 2.

## C. Submission "brief description" (≤ 200 words; `[V8]` = verified@8 result)
> **The problem.** Keras 3's backend-agnostic fallback mode (`KERAS_USE_BACKEND_AGNOSTIC_OPS=1`) lowers the cost
> of adding new ML hardware backends. But untuned `Qwen/Qwen3.5-4B` scores **0/32** on Keras's clean op queue and
> **1/53** across all 53 Keras ops. It fails on private Keras internals, not on maths.
>
> **The result.** Our pre-registered selected model is **Run 3** (`Qwen3.5-4B` LoRA, trained on 2,298
> 4-backend-verified rows). It improves:
> - held-out v2 from **8/103 → 91/103 (88.3%)**;
> - the clean queue from **0/32 → 5/32 (15.6%, strict and genuine)**;
> - all 53 Keras ops from **1/53 → 10/53 strict (8/53 genuine)**, yielding 5 zero-edit Keras patches.
>
> Our test-blind `verified@8` system reaches `[V8]`.
>
> **Findings from our verifier:**
> - untuned models fail on Keras internals;
> - an integer-truncation bug in merged `squareplus` (fixed, 24/24);
> - OpenVINO `max`/`min` ignore `NaN`;
> - a native-passthrough blind spot in test-based grading.
>
> **How we used Adaption:**
> - **AutoScientist:** 4 controlled SFT runs.
> - **Visualize:** 6 checked charts of how the data grew from v2 to v4 **[corrected: not "guiding v2→v4"]**.
> - **Adaptive Data:** a pre-registered 300-row pilot. The grade went D→A and 107 rewrites were verified
>   (38%), so it stopped at our gate.
>
> Open weights, datasets, patches and the verifier Space are on Hugging Face and Kaggle.

## D. Pre-emptions for a skeptical judge
1. **"Run 3 is worse on Keras ops."** Selection was pre-registered on held-out v2 and recorded before Run 3's
   Keras grading. No pair of trained runs differs significantly (`p = 0.12–0.87`). Rule 4: reported, not acted on.
2. **"Adaptive Data was not used to train."** We ran a pre-registered pilot with a 4-backend execution gate,
   released the 107 verified rewrites (judge grade D→A), and obeyed the pre-committed stop gate (38% code
   verified; 40% strict check failures).
3. **"5/32 is small."** **[corrected: "every pass is a patch" was wrong.]** Each of the 5 queue ops Run 3 passes
   genuinely ships as a zero-edit, ruff-clean patch that passes 100% of its unit tests on 4 backends (with the
   TF-referenced tests). Mean NumPy test pass rate rises from 8.0% to 57.0%, with 13 near-misses at ≥90%;
   verified@8: `[V8]`.
4. **"You amended the protocol twice."** **[corrected wording]** Each protocol file was committed before what
   it governs:
   - `SELECTION_PROTOCOL.md` before any trained-model evaluation;
   - Addendum 2 before any v4 row;
   - `SELECTION_RESULT_2.md` before Run 3's Keras grading;
   - Addendum 3 before any pilot row was inspected. The 3-credit pilot had already been launched; its rows were
     read only after the commit.

   The strict stop gate was obeyed even though a later lenient check gave 10%.
5. **Rule 2: authorship.** **[corrected: do not claim the verifier architecture as Dhiraj's alone]**
   - **Contributions:** the wording must be confirmed by Dhiraj. Draft:
     - **Dhiraj:** project idea and direction as a Keras contributor, every decision, running all Adaption and
       Kaggle jobs, final review.
     - **Claude (AI assistant):** code, the grading harness, the verifier and the analysis.
     - **Gemini (AI assistant):** synthetic task catalogs, document drafts and reviews.
   - Per-patch provenance is in `patches/INDEX.md`.
6. **Compute (add one line to README, MODEL_CARD, HACKCULTURE_SUBMISSION).** Training ran on Adaption
   AutoScientist. All generation ran on free Kaggle T4 x2 (fp16; T4 has no bf16), as Addendum 4 pre-registers.
   Grading runs on CPU. So every number can be reproduced at zero cost by anyone with a Kaggle account. Do not
   move repair rounds to other GPUs: attempt 0 (verified@8) was generated on T4, and changing hardware mid-protocol
   changes numerics.
7. **repair@4 disclosures (for the repair@4 report and VERIFIER_KNOWN_LIMITATIONS).**
   - Code shown in a repair prompt is capped at 6,000 characters (`MAX_CODE_CHARS` in `scripts/repair_loop.py`,
     commit 63730f7 at 03:13 Dec 10: one minute after Addendum 4 and before any verified@8 result). The addendum
     text does not mention the cap. Round 1 hit it twice: run 3 `gold:i0` (a runaway 30,279-character answer) and
     base 4B `queue:ptp` (6,467).
   - Report wording: the categories use the training names, but the frozen op verifier words its details
     differently from the synthetic-row verifier ("values differ at 12 positions (max abs diff ...)" against
     "Value mismatch (random, (4, 3)): max_diff=..."). Three categories never appeared in training reports:
     native_passthrough, symbolic_or_jit_violation, syntax_error.
   - Round 1: run 3 repeated its code unchanged in 30/43 answers (whitespace-normalized): forward_mismatch 23/31,
     dtype 3/3, passthrough 4/5, but 0/3 for symbolic/JIT reports and 0/1 for syntax. Base 4B: 1/52 repeated;
     11/52 base answers hit the 1,536-token limit.
   - The verifier rerun on run 3's round 1 gave identical (verified, category) results for all 43.
8. **Data: known limitations and the next version (DATASET_CARD).** Measured on `data/sft_full_v4.jsonl`, Dec 10:
   - **Integrity:** 2,298 rows; 0 duplicate prompts; 0 training ops among the 53 Keras eval ops or held-out v1/v2.
   - **Mostly invented ops:** 679 distinct ops. A quick name check finds only about 40 real library-style names
     (`nanmean`, `cov`, `fmod`, ...), plus 72 rows from 36 real Keras commits. Real-API semantics (axis, offsets,
     indexing modes, tensordot axes), where run 3's real-op failures are, are under-represented. This fits
     88% on held-out synthetic tasks against 19% on real ops.
   - **Repair rows are single planted mutations:** 940 rows (41%). The broken code is 93% identical to the fix
     (median difflib ratio; 10th percentile 0.61). This fits run 3 repeating its code under repair@4.
   - **Next version:** a real-API task pool; repair rows from real model failures; fewer near-copy repairs;
     verified self-samples. Not used for run 4, which keeps v4 by protocol.
9. **CORRECTION: `squareplus` is a known upstream bug, not a new discovery.**
   - keras-team/keras#23702 (open since Sep 21, 2026) already says the backend-agnostic `_squareplus` fallback
     casts its result to the input dtype and needs the float cast.
   - PR #24163 (merged Nov 11) promoted int/bool in the native backends and in `compute_output_spec`, but left
     the fallback's cast. The fallback is unchanged on master (checked Dec 10).
   - Cards must say: "independently reproduced a known open bug (#23702) in merged Keras code; our patch
     takes the agnostic-path tests from 5/13 to 24/24". Never "we found a new bug". Do not file a duplicate
     issue. Optionally, Dhiraj comments on #23702 with the repro and the patch.
   - OpenVINO `max`/`min` ignoring NaN: not found in keras-openvino issues (#100 does not cover reductions;
     PR #54 fixed elementwise `maximum`/`minimum`). Re-test on the latest keras-openvino before any issue is
     filed (Dhiraj files it himself if he wants).
