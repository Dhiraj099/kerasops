# Selection protocol, addendum 2: run 3, held-out v2 and verified sampling

Status: DRAFT until committed to the HF dataset repo. It must be committed before any held-out v2 task
is graded, before any v4 training row is written, and before any non-greedy sample is generated.
The original `SELECTION_PROTOCOL.md` and `SELECTION_RESULT.md` (run 2a selected) remain in force
except where this addendum says otherwise.

## 1. Run 3 is the final training run
- **Model:** run 3 is a fresh LoRA on `Qwen/Qwen3.5-4B` (not warm-started), trained by Adaption
  AutoScientist with the same settings as runs 1/2a/2b.
- **Data (v4):** v3 plus about 500-600 new rows, keeping the repair share around 40%.
- **Where v4's design comes from:**
  - New task families and repair types come only from the held-out v1 error analysis
    (`runs/r1_heldout_error_analysis.md`) and the held-out v1 failure categories of runs 1/2a/2b:
    forward-fidelity repairs from small maths mutations, boundary-guard tasks and repairs,
    invalid-`backend.ops` and Python-hygiene repairs, and dtype-promotion repairs.
  - No Keras-op (headline) answer or failure is used to design v4.
  - Each v4 family records which analysis line it addresses.
- **No run 4.** Whatever held-out v2 shows, there is no further training run.

## 2. Held-out v2 replaces held-out v1 for selection
- **v1 is retired from selection.** Held-out v1 (128 tasks) shaped v4's design, so it is now a
  diagnostic set only.
- **Held-out v2:**
  - New applied-science formula tasks, written to the **same recipe and format** as v1
    (`scripts/synth_catalog_heldout.py`), with about 30% singular-point tasks as in v1.
  - Committed before any v4 row exists, and never used for training.
  - Every reference is verified by `synth_build.py` (5 gates x 4 backends).
- **Overlap checks:**
  - Before commit: held-out v2 names are disjoint from all training catalogs, eval ops, held-out v1
    and public `keras.ops`; the max code-token Jaccard against v3 training rows is <= 0.46,
    the v1 standard.
  - After v4 is built: v4 is checked against held-out v2 the same way, and any v4 row over the
    threshold is dropped.
- **The authors were not blind to v1's errors.** They had seen the held-out v1 error analysis,
  so v2 is not described as blind-authored. The safeguard is order and recipe: v2 is fixed and
  committed first, using v1's domain mix, before v4 exists.

## 3. Selecting between run 2a and run 3
- **Rule:** greedy pass@1 on held-out v2 (5 gates x 4 backends). On a tie, the Adaption win rate
  decides, with the caveat that win rates come from different data splits.
- **Order:** decided and committed before run 3 is graded on any Keras op.
- **If run 3 does not win on held-out v2, run 2a stays the released model**, even if run 3 scores
  higher on the Keras ops (rule 4 of the original protocol: reported, not acted on).

## 4. Reporting
- Every model (base 4B, run 1, run 2a, run 2b, base 9B, run 3) is reported on every split:
  held-out v1 (diagnostic), held-out v2, the clean queue (headline), the exposed queue, all queue
  ops, recent gold and all 53 Keras ops.
- Deltas are matched to each model's own base.
- Keras-op counts are strict: the TF-free Keras test selection, plus the TensorFlow-referenced
  correctness tests that the TF-free selection skips, run with TensorFlow installed. TF-free counts
  are given alongside.

## 5. Verified sampling (`verified@8`), a separate system-level result
1. **Scope:** only the 53 real Keras ops (clean queue, exposed queue, recent gold). It is never
   run on held-out v1 or v2, where the 5-gate verifier is the grader.
2. **Primary metric unchanged:** greedy pass@1 stays the primary model metric and headline.
   `verified@8` is labelled as a system-level result, is never used for model selection, and is
   never pooled with greedy passes.
3. **Models:** the final selected adapter and its base model `Qwen/Qwen3.5-4B` as a control.
4. **Fixed budget:**
   - k = 8 candidates per op, thinking off, at most 1,536 new tokens.
   - Slot 0 is greedy. Slots 1-7 sample at temperature 0.7 and top_p 0.95, with fixed seeds 1..7.
5. **Verifier (never sees Keras's unit tests):**
   - Candidates are checked in the order 0..7 by Gate 1 lint and Gates 2-5 on numpy, jax, mlx and
     openvino, each using that backend's existing native op as the reference on synthetic and
     boundary inputs.
   - Input specs for each op come from its public signature and docstring, and are committed with
     this addendum's implementation before any sample is generated.
   - The first candidate that passes everything is graded once by Keras's tests (strict, as in §4).
   - If no candidate passes, the system abstains, which counts as a fail. Precision on accepted
     candidates is reported too.
6. **Transparency:**
   - All 8 slots' verifier outcomes are logged.
   - `verified@k` for k in {1, 2, 4, 8} is reported from the same run, next to greedy pass@1.
