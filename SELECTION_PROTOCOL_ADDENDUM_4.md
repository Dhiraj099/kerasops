# Selection protocol, addendum 4: verifier-guided repair (`repair@4`), a second system-level result

Status: pre-registered in this commit **before any verified@8 result** has reached the analyst. When it
was written, neither `runs_v8_r3.zip` nor `runs_v8_base4b.zip` had been received, no verified@8
sample had been seen, and no verifier or Keras-test outcome of any verified@8 slot existed.
Nothing below changes `SELECTION_PROTOCOL_ADDENDUM_2.md` §5 (verified@8), the selection (run 3,
`SELECTION_RESULT_2.md`), or any reported greedy result.

## 1. What it is
Our training data teaches repair: 940 repair rows pair failing code and the verifier's report with the
verified code. `repair@4` uses that skill at test time:

1. **Attempt 0** is the model's greedy answer: slot 0 of the same model's verified@8 run (greedy,
   thinking off, ≤ 1,536 new tokens).
2. **The verifier checks it.** This is the frozen verified@8 verifier (`scripts/op_verifier.py`,
   `scripts/verifier_specs.py`, as committed in f58fd00). It never sees Keras's tests: Gate 1 including
   `native_passthrough`, then Gates 2-5 against each backend's native op on numpy, jax, mlx and openvino.
3. **If the answer is rejected, a repair prompt is built in the exact training format**
   (`scripts/synth_build.py`). The task's prompt is cut before its final instruction line, followed by:
   ~~~text
   A previous attempt failed verification:
   ```python
   <the rejected answer's code>
   ```
   Verifier report: <category>: <details joined by " | ", first 400 characters>

   Write the corrected `<spec>` plan and backend-agnostic `_<op>` implementation.
   ~~~
   - **`<category>`** uses the training names:
     - gate2_forward → forward_mismatch;
     - gate4_dtype → dtype_promotion_error;
     - gate3_autodiff → autodiff_nan_or_error;
     - gate5_jit → jit_compile_error;
     - Gate 1 categories as they are; splice_syntax_error → syntax_error.
   - **`<details>`** are those of the first failing backend in the order numpy, jax, mlx, openvino (up to 3),
     or Gate 1's details.
4. **The model answers the repair prompt greedily,** with the same settings.
5. **Each round repairs the latest rejected answer,** using its own report. There are at most 3 repair
   rounds, so at most 4 attempts per op.
6. **The first attempt the verifier accepts is graded once by Keras's tests,** strictly (`strict_merge.py`,
   with the TF-referenced tests), and is checked for native passthrough. If no attempt is accepted, the
   system abstains, which counts as a fail.

## 2. Models, scope, reporting
- **Models:** run 3 (the selected adapter) and base `Qwen/Qwen3.5-4B` as the matched control (no adapter),
  each with its own verified@8 slot 0 as attempt 0.
- **Scope:** the 53 Keras ops only (`data/tasks_eval_v2.jsonl`), never held-out v1 or v2.
- **Reported for both models, whatever the outcome:**
  - `repair@k` for k = 1, 2, 3, 4. Attempt k must be the first accepted one; k = 1 is the greedy answer
    alone.
  - Strict and genuine counts on the clean queue, exposed queue, recent gold and all 53 ops.
  - The verifier's precision on accepted answers.
  - Every attempt, prompt and verifier report.
- **A system-level result:** never the headline, never pooled with greedy pass@1 or with verified@8, never
  used for selection. Greedy pass@1 stays the primary model metric.
- **Generation:** on Kaggle T4s with `scripts/generate.py`, greedy, one notebook run per round.
  Prompts are built by `scripts/repair_loop.py`. The same model, adapter and settings are used as for
  verified@8.
- **Fixed after this commit:** no repair-prompt format, round count or verifier change. Any bug fix to the
  tooling is disclosed in a later commit, and results from both versions are kept.
