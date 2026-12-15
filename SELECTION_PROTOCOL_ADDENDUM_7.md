# Selection protocol, addendum 7: a fresh real-world test (ops Keras merged after our freeze)

Committed **before any model has answered these tasks**. No completion, verdict or test outcome of any model on
them exists. The only code graded so far is the harness controls below: the maintainers' own fallbacks, and
deliberately broken ones.

## 1. Why
Our real-op result rests on 53 Keras ops chosen on Dec 8–9. Since our Keras pin (`5c5480d`, Dec 7), Keras's
maintainers have merged backend-agnostic fallbacks for more ops, together with tests written for them. None of
those ops can be in our training data as a target, because no fallback for them existed when the data was built.
This is a test that looks forward in time: the questions were set after the model was frozen.

## 2. The set (mechanical, not hand-picked)
- **Definition** (`scripts/build_fresh_tasks.py`): every public op in `keras/src/ops/*.py` that meets all three
  conditions:
  - it has no `_<op>` helper at our pin;
  - it has one at Keras master `a228dc2` (Dec 15, fetched Dec 16 about 04:00 IST);
  - it is not one of our 53.
- **9 ops:** isin (#24498), isneginf (#24497), isposinf (#24539), isreal (#24542), kron (#24558),
  percentile (#24597), rot90 (#24607), searchsorted (#24609), select (#24610).
  - Five more fallbacks merged in the same window are for ops already in our 53: kaiser, lcm, logaddexp2,
    ptp and trapezoid. They stay where they are.
- **Training-data check:** none of the 9 is a training target (`def _<op>(`) in any data version (v2, v3, v4,
  v4+AD). Three names do appear, never as an implementation:
  - isneginf and isposinf as calls to the native op used as a building block (e.g.
    `backend.ops.numpy.isneginf(x)`);
  - percentile in docstring text.
  - Appearances in v4, run 3's data: isneginf 31, isposinf 3, percentile 8. The v4+AD data adds select 4.
  - Hence a pre-registered subset: **the 6 ops never named in run 3's training data** (isin, isreal, kron,
    rot90, searchsorted, select).
- **Prompts:** built exactly like the 53 eval tasks (`build_tasks.public_parts` + `build_prompt`), from the
  **pin's** source, where no fallback existed yet. The model sees what it would have seen on Dec 7. The
  maintainers' code is never shown to a model.
- **File:** `data/tasks_fresh.jsonl`, fixed by this commit.

## 3. Grading (fixed now)
- **Where:** each answer's `_<op>` replaces the maintainers' helper in a Keras master worktree (`a228dc2`),
  through the grader's usual splice (`scripts/keras_test_grader.py`, Gate 1 lint included).
- **What runs:** the op's tests run on numpy, jax, mlx and openvino with the backend-agnostic path forced on
  (`force_agnostic_plugin`).
- **Tests per op:** pinned in the task file (`test_ids`): the grader's usual name rule, plus every test in the
  op's own test class. Master tests kron only through `KronTest(BinaryOpTest)` and rot90 mostly through
  `NumPyTestRot90`.
  - Counts: isin 114, isneginf 26, isposinf 26, isreal 26, kron 261, percentile 28, rot90 66,
    searchsorted 26, select 2.
  - select has only 2 tests (one test, run with and without the flag), so a pass on select is weak evidence.
    We say so wherever it is reported.
- **Strict:** Gate 1 passes, and every pinned test passes on all 4 backends. **Genuine:** strict, and not a
  native passthrough (`scripts/passthrough_audit.py`). No TF-referenced tests apply: none of the 9 is an image
  op. No verifier verdict: the frozen verifier has no specs for these ops, and we do not add any.
- **Harness controls, recorded before any model answer** (`runs/fresh_control_*`):
  - the maintainers' own fallbacks pass all 575 pinned tests on all 4 backends, both in place and spliced
    through the grader as if they were an answer (9/9);
  - a broken fallback (same guard, returns zeros) fails 9/9.

## 4. Models and generation
- **Settings:** exactly those of every earlier run (`scripts/generate.py`): greedy, thinking off, at most 1,536
  new tokens, batch 4, Kaggle T4. One answer per op.
- **Primary:** run 3 (the selected adapter, `Bond789/kerasops-qwen3.5-4b-lora`) against base `Qwen/Qwen3.5-4B`.
- **Secondary:** run 4-AD (`Bond789/kerasops-qwen3.5-4b-4ad-lora`) against base 4B.
- **Descriptive:**
  - runs 1 and 2a against base 4B, and run 2b against base `Qwen/Qwen3.5-9B`, if their (unpublished) adapters
    can be attached in the same Kaggle session. A run that cannot be attached is reported as not run, never
    left out silently.
  - `qwen3.5-397b` through Adaption (`scripts/adaption_reference.py --model qwen3.5-397b --tasks
    data/tasks_fresh.jsonl --tag fresh`): as asked, and with paths fixed post hoc (`reference_path_fix.py`),
    as in Addendum 5.
  - the 27B tier, per `PHASE2B_SCALING_PROTOCOL.md`.
- **Notebook:** `kaggle_fresh.ipynb`. The task file is embedded, and its sha256 is checked against this
  commit's file.

## 5. Reporting
- **Reported whatever it shows:**
  - per-op pass/fail for every model;
  - strict and genuine counts on all 9 ops and on the 6-op subset;
  - an exact two-sided McNemar test for run 3 against base 4B.
- **Power, stated now:** with 9 ops, even 5 discordant pairs all one way give p = 0.0625. So this test can
  show that the gain carries forward in time, but it can confirm it at p < 0.05 only with 6 or more one-sided
  discordant pairs. We will not call a smaller result significant.
- **Pooled, also stated now:** 53 + 9 = 62 real ops, run 3 against base 4B, exact McNemar. This is a secondary
  analysis.
- **Selection unchanged:** run 3 stays selected and its clean-queue result stays the headline. Nothing here is
  used to choose anything.
