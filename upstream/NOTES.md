# Upstream Keras: facts for Dhiraj's PR and issue comment

These are checked facts only. Keras's AI-Assisted Contribution Policy (CONTRIBUTING.md) requires the PR and
comment to be written, understood and answered by Dhiraj, with AI use disclosed. Nothing here is opened or
posted by Claude.

Checked on 2026-12-15 against keras master `ca9d142f1cc606d8335dbbe6fce0c23ad81ff449` (Dec 14, 2026).

## 1. PR: test `arccosh` on its domain (`arccosh_domain_test.patch`)

**The gap.** `NumpyOneInputOpsCorrectnessTest.test_arccosh` uses `x = [[1, 0.5, -0.7], [0.9, 0.2, -1]]`.
arccosh is defined only for x >= 1, so 5 of the 6 inputs give NaN on both sides, and only x = 1 (where the answer
is 0) is checked. The other arccosh tests check shapes and dtypes only.

**The change.** Two lines in `keras/src/ops/numpy_test.py`: inputs `[[1, 1.5, 2], [3, 10, 100]]`, with a comment
that arccosh is defined only for x >= 1.

**Verified:**
- With the real op, the changed test passes on numpy, jax, torch, tensorflow and openvino (`pytest
  keras/src/ops/numpy_test.py -k arccosh`).
- With `arccosh` replaced by a log2 version, `log2(x + sqrt(x² - 1))`, the current test **passes** and the
  changed test **fails** (numpy backend).

**Why it matters.** Backend-agnostic fallbacks (keras#24167) are tested by these same tests. Our run 3 model
wrote exactly such a log2 `arccosh` fallback: it passes every Keras test while being 44% too large for every
x > 1 (1.900 instead of 1.317 at x = 2). Our test-blind verifier caught it.

**Authorship to disclose:** the test change was written with Claude (AI-assisted), and found through the
KerasOps project; it is not model output.

## 2. Comment on keras#23702 (`squareplus` returns integers for integer inputs on the agnostic path)

- Master's `_squareplus` (keras/src/ops/nn.py, line 321) still ends with `return backend.ops.cast(y, dtype=x.dtype)`,
  so integer inputs come back as truncated integers on the backend-agnostic path, while the native path returns
  floats.
- Open PR keras#24300 (head `0da11f39b`, Nov 19) rewrites `_squareplus` but keeps the same cast (line 331 of
  its `nn.py`), so it would not fix this.
- Our reproduction (`scripts/repro_squareplus.py`, `patches/squareplus.patch`): with the agnostic path forced
  on, the merged code passes 5 of the 13 existing squareplus tests on each backend; with the cast removed and
  float promotion kept, 13/13, and 24/24 once the tests are parameterized over both paths (keras@5c5480d).
- Authorship to disclose: the patch was written with Claude, not model output.

## 3. Update, Dec 16 (Keras master `a228dc2`, Dec 15)

- **Open backend-agnostic PRs by a maintainer** (all three opened Dec 14–15): sinc (#24627), signbit (#24628),
  slogdet (#24637). The maintainer works through `numpy.py` roughly alphabetically. No PR touches rsqrt, cdist
  or arccosh.
- **sinc: don't file ours.** Run 3's sinc answer was committed on Dec 10 (`runs/completions_r3.jsonl`), four days
  before #24627. It takes the same approach as the maintainer's version:
  - promote to float;
  - mask x = 0;
  - divide sin(πx) by πx on a safe input;
  - return 1 at 0.

  Graded on #24627's branch (head `9d00ca77f`), it passes all 26 sinc tests that the PR adds or changes, on numpy,
  jax, mlx and openvino (`runs/sinc_r3_vs_pr24627_tests.jsonl`). This is a post-hoc, descriptive check: the
  approach is a standard one (NumPy's own sinc is similar), so it illustrates the task, it does not prove
  anything new.
- **rsqrt and cdist:** `patches/rsqrt.patch` and `patches/cdist.patch` (run 3, code unedited apart from ruff
  formatting) still apply to the new master. No PR exists for either.
- **arccosh, a second option:** `upstream/patches/arccosh.patch` (`scripts/make_upstream_patches.py`) combines
  run 4-AD's arccosh, which uses the natural log, with the domain test change from section 1.
  - **Code:** run 4-AD's answer is unedited apart from ruff formatting. Run 4-AD is the pre-registered Adaptive
    Data ablation (addendum 6), not the selected model.
  - **Tests, at master `a228dc2`:**
    - the op's tests pass on numpy, jax, mlx and openvino, both normally and with the agnostic path forced;
    - the full `numpy_test.py` passes on numpy (7,915 passed / 821 skipped) and jax (8,560 / 176);
    - with run 3's log2 version swapped in, the new correctness test fails on the agnostic path.
  - **Choice:** the standalone test PR (section 1) is smaller and the likelier merge. This patch is the version
    for a fallback PR.

## 4. Status, Dec 17

- **Dec 16, ~23:30 IST:** Dhiraj opened section 1's test fix as
  [keras-team/keras#24655](https://github.com/keras-team/keras/pull/24655), in his own words, with the AI
  disclosure. The patch applied cleanly to that day's master.
- **Keras's PR policy then moved it to draft automatically.** Every external PR must link a keras-team/keras
  issue assigned to its author (`keras-team/shared-workflows`, `scripts/pr-approved-issue.js`), and #24167 is not
  assigned to him.
- **The fix the bot asks for:** open an issue for the change, have a maintainer approve and assign it, link it
  with `Fixes #…`, then mark the PR ready for review. That needs a maintainer, so the cards say "awaiting
  maintainer approval".
- **Dec 17, ~00:45 IST:** Dhiraj opened [keras-team/keras#24656](https://github.com/keras-team/keras/issues/24656)
  for the change, asking a maintainer to approve it and assign it to him (AI use disclosed), and added `Fixes #24656`
  to #24655's description.
