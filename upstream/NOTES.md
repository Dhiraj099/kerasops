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
