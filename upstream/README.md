# Draft upstream patches (for Dhiraj to review, rewrite as needed, and file himself)

Claude does not open PRs or comments on keras-team/keras. These are drafts. Each one adds a model-written
fallback in the layout of the maintainers' merged ones (e.g. #24609, `_exp2`). Keras's contribution policy asks
for AI use to be disclosed; the facts needed for that are below.

| Patch | Fallback body from | Change to the model's code | Base |
|---|---|---|---|
| `patches/rsqrt.patch` | run 3, `runs/completions_r3.jsonl` (`queue:rsqrt`), committed Dec 10 | `dtypes.promote_to_float_dtype` -> `promote_to_float_dtype` (math.py's import style), `ruff format` | master `a228dc2` |
| `patches/arccosh.patch` | run 4-AD, `runs/completions_r4ad.jsonl` (`queue:arccosh`) | none except `ruff format` | master `a228dc2` |

Everything else in each patch is plumbing:
- routing the public op and its `Operation` class through `_<op>`;
- parametrizing the op's existing correctness and dtype tests with `BACKEND_AGNOSTIC_OPS`, as the maintainers do.

**The arccosh test fix.** `NumpyOneInputOpsCorrectnessTest.test_arccosh` used `[[1, 0.5, -0.7], [0.9, 0.2, -1]]`.
arccosh is defined only for x >= 1, so that input checks nothing but NaNs and arccosh(1) = 0, and the dtype test
uses ones. The patch moves the input into the domain: `[[1, 1.5, 2], [3, 10, 100]]`.
- Run 3's arccosh, which wrongly uses `log2`, passes the old test (our strict grade).
- It fails the new one on the backend-agnostic path: 1 failed, 1 passed (native) on numpy.

**Checks run on the branches** (Dec 16):
- **rsqrt:**
  - the op's tests (22) pass on numpy, jax, mlx and openvino, both normally and with the agnostic path forced;
  - the full `math_test.py` passes on all 4 backends: numpy 305 passed / 8 skipped, jax 302/11, mlx 301/12,
    openvino 257/56.
- **arccosh:**
  - the op's tests pass on all 4 backends, both ways (26 passed and 2 skipped; jax 28 passed);
  - the full `numpy_test.py` passes on numpy (7,915 passed / 821 skipped) and jax (8,560 / 176).
- `ruff format` and `ruff check` are clean on the changed files.

**Not proposed:**
- sinc: a maintainer's PR (#24627, Dec 14) is open. Run 3's sinc (committed Dec 10) takes the same approach and
  passes all 26 tests that PR adds, on 4 backends (`runs/sinc_r3_vs_pr24627_tests.jsonl`; post hoc, descriptive).
- cdist: run 3's version passes, but it duplicates input checks the public op already does; left for review.
- rgb_to_grayscale: `image.py` has no backend-agnostic fallbacks yet, so it would be a design decision for the
  maintainers.

Rebuild: `python scripts/make_upstream_patches.py <keras worktree at a228dc2>`.
