---
title: KerasOps Verifier
emoji: 🧪
colorFrom: red
colorTo: gray
sdk: gradio
app_file: app.py
pinned: false
license: apache-2.0
short_description: Check a Keras op fallback with Keras's tests and a verifier
---

# KerasOps Verifier

> **Where to run it.** Hugging Face now needs a PRO subscription to host Gradio Spaces on free CPU, so this app is not
> hosted. The same checks run free in the [verifier notebook on Kaggle](https://www.kaggle.com/code/dhirajmatam/kerasops-verifier)
> (`kaggle_verifier.ipynb`, which imports `verify_core.py` from this folder), or locally:
> `pip install -r requirements.txt && python app.py`. The hosted Space is a static
> [results explorer](https://huggingface.co/spaces/Bond789/kerasops).

Paste a backend-agnostic `_<op>()` helper for a Keras op (or a full model answer with a ```python block)
and the Space checks it the way the KerasOps evaluation does:

1. **Gate 1 (contract lint):** private `_<op>` helper, the `config._use_backend_agnostic_ops()` dispatch guard,
   only `backend.ops.*` calls, no imports, no public `keras.ops`, no data-dependent shapes.

   **1b. Native-passthrough check:** the fallback path must not call the native op it replaces
   (`backend.ops.numpy.<op>` outside the guard). Such a helper passes Keras's tests on every backend that has
   the native op but implements nothing for a backend without it, so it is not a genuine fallback. The tests
   still run if you keep the option ticked, but the verdict is at best **passes tests, not genuine**, never PASS.
2. **Keras's own tests** for that op, on the numpy and jax backends (CPU), with the backend-agnostic path
   forced on, after splicing the helper into a checkout of Keras pinned at
   `5c5480d819bbc0d9c300b1593c6e22b9f9b3337e`.
3. **Check 3, the test-blind verifier** (`op_verifier.py` + `verifier_specs.py`, the project's frozen verifier,
   synced unchanged): for the 53 eval ops, it compares the helper with each backend's native op on its own
   inputs. It checks values and dtypes, plus gradients and JIT on jax. It never reads Keras's tests, so it
   catches mistakes they miss.
   - **Example:** run 3's `arccosh` uses log2 instead of the natural log, and still passes every Keras test,
     because Keras's only arccosh value test uses inputs ≤ 1.

**PASS** = Gate 1 + all selected tests on every backend + check 1b (genuine) + check 3 accepts (for ops it has
a spec for). Gate 1 + tests alone is the *strict* count used in the project's tables.

**Presets** (Verify tab) show one case for each check:
- run 3's `sinc` passes everything;
- run 3's `arccosh` is caught only by the verifier;
- run 2a's `cross` calls the native op (check 1b);
- a broken `hypot` (it forgets to square x2) fails both Keras's tests and the verifier.

The `squareplus` bug (keras-team/keras#23702) is reproduced by `scripts/repro_squareplus.py` in the dataset
repo. This Space can't run `nn_test.py`, which needs torch to collect.

The full evaluation also runs mlx and openvino; this Space uses numpy and jax to stay fast on CPU
(about a minute per check, Keras's tests and the verifier; the first run after the Space wakes up also waits for the
Keras checkout). Pasted code that tries to import modules or reach the system is blocked before it runs.

**Examples tab:** greedy answers for the 53 eval Keras ops from two sources, **Base Qwen3.5-4B** (untrained) and
**Run 3 (selected adapter)**, each with its recorded grade (strict for run 3), a *genuine* flag from the
project's passthrough audit, and the verifier's recorded verdict (4 backends).

## Results (selected model: run 3)

Run 3 (4B, data v4) was selected by the pre-registered protocol on held-out v2 only, before any of its
Keras-op results were graded (`SELECTION_RESULT_2.md`). Keras-op cells are strict / genuine.

| Split | Base Qwen3.5-4B | **Run 3 (selected adapter)** |
|---|---:|---:|
| Held-out v2 (103, selection metric) | 8 | **91 = 88.3%** |
| Clean queue (32, headline) | 0 / 0 | **5 / 5 = 15.6%** |
| All queue (36) | 0 / 0 | 6 / 5 |
| Recent gold (17) | 1 / 1 | 4 / 3 |
| All 53 Keras ops | 1 / 1 | **10 / 8 = 18.9% / 15.1%** |

Run 3's two non-genuine passes are `gcd` and `arctanh` (the fallback calls the native op). Two more of its passes are not right even though they pass Keras's tests: `arccosh` uses log2 instead of the natural log (Keras's only arccosh value test uses inputs ≤ 1), and `rgb_to_grayscale` returns float32 for integer images (Keras's dtype test is float-only). Check 3 rejects both, so 6 of
run 3's 10 strict passes pass every check here. The Examples tab shows the recorded Keras verdicts beside the verifier's.
On the Keras ops,
run 3 scores below runs 2a and 2b (12 strict each); reported, not acted on, because selection uses held-out v2.

**System result (verified@8):** the same verifier as check 3 (`scripts/op_verifier.py` in the dataset repo; the project
runs it on 4 backends), frozen before any sample and never running Keras's tests, picks the first of 8 answers it
accepts. That takes run 3 to 13/53, all genuine (clean queue 8/32), and 13 of the 18 answers it accepted pass
Keras's tests. It is never used to choose the model.

## Data (`data/`)

- `tasks_eval_v2.jsonl`, `collected_ids.txt`: the 53 eval tasks and Keras's test ids at the pinned commit.
- `completions_base*.jsonl`, `results_base_*.jsonl`: base-model answers and grades.
- `completions_r3.jsonl`: the 53 Keras-op rows of `runs/completions_r3.jsonl`;
  `results_r3_ops_strict.jsonl`: their strict grades (grader stops an op at its first failing backend).
- `passthrough_audit.json`: the project's check-1b audit (`scripts/passthrough_audit.py`), used for the
  *genuine* flags.
- `verifier_retro_base4b.jsonl`, `verifier_retro_r3.jsonl`: the verifier's recorded verdicts on the greedy answers
  (4 backends), shown in the Examples tab.

`op_gate_checks.py`, `keras_test_grader.py` and `force_agnostic_plugin.py` are unmodified copies of the
project's `scripts/` files; `native_passthrough` in `verify_core.py` is copied from `scripts/op_verifier.py`.
Self-test: `python selftest.py` (no gradio needed).

Part of KerasOps, built for the Adaption "Adaptive Intelligence Challenge". Links to the model, dataset and code
repositories are on the About tab.

