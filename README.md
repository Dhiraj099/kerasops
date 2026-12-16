# KerasOps

**KerasOps trains open AI models to write the code Keras 3 is missing on some backends (Apple MLX, Intel
OpenVINO, new accelerators), and grades every answer with Keras's own official tests.**

[![Model: LoRA adapter](https://img.shields.io/badge/%F0%9F%A4%97%20Model-LoRA%20adapter-ffcc4d)](https://huggingface.co/Bond789/kerasops-qwen3.5-4b-lora) [![Model: merged weights](https://img.shields.io/badge/%F0%9F%A4%97%20Model-merged%20weights-ffcc4d)](https://huggingface.co/Bond789/kerasops-qwen3.5-4b) [![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-code%20%2B%20every%20result-ffcc4d)](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops) [![Verifier notebook](https://img.shields.io/badge/Kaggle-run%20the%20verifier-20beff?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/dhirajmatam/kerasops-verifier) [![Results explorer](https://img.shields.io/badge/%F0%9F%A4%97%20Space-results%20explorer-ffcc4d)](https://huggingface.co/spaces/Bond789/kerasops) [![Kaggle Model](https://img.shields.io/badge/Kaggle-model-20beff?logo=kaggle&logoColor=white)](https://www.kaggle.com/models/dhirajmatam/kerasops-qwen3.5-4b) [![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

Every new backend for Keras 3 (Apple MLX, Intel OpenVINO, new accelerators) has to implement hundreds of ops,
unless each op has a *backend-agnostic fallback* built only from other Keras ops
([keras-team/keras#24167](https://github.com/keras-team/keras/issues/24167)). KerasOps fine-tunes open models with Adaption
AutoScientist to write those fallbacks: a released Qwen3.5-4B model, and a separate Qwen3.6-27B tier. Each answer is spliced into Keras and graded by **Keras's
own test suite** on numpy, jax, mlx and openvino.

**In one minute.** One greedy answer per op; an op passes only if *every* Keras test passes on all 4 backends.

| Real Keras ops | Base model | Fine-tuned | Paired p |
|---|---:|---:|---:|
| **4B (released, run 3):** all 53 ops | 1 | **10** | 0.004 |
| 4B: the 32 ops Keras still lacks a fallback for *(pre-registered headline)* | 0 | **5** | 0.06 |
| **27B tier** *(pre-registered, separate)*: all 53 ops | 3 | **18** | 0.0003 |
| 27B: the 32 ops Keras still lacks a fallback for | 1 | **10** | 0.012 |

Of the 4B's 10, 8 are genuine (2 only call the existing op) and 6 also pass our verifier. Of the 27B's 18, 16 are
genuine and 15 pass the verifier.

- **Graded the hard way.** For the real ops above there is no judge model and no answer key we wrote: Keras's own,
  unmodified test suite decides. (On 103 synthetic held-out ops, graded by our own 5 checks on 4 backends:
  8 → 91 for the 4B, 17 → 98 for the 27B.)
- **The gain holds up, within limits we report.**
  - All 6 of our training runs beat their own base model on the real ops (every p ≤ 0.031).
  - **On real ops, fixing paths explains much of the gain.** Base models whose function paths we fixed by hand
    come close (27B: 17 vs 18; 4B: 5 vs 10, p = 0.18). There, fine-tuning mostly teaches Keras's layout and
    contract. On synthetic held-out ops it adds far more (4B: 39 → 91; 27B: 43 → 98).
  - **A pre-registered fresh test found no gain for the 4B.** On 9 ops Keras merged after our freeze, run 3 and its
    base each pass 1, both only by calling the existing op. The 27B tier passes 2 genuinely (its base: 0).
- **Our verifier catches what Keras's tests miss,** such as an `arccosh` that uses log2 and still passes all 14
  of Keras's tests. That test only used inputs outside arccosh's domain; Dhiraj has opened a two-line fix upstream
  ([keras-team/keras#24655](https://github.com/keras-team/keras/pull/24655), awaiting maintainer approval). With
  8 samples per op, it accepts an answer for 18 of the 53 ops; 13 of those pass all of
  Keras's tests (the base 4B with the same system: 1). It abstains on the other 35.
- **A real-world check:** run 3 wrote a `sinc` fallback on Dec 10 (released with the model's code unedited,
  `patches/sinc.patch`). Four days later, a Keras maintainer opened a PR with the same approach
  ([keras-team/keras#24627](https://github.com/keras-team/keras/pull/24627)). Our answer passes all 26 of that PR's
  tests on all 4 backends.
- **Reported in full:** every protocol committed in git before its result; every answer and grade released,
  negative results included.

![Base Qwen3.5-4B vs KerasOps: synthetic held-out 8 to 91 of 103; all 53 real Keras ops 1 to 10 with one greedy answer (p = 0.004), 13 with verified@8; the 32 pre-registered headline ops 0 to 5 (p = 0.06), 8 with verified@8, a separate system result](docs/headline.png)

**Try it:** [run the verifier on Kaggle](https://www.kaggle.com/code/dhirajmatam/kerasops-verifier) (about 5
minutes on a free CPU) · [reproduce the results](https://www.kaggle.com/code/dhirajmatam/kerasops-reproduce) (about 25 minutes on a free T4; a fresh run from the public release reproduced 5 of 32 on numpy + jax, the same 5 ops as recorded) ·
[every number, recomputed from the raw files](docs/NUMBERS.md) · [code on GitHub](https://github.com/Dhiraj099/kerasops)

| Judging criterion | Where to look |
|---|---|
| Improvement over baseline | [Results](#results) and [Controls](#controls), with intervals and paired tests |
| Dataset | [Dataset card](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops): 643 synthetic tasks, each run on 4 backends before any row was written; leakage-checked |
| Real-world impact | `sinc` matching a later maintainer PR; an upstream test fix, [keras-team/keras#24655](https://github.com/keras-team/keras/pull/24655) with issue [#24656](https://github.com/keras-team/keras/issues/24656) ([upstream notes](upstream/NOTES.md)); [Keras patches](patches/INDEX.md) that apply to Keras master; [verifier notebook](https://www.kaggle.com/code/dhirajmatam/kerasops-verifier) |
| Use of Adaption | [How Adaption was used](#how-adaption-was-used): AutoScientist, Visualize, an Adaptive Data study, hosted inference |
| Open release | 4B adapter and merged weights on [Hugging Face](https://huggingface.co/Bond789/kerasops-qwen3.5-4b-lora) and [Kaggle](https://www.kaggle.com/models/dhirajmatam/kerasops-qwen3.5-4b); the [27B adapter](https://huggingface.co/Bond789/kerasops-qwen3.6-27b-lora); every completion and grade |

## Before and after: one real Keras op (`sinc`)
The base model's answer imports a module that does not
exist (`keras.src.dtypes`), so Keras fails to import and none of the 14 `sinc` tests can run. With its imports
removed, it still fails 12 of the 14, because it calls `backend.constant`, which does not exist either. It also
imports NumPy, which a backend-agnostic helper must not use. Run 3's answer passes all 14 on numpy, jax, mlx and
openvino, and our verifier. On Dec 14, four days after this answer was recorded, a Keras maintainer opened a
`sinc` fallback PR ([#24627](https://github.com/keras-team/keras/pull/24627)) that takes the same approach. Run 3's
answer passes all 26 of that PR's tests on the 4 backends (a post-hoc check; `upstream/NOTES.md`).

```python
# Base Qwen3.5-4B (excerpt; comments ours)
import math

import keras.backend as backend
from keras.src import dtypes          # no such module: Keras fails to import
from keras.src.config import config

import numpy as np                    # not allowed in a backend-agnostic fallback

def _sinc(x):
    ...
    pi = backend.constant(math.pi, dtype=dtype)   # no such function
    ...
```

```python
# KerasOps (run 3): passes every Keras sinc test on 4 backends
# (`dtypes` and `python_math` are already imported in keras/src/ops/numpy.py, where the helper goes)
def _sinc(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sinc"):
        return backend.ops.numpy.sinc(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    zero = backend.ops.cast(0.0, dtype)
    is_zero = backend.ops.numpy.equal(x, zero)
    safe_x = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(x), x)
    out = backend.ops.numpy.divide(backend.ops.numpy.sin(backend.ops.numpy.multiply(safe_x, python_math.pi)), backend.ops.numpy.multiply(safe_x, python_math.pi))
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(out), out)
```

Run 3's answer reuses the zero-safe division pattern of a training row, `_sinhc` (sinh(x)/x), for sinc's sin(πx)/(πx); `sinc` itself is not in the training data.

## What we built
Writing a fallback takes care: a private helper, a dispatch guard, dtype promotion and gradient-safe edge
cases. Untuned `Qwen/Qwen3.5-4B` gets **0 of 32** clean-queue Keras ops right.

KerasOps is a Qwen3.5-4B LoRA, trained with Adaption AutoScientist on 2,298 training rows from 679 tasks.
- **Training data:** the 643 synthetic tasks were each run and checked on numpy, jax, mlx and openvino; the
  other 36 tasks are merged Keras helpers, used as merged.
- **Keras-op results:** the model's answer is spliced into Keras, and **Keras's own test suite** runs on all
  4 backends.
- **Held-out results:** synthetic ops have no Keras tests, so they come from our 5 checks (contract, values
  and dtypes on all 4 backends; gradients and JIT on jax).

## Results
| | Held-out v2 (103 synthetic ops) | Clean queue (32): pre-registered headline² | All 53 Keras ops |
|---|---:|---:|---:|
| Base Qwen3.5-4B | 8 (7.8%) | 0 | 1 |
| **Run 3 (selected), one greedy answer** | **91 (88.3%)** | **5 (15.6%)**¹ | **10 (18.9%); 8 genuine**¹ |
| Run 3 + verified@8 *(separate system result)*² | – | 8 (25.0%) | 13 (24.5%), all genuine |

² The pre-registered headline is the clean queue with one greedy answer: 0 → 5 (p = 0.06, not significant). verified@8 (8 samples, keep the first one our verifier accepts) is a separate, pre-registered system result, never the headline. Controls, including a 397B model, are below.

**How it's meant to be used: a drafting tool with two checks.** Sample 8 answers for an op, keep the first one our test-blind verifier accepts, and skip the op if it accepts none. On the 53 real Keras ops, that offers fallbacks for 18 ops and skips 35. 13 of the 18 (72%) pass all of Keras's tests on 4 backends; the other 5 fail them, so running Keras's tests with the fallback path forced on, as we do, catches them before merging. Single greedy answers are often partly right: on average they pass 57% of an op's NumPy tests (base model: 8%, largely because 31 of its 53 answers cannot run at all: 21 end before a complete code block and 10 break Keras's import; those count as 0).

**In one line:** on the pre-registered headline (the 32 clean-queue ops, one greedy answer) 0 → 5; on all 53 Keras ops, those passing *every* Keras test on all 4 backends 1 → 10 (8 genuine; 6 also pass our verifier); as a verified@8 system (a separate result) it answers 18 of the 53 ops, 13 of them (72%) passing Keras's tests and our verifier, and abstains on the other 35; synthetic held-out 8 → 91 of 103 (88.3%); mean share of each Keras op's NumPy tests passed (0 when none could run) 8.0% → 57.0% (descriptive).

**Uncertainty** (Wilson 95% intervals; exact paired McNemar tests against the base model, computed after the fact; selection used only the pre-registered rule):
- held-out v2: 91/103 (80.7–93.2%); 83 tasks pass only with run 3 and none only with the base (p ≈ 2×10⁻²⁵);
- all 53 Keras ops, strict: 10/53 (10.6–31.4%); 9 against 0 (p = 0.004). Counting genuine passes only, 7 against 0
  (p = 0.016). Counting only passes our verifier also accepts, 5 against 0 (p = 0.06, not significant at 0.05);
- clean queue (32), strict: 5 against 0 (p = 0.06, not significant at 0.05);
- the verified@8 system: 13/53 (14.9–37.6%) against the base model's 1/53 with the same system; 12 against 0
  (p = 0.0005).

### Fresh test: ops Keras merged after our freeze (pre-registered)
After our Keras pin (Dec 7), Keras's maintainers merged fallbacks, with new tests, for 9 ops outside our 53: isin,
isneginf, isposinf, isreal, kron, percentile, rot90, searchsorted and select. We pre-registered a test on them
before any model answered them ([`SELECTION_PROTOCOL_ADDENDUM_7.md`](SELECTION_PROTOCOL_ADDENDUM_7.md)):
- prompts built from the Dec 7 source;
- one greedy answer per model;
- graded on 4 backends with the maintainers' tests at Keras master `a228dc2`.

The maintainers' own fallbacks pass all 9 under our harness.

| | Strict (of 9) | Genuine (of 9) |
|---|---:|---:|
| Base Qwen3.5-4B | 1 (isposinf, native call) | 0 |
| **Run 3 (selected)** | **1** (searchsorted, native call) | **0** |
| Run 4-AD *(Adaptive Data ablation)* | 5 | 3 (isneginf, isposinf, isreal) |
| Base Qwen3.5-9B | 0 | 0 |
| Untuned Qwen3.5-397B, as asked *(reference)* | 0 | 0 |
| Untuned Qwen3.5-397B, function paths fixed afterwards *(post hoc)* | 6 | 6 |
| Base Qwen3.6-27B *(27B tier's base)* | 0 | 0 |
| Base Qwen3.6-27B, function paths fixed afterwards *(post hoc)* | 3 | 3 |
| 27B tier (fine-tuned) | 5 | 2 |

- **No gain for the selected model:** run 3 against base, 1 vs 1 (p = 1).
- **Near misses:** run 3 passes 112 of 114 isin tests and 24 of 26 isposinf tests, and its percentile fails only
  on mlx. None of these counts.
- **Pooled with the 53 ops (pre-registered secondary):** base 2 → run 3 11 of 62 (p = 0.012).
- **Run 4-AD:** 3 genuine against the base model's 0 (p = 0.25, not significant). By our pre-registered rule it
  cannot replace run 3.
- **The 397B shows the pattern seen on the 53 ops.** As asked it passes none, because it calls functions that do
  not exist. With paths fixed it passes 6, all genuine. It knows these ops' semantics; our 4B model does not.
- **Not run:** runs 1, 2a and 2b, because their unpublished adapters were not attached in the Kaggle session.

Details: [`runs/fresh_report.md`](runs/fresh_report.md).

### 27B tier (pre-registered, separate; [`PHASE2B_SCALING_PROTOCOL.md`](PHASE2B_SCALING_PROTOCOL.md))
AutoScientist fine-tuned Qwen3.6-27B on our 4,216 verified rows plus 5,784 platform general-diversity rows (run
`12d2388c`; LoRA r 32, 3 epochs). It was graded exactly like run 4-AD. It selects nothing; run 3 stays the headline.

| | Base 27B (as asked) | Base 27B, paths fixed afterwards *(post hoc)* | **27B tier** | Run 3 (4B) |
|---|---:|---:|---:|---:|
| 53 real Keras ops, strict | 3 | 17 | **18** | 10 |
| ... genuine | 3 | 17 | **16** | 8 |
| ... clean queue (32) | 1 | 11 | **10** | 5 |
| ... also accepted by our verifier | 3 | 16 | **15** | 6 |
| Held-out v2 (103) | 17 | 43 | **98** | 91 |

- **Pre-registered comparison:** base → fine-tuned 3 → 18 on the 53 ops (+16/−1, p = 0.0003); clean queue
  1 → 10 (p = 0.012).
- **What the gain is:** against the paths-fixed base, +9/−8 (p = 1).
  - Fine-tuning removed invented paths (28 → 5) and rambling, cut-off answers (14 → 1).
  - 29 of its 35 failures are still wrong logic.
  - On synthetic held-out tasks it added far more than paths: 43 → 98.
- **Against run 3** (descriptive; different base models): 15 vs 6 answers that pass both Keras's tests and our
  verifier (p = 0.012).
- **Deviations, disclosed in [`PHASE2B_LOG.md`](PHASE2B_LOG.md):**
  - batch 16 instead of 8, for time;
  - two A100s;
  - grading interrupted once and resumed.
- **AutoScientist's win rate:** 0.43, the lowest of our 6 runs, for the model that does best on real ops.

Full report, with the analyses declared before any 27B answer existed: [`runs/phase2b_report.md`](runs/phase2b_report.md).

### Controls
A much larger model, and fixing function paths afterwards (same prompts and grading; details in [`REFERENCE_RESULT.md`](REFERENCE_RESULT.md)).

| | Held-out v2 (103) | Clean queue (32) | All 53 Keras ops |
|---|---:|---:|---:|
| **Run 3 (ours, 4B), one greedy answer** | **91** | **5** | **10** (8 genuine) |
| Untuned Qwen3.5-397B, as asked *(pre-registered reference)* | 16 | 1 | 1 |
| Untuned Qwen3.5-397B, function paths fixed afterwards *(post hoc)* | 77 | 12 | 18 (all genuine) |
| Base Qwen3.5-4B, function paths fixed afterwards *(post hoc)* | 39 | 3 | 5 (all genuine) |
| Run 4-AD: run 3's data + 1,918 checked Adaptive Data rewrites *(pre-registered ablation; LoRA rank 64)* | 92 | 5 (4 genuine) | 9 (8 genuine) |

- **As asked, the 397B model scores like our base model on real ops.** Run 3 leads it 10 vs 1 on the 53 ops (p = 0.012) and 76 vs 1 on held-out (p ≈ 10⁻²¹). Most of its answers call `backend.ops` functions that do not exist, such as `backend.ops.sqrt` for `backend.ops.numpy.sqrt`: our prompt does not say where each function lives, and our training data teaches it.
- **With only those paths rewritten for it afterwards, the 397B model passes more real ops than run 3** (18 vs 10; strict 13 vs 5, p = 0.096, not significant; genuine 13 vs 3, p = 0.021), while run 3 still leads on held-out (21 vs 7, p = 0.013). 6 of its 18 are merged ops it may have seen in pre-training. It is a mixture of experts (397B parameters, about 17B active), served by Adaption with up to 4,096 new tokens, against our 4B on a free T4 with 1,536.
- **The same rewrite lifts our base model to 5 of 53 and 39 of 103** ([`POSTHOC_PLAN_2.md`](POSTHOC_PLAN_2.md), planned before it ran). Run 3 still leads by far on held-out (56 vs 4, p ≈ 10⁻¹²). On the real ops its lead (7 vs 2, p = 0.18) is not significant, and only 2 of the base model's 4 new passes are ops run 3 also gained: part of run 3's real-op gain may be the function layout alone, and 53 ops are too few to say how much. 21 of the base model's 53 answers still end before a complete code block (run 3: 1).
- **Adaptive Data in training made no significant difference** (run 4-AD, pre-registered): against run 3, held-out v2 92 vs 91, the 53 ops 9 vs 10 strict, 8 vs 8 genuine and 7 vs 6 with our verifier (every paired p = 1). Individual answers changed: its `arccosh` is now correct, and it loses `cdist`.

- **What the 53 are:** the 32 clean-queue ops, 4 "exposed" ops that are close to training functions, and
  17 "recent gold" ops whose helpers were merged after our training cut-off.
- **"Strict" and "genuine":**
  - *Strict* includes Keras's TensorFlow-referenced image tests, which TensorFlow-free CI skips.
  - *Genuine* also requires that the fallback do its own computation instead of calling the native op, which
    Keras's tests can't detect.
- **¹ Two of run 3's clean-queue passes are not right, although Keras's tests accept them.**
  - `arccosh` uses log2 instead of the natural log. Keras's only arccosh value test uses inputs ≤ 1.
  - `rgb_to_grayscale` returns float32 for integer images. Keras's dtype test is float-only.

  Our verifier rejects both, as it does the 2 native passthroughs (`gcd`, `arctanh`), so 6 of the 10 pass both Keras's tests and our verifier.
- **verified@8 is a system result, never used to choose the model.** It draws 8 answers and keeps the first one
  our verifier accepts. The verifier never sees Keras's tests. The system offers an answer for 18 of the 53 ops.
  13 of those pass Keras's tests and 5 fail them, and for the other 35 ops it abstains. The base model with
  the same system gets 1/53.
- **Run 3 was selected on held-out v2,** by a rule committed in git before its Keras results existed. Runs 2a
  and 2b score a little higher on the real ops (12/53 strict). We report that and do not switch. Rule 4 of our
  selection protocol says the choice stands even if a non-selected run scores higher on the clean queue
  (`SELECTION_RESULT_2.md`).

**At a glance:**
- **Patches:** 3 of the model's answers are released as Keras `.patch` files for ops that still have no fallback
  upstream; they apply cleanly to Keras master as of Dec 15, 2026. Not submitted upstream.
- **Findings:** two blind spots in Keras's tests, and an open Keras bug reproduced and patched (patch authored
  outside the model, with Claude; not model output).
- **All three Adaption tools used:**
  - AutoScientist: 6 runs, five at 4B/9B (the fifth, run 4-AD, an Adaptive Data ablation) and a pre-registered 27B tier;
  - Visualize: 5 charts and a row lookup;
  - Adaptive Data: a gated 300-row pilot, then all 2,298 training rows for run 4-AD (85% of code rewrites verified).

## What the work produced
- **3 Keras patches from the model's own answers** (`patches/`): `cdist`, `rsqrt` and `sinc`, with the code
  unedited apart from ruff formatting. Each passes every test for its op on all 4 backends, with the agnostic
  flag at its default and forced on, **and** passes our test-blind verifier. Two more answers pass Keras's tests
  but were withdrawn: `arccosh` (wrong maths) and `rgb_to_grayscale` (wrong dtype for integer images).
- **A maintainer later wrote the same `sinc`.** On Dec 14 a Keras maintainer opened a sinc fallback PR
  ([keras-team/keras#24627](https://github.com/keras-team/keras/pull/24627)). Run 3's answer, committed on Dec 10,
  takes the same approach and passes all 26 tests on that PR's branch on all 4 backends (a post-hoc check;
  `upstream/NOTES.md`).
- **Keras's tests can pass a wrong fallback.** `arccosh` with log2 instead of the natural log is off by 44% at
  x = 2, yet it passes every Keras test: the only correctness test for arccosh uses inputs ≤ 1, where just x = 1
  is in the domain. Our verifier, which never sees Keras's tests, caught it.
- **A blind spot in test-based grading.** A "fallback" that just calls the native op passes all of Keras's tests,
  because every test backend has the native op. Our verifier catches it (`runs/passthrough_audit.md`).
- **An open Keras bug, reproduced independently and patched.** With the agnostic path on,
  `keras.ops.squareplus` truncates integer inputs, while the native path returns floats. This is tracked
  upstream in [keras-team/keras#23702](https://github.com/keras-team/keras/issues/23702), and the fallback is
  still unfixed on master.
  - **Our patch** passes all 13 existing tests with the agnostic path forced on, where the merged code passes 5.
    It passes 24/24 once the tests are parameterized over both paths (`patches/squareplus.patch`).
  - **Who wrote it:** authored outside the model (with Claude, not model output).
  - **A caveat:** the buggy merged helper is also one of our 36 gold training helpers (2 of the 72 gold rows).
- **OpenVINO's `max`/`min` ignore NaN,** unlike the other three backends.
- **A CI gap.** Three image-op correctness tests are skipped in TensorFlow-free runs. We grade with them
  included.

## What did not work, and what it shows
- **Self-repair.** In repair@4, the verifier's error report goes back to the model, for up to 3 rounds. It added
  only one op: 7/53, against verified@8's 13/53 (`REPAIR_RESULT.md`). Run 3 mostly repeats its code when shown
  an error. The training data predicts this: its repair rows fix small, planted bugs, and in them the broken
  code is a median 93% similar to the fix.
- **Scaling up.** On Dec 10 AutoScientist refused a pre-registered 27B run, because 27–35B models need at least
  10,000 training rows and we had 2,298 (`PHASE2_LOG.md`).
  - On Dec 16 we pre-registered a second attempt (`PHASE2B_SCALING_PROTOCOL.md`): our 4,216 verified rows plus
    5,784 platform general-diversity rows, with domain rows (unverified Keras code) still at 0.
  - Fine-tuned Qwen3.6-27B passes 18 of the 53 ops (base: 3), as many as the 397B with paths fixed.
  - But the base 27B with paths fixed passes 17, so on real ops fine-tuning's contribution is Keras's layout and
    contract (`runs/phase2b_report.md`). Knowing what each op computes still has to come from the base model, or
    from more real-API training data.
  - A disclosure: Addendum 2 had said there would be no further training run after run 3. Phases 2 and 2b had
    their own protocols and select nothing, but they depart from that line (`PHASE2_LOG.md`, `PHASE2B_LOG.md`).
- **Synthetic vs real ops.** Run 3 solves 88% of held-out synthetic tasks but 19% of real Keras ops. 35 of its
  43 real-op failures are logic errors. By our reading of each op's first failing test:
  - 16 are shape, axis or indexing errors;
  - 12 are numeric mismatches;
  - 5 are dtype errors;
  - 2 are coding errors.

  The mostly synthetic training data covers these real-API rules thinly ([dataset card](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops)).

## How Adaption was used
- **AutoScientist:** 6 SFT LoRA runs (4B, 9B and 27B; data v2 → v3 → v4, then v4 plus Adaptive Data for the run
  4-AD ablation, and that plus 5,784 platform general-diversity rows for the 27B tier). We fixed LoRA and loss on
  answers only. AutoScientist chose the rest, and it chose differently per run (`runs/run*_adaption_result.json`,
  `PHASE2B_LOG.md`).
- **Visualize:** 5 charts of the training data and a row lookup, each checked against the CSV (`visualize/`).
- **Adaptive Data:** a pre-registered 300-row pilot, then the full training set (run 4-AD).
  - Adaption's grade for the data rose from D to A.
  - Only 107 of 281 checkable rewrites (38%) pass our 4-backend verifier. The other 19 rows were not rewritten
    or had no reference to check against. Most failures called `backend.ops.*` functions that do not exist,
    which our own blueprint wording may have encouraged.
  - Our pre-committed gate stopped us from training on it: 40% of rows failed our prompt-integrity or format
    checks (the bar was 30%). The low code yield alone would have locked completions to the original code.
  - *Post hoc* ([`POSTHOC_PLAN_2.md`](POSTHOC_PLAN_2.md), planned before it ran): with only those function paths
    rewritten, 124 of the 174 rejected rewrites pass the same check, so 231 of 281 (82%) verify. On the code,
    Keras's private layout was the main problem. The prompt checks are unaffected, so the gate decision stands.
    Findings, the 107 + 124 released rows, and our suggestion to Adaption: `ADAPTIVE_DATA_STUDY.md`.
  - **Run 4-AD, pre-registered before it ran** ([`SELECTION_PROTOCOL_ADDENDUM_6.md`](SELECTION_PROTOCOL_ADDENDUM_6.md)):
    with Keras's function layout added to the blueprint and prompts left untouched, Adaptive Data adapted all
    2,298 training rows and **85% of its changed-code rewrites verify on 4 backends as written** (1,778 of 2,095;
    pilot: 38%). In all, 1,918 rewritten rows pass our checks (1,777 verified code changes and 141 rewrites of the spec text only). AutoScientist trained an
    ablation adapter on run 3's 2,298 rows plus those 1,918 (it chose LoRA rank 64; run 3: 32). Graded exactly
    like run 3, it is statistically indistinguishable from run 3 (held-out v2 92 vs 91; the 53 ops 9 vs 10 strict,
    7 vs 6 with our verifier; every paired p = 1), so run 3 stays the released model.

**Compute.** Training ran on Adaption. All generation ran on free Kaggle GPUs, and grading runs on any CPU
machine. So run 3's numbers can be regenerated from the released adapter, and every number re-graded from the
released completions, at no cost.
- **Greedy generation is repeatable.** In a separate session, run 3's answers came out byte for byte the same on
  all 53 ops.
- **Across repair rounds,** identical prompts gave identical answers 74 times out of 75. The exception was one
  case of GPU floating-point noise.

**Splits.**
- **Clean queue:** 32 Keras ops with no merged backend-agnostic helper at keras@5c5480d and no near-duplicate
  in the training data. `logsumexp`, `tril` and `triu` share part of a technique with training functions; they
  are kept, with that note.
- **Exposed:** `logaddexp`, `logaddexp2`, `arctanh` and `tri`, reported separately.
- **Recent gold:** 17 ops whose helpers were merged after the training cut-off.
- **Held-out v2:** 103 synthetic ops, written and frozen before the run 3 data was built, graded by the same
  5 checks.

## Links
- **Model (LoRA adapter):** https://huggingface.co/Bond789/kerasops-qwen3.5-4b-lora · Kaggle: https://www.kaggle.com/models/dhirajmatam/kerasops-qwen3.5-4b (variations `lora` and `merged`)
- **Dataset, code and all results:** https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops
- **Verifier notebook on Kaggle** (paste a helper; it runs Keras's tests on numpy and jax on CPU, plus the passthrough
  check and our test-blind verifier): https://www.kaggle.com/code/dhirajmatam/kerasops-verifier. The same checks as a Gradio app: `python space/app.py`.
- **Results explorer and landing page** (static Space): https://huggingface.co/spaces/Bond789/kerasops
- **Code on GitHub:** https://github.com/Dhiraj099/kerasops
- **Run 4-AD ablation adapter** (Adaptive Data in training; not the released model): https://huggingface.co/Bond789/kerasops-qwen3.5-4b-4ad-lora
- **Kaggle reproduction notebook:** https://www.kaggle.com/code/dhirajmatam/kerasops-reproduce (about 25 minutes on a free T4: regenerates run 3's answers and grades
  them with Keras's tests on numpy and jax; a fresh run from the public release reproduced 5 of 32 on numpy + jax, the same 5 ops as recorded, with 29 of 32 answers identical). **Results explorer:** `explorer/index.html`.
- **Every results-table number on this page,** recomputed from the raw graded files: `docs/NUMBERS.md`
  (`scripts/final_numbers.py`).

## Reproduce
See the **Reproduce** section of `MODEL_CARD.md`. In short:
1. Generate with `scripts/generate.py` (Kaggle T4).
2. Grade with `scripts/keras_test_grader.py` and `scripts/heldout_eval.py`.
3. Count with `scripts/strict_merge.py`, `scripts/passthrough_audit.py` and `scripts/final_numbers.py`.

## Use the model
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-4B", torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, "Bond789/kerasops-qwen3.5-4b-lora")   # run 3 adapter, keys already remapped for PEFT
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
import json
prompt = json.loads(open("data/tasks_eval_v2.jsonl").readline())["prompt"]  # any task's prompt
```
- **Prompts** follow `scripts/dataset_schema_and_dpo.build_prompt`.
- **Decoding:** chat template with thinking off; greedy; 1,536 new tokens.

## Repository map
| Path | Contents |
|---|---|
| `data/` | training data v2–v4 (`adaption_sft_v4.csv`, `sft_full_v4.jsonl`), eval tasks (`tasks_eval_v2.jsonl`, `tasks_heldout.jsonl`, `tasks_heldout_v2.jsonl`), mined Keras gold helpers, Adaptive Data pilot rows, repair prompts |
| `scripts/` | verification gates, Keras-test grader, verified@8 verifier, repair loop, data builders, task catalogs, Adaption launchers |
| `runs/` | every completion and graded result, audits, run records |
| `patches/` | run 3's released Keras patches, the `squareplus` fix, and withdrawn patches in `not_released/` (`patches/INDEX.md`) |
| `visualize/` | Adaption Visualize charts, each checked |
| `explorer/` | interactive results explorer (a single HTML file) |
| `space/` | The verifier: `verify_core.py` (used by `kaggle_verifier.ipynb`) and a Gradio app you can run locally (`python space/app.py`) |
| `space_static/` | The static Hugging Face Space: landing page and results explorer |
| `docs/` | `NUMBERS.md` (every results-table number, recomputed), `KERASOPS_BENCH.md` (the benchmark and a leaderboard of our 6 models plus 4 reference, control and ablation rows), `headline.png`, `RESEARCH_LOG.md` (the working log through Dec 9), release checklist |
| `kaggle_verifier.ipynb`, `kaggle_reproduce.ipynb` | check a fallback the way the project does; regenerate and grade the clean queue |
| `notebooks/` | the Kaggle notebooks that generated every recorded answer and released the weights |
| `release/` | Hugging Face and Kaggle upload scripts |

## Integrity
- **Every model-selection and evaluation protocol was committed in git before the results it governs:**
  `SELECTION_PROTOCOL.md`, then addenda 2 to 7, `PHASE2_SCALING_PROTOCOL.md`, `PHASE2B_SCALING_PROTOCOL.md` (with
  its addendum 1) and `POSTHOC_PLAN_2.md`. The outcomes are recorded in
  `SELECTION_RESULT.md`, `SELECTION_RESULT_2.md`, `REPAIR_RESULT.md` and `PHASE2_LOG.md`.
- **Later additions are disclosed where they occur:**
  - the patch-release rule, added after an audit (`patches/INDEX.md`);
  - a 6,000-character cap in repair prompts (`REPAIR_RESULT.md`);
  - Phase 2's departure from Addendum 2's "no further run" line (`PHASE2_LOG.md`), and run 4-AD's: Addendum 6
    pre-registered it as an Adaptive Data ablation that can never replace run 3.
- **Negative results are reported:**
  - run 3 trailing runs 2a and 2b on Keras ops;
  - the withdrawn `cross`, `arccosh` and `rgb_to_grayscale` patches;
  - the Adaptive Data gate;
  - repair@4;
  - the refused 27B run, and the 27B tier's real-op gain matching what fixing its function paths does;
  - the fresh test: no gain for run 3 on 9 ops Keras merged after our freeze.
- **History:** `docs/RESEARCH_LOG.md` (working log through Dec 9) and `RUN_COMPARISON.md`.

**Authorship and tools.** Individual entry by Dhiraj (Keras/KerasHub contributor: [GSoC 2025 final report](https://docs.google.com/document/d/1lSHaGIklScyBom974Uner6lNIJvKeXMZFCr_1YXhBgA/edit?usp=sharing); merged PRs keras-hub [#2290](https://github.com/keras-team/keras-hub/pull/2290) and [#2346](https://github.com/keras-team/keras-hub/pull/2346), keras-team/kinetic [#275](https://github.com/keras-team/kinetic/pull/275)), who conceived and directed the project, set the requirements for the 4-backend grading, verification gates, and pre-registered protocols, ran the Adaption and Kaggle jobs, and reviewed all results and releases. AI tools were used throughout under his direction (Claude Code for scripts, harness, grading runs, and documentation—carrying nearly all git commits; Gemini for synthetic task batches, early prototypes, and reviews).
Dhiraj's accounts: Hugging Face `Bond789`, Kaggle `dhirajmatam`, GitHub `Dhiraj099`.

Pinned: keras@5c5480d (2026-12-07), keras-mlx@ccf75b0, keras-openvino@89acd6a. License: Apache-2.0.
