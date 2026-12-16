---
base_model: Qwen/Qwen3.5-4B
library_name: peft
license: apache-2.0
language:
- en
tags:
- keras-3
- backend-agnostic
- code-generation
- lora
- sft
- adaption
- autoscientist
- qwen3.5
pipeline_tag: text-generation
datasets:
- Bond789/kerasops-backend-agnostic-ops
model-index:
- name: kerasops-qwen3.5-4b-lora
  results:
  - task:
      type: text-generation
      name: Keras 3 backend-agnostic op fallbacks (held-out synthetic ops)
    dataset:
      type: Bond789/kerasops-backend-agnostic-ops
      name: KerasOps held-out v2 (103 ops; 5 checks on numpy, jax, mlx, openvino)
      split: heldout_v2
    metrics:
    - type: pass@1
      value: 88.3
      name: greedy pass@1, % (base Qwen3.5-4B 7.8)
      verified: false
  - task:
      type: text-generation
      name: Keras 3 backend-agnostic op fallbacks (real Keras ops)
    dataset:
      type: Bond789/kerasops-backend-agnostic-ops
      name: 53 Keras ops graded by Keras's own tests on numpy, jax, mlx, openvino (keras@5c5480d)
      split: eval_v2
    metrics:
    - type: pass@1
      value: 18.9
      name: greedy strict pass@1, % (base Qwen3.5-4B 1.9)
      verified: false
    - type: verified@8
      value: 24.5
      name: verified@8 system pass rate, % (8 samples, first one our verifier accepts; all genuine)
      verified: false
---

# KerasOps: Keras 3 backend-agnostic op writer (Qwen3.5-4B LoRA)

A LoRA adapter for `Qwen/Qwen3.5-4B`, trained with
[Adaption AutoScientist](https://docs.adaptionlabs.ai/autoscientist/running-autoscientist/). It writes the
private backend-agnostic fallback helper (`def _<op>(...)`) for a Keras 3 op, built only from other Keras ops.
That fallback is what a new backend needs when it doesn't implement the op natively
([keras-team/keras#24167](https://github.com/keras-team/keras/issues/24167)).

**How it is graded.** For the Keras ops, each answer is spliced into Keras (keras@5c5480d), and **Keras's own
test suite** runs on 4 backends: numpy, jax, mlx and openvino. An op passes only if every collected test passes
on all 4 backends. Held-out synthetic ops have no Keras tests, so they are graded by our 5 checks (contract, values and dtypes on all 4 backends; gradients and JIT on jax).

**Also on [Kaggle](https://www.kaggle.com/models/dhirajmatam/kerasops-qwen3.5-4b)** (variations `lora` and `merged`).

**Merged full weights** (no PEFT needed): [Bond789/kerasops-qwen3.5-4b](https://huggingface.co/Bond789/kerasops-qwen3.5-4b). Checked against this adapter on run 3's 284 recorded answers: the same top prediction at 99.96% of 74,794 positions, and a fresh greedy answer identical to the recorded one (`runs/merged_check.json`).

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

![Base Qwen3.5-4B vs KerasOps: synthetic held-out 8 to 91 of 103; all 53 real Keras ops 1 to 10 with one greedy answer (p = 0.004), 13 with verified@8; the 32 pre-registered headline ops 0 to 5 (p = 0.06), 8 with verified@8, a separate system result](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/resolve/main/docs/headline.png)

**Try it:** [run the verifier on Kaggle](https://www.kaggle.com/code/dhirajmatam/kerasops-verifier) (about 5
minutes on a free CPU; its saved output shows run 3's `arccosh` passing all 14 of Keras's tests while our verifier
rejects it) · [reproduce the results](https://www.kaggle.com/code/dhirajmatam/kerasops-reproduce) (about 25 minutes on a free T4; a fresh run from the public release reproduced 5 of 32 on numpy + jax, the same 5 ops as recorded) ·
[every number, recomputed from the raw files](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/docs/NUMBERS.md) · [code on GitHub](https://github.com/Dhiraj099/kerasops)

| | Held-out v2 (103 synthetic ops) | Clean queue (32): pre-registered headline² | All 53 Keras ops |
|---|---:|---:|---:|
| Base Qwen3.5-4B | 8 (7.8%) | 0 | 1 |
| **This model (run 3), one greedy answer** | **91 (88.3%)** | **5 (15.6%)**¹ | **10 (18.9%); 8 genuine**¹ |
| This model + verified@8 *(separate system result)*² | – | 8 (25.0%) | 13 (24.5%), all genuine |

² The pre-registered headline is the clean queue with one greedy answer: 0 → 5 (p = 0.06, not significant). verified@8 (8 samples, keep the first one our verifier accepts) is a separate, pre-registered system result, never the headline. Controls, including a 397B model, are below.

- **Strict:** every Keras test for the op passes on all 4 backends. **Genuine:** it also does its own computation instead of calling the native op. **verified@8:** 8 answers, keeping the first one our test-blind verifier accepts (a system result, never used to choose the model).
- **¹** Two of run 3's 10 pass Keras's tests but are wrong (`arccosh` uses log2; `rgb_to_grayscale` returns float32 for integer images). Our verifier rejects both, and the 2 that just call the native op, so 6 of the 10 pass both. Uncertainty, the 397B reference and the footnotes are under *Results in detail*.

**How it's meant to be used: a drafting tool with two checks.** Sample 8 answers for an op, keep the first one our test-blind verifier accepts, and skip the op if it accepts none. On the 53 real Keras ops, that offers fallbacks for 18 ops and skips 35. 13 of the 18 (72%) pass all of Keras's tests on 4 backends; the other 5 fail them, so running Keras's tests with the fallback path forced on, as we do, catches them before merging. Single greedy answers are often partly right: on average they pass 57% of an op's NumPy tests (base model: 8%, largely because 31 of its 53 answers cannot run at all: 21 never close their code block and 10 break Keras's import; those count as 0).

**Before and after, on a real Keras op (`sinc`).** The base model's answer imports a module that does not
exist (`keras.src.dtypes`), so Keras fails to import and none of the 14 `sinc` tests can run. With its imports
removed, it still fails 12 of the 14, because it calls `backend.constant`, which does not exist either. It also
imports NumPy, which a backend-agnostic helper must not use. Run 3's answer passes all 14 on numpy, jax, mlx and
openvino, and our verifier. It is released as a patch that applies cleanly to current Keras master (`patches/sinc.patch`).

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

*File names on this card refer to the dataset repository,
[`Bond789/kerasops-backend-agnostic-ops`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops).*

## Results in detail

**In one line:** on the pre-registered headline (the 32 clean-queue ops, one greedy answer) 0 → 5; on all 53 Keras ops, those passing *every* Keras test on all 4 backends 1 → 10 (8 genuine; 6 also pass our verifier); as a verified@8 system (a separate result) it answers 18 of the 53 ops, 13 of them (72%) passing Keras's tests and our verifier, and abstains on the other 35; synthetic held-out 8 → 91 of 103 (88.3%); mean share of each Keras op's NumPy tests passed (0 when none could run) 8.0% → 57.0% (descriptive).

**Uncertainty** (Wilson 95% intervals; exact paired McNemar tests against the base model, computed after the fact; selection used only the pre-registered rule):
- held-out v2: 91/103 (80.7–93.2%); 83 tasks pass only with run 3 and none only with the base (p ≈ 2×10⁻²⁵);
- all 53 Keras ops, strict: 10/53 (10.6–31.4%); 9 against 0 (p = 0.004). Counting genuine passes only, 7 against 0
  (p = 0.016). Counting only passes our verifier also accepts, 5 against 0 (p = 0.06, not significant at 0.05);
- clean queue (32), strict: 5 against 0 (p = 0.06, not significant at 0.05);
- the verified@8 system: 13/53 (14.9–37.6%) against the base model's 1/53 with the same system; 12 against 0
  (p = 0.0005).

**Controls: a much larger model, and fixing function paths afterwards** (same prompts and grading; details in [`REFERENCE_RESULT.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/REFERENCE_RESULT.md)).

| | Held-out v2 (103) | Clean queue (32) | All 53 Keras ops |
|---|---:|---:|---:|
| **Run 3 (ours, 4B), one greedy answer** | **91** | **5** | **10** (8 genuine) |
| Untuned Qwen3.5-397B, as asked *(pre-registered reference)* | 16 | 1 | 1 |
| Untuned Qwen3.5-397B, function paths fixed afterwards *(post hoc)* | 77 | 12 | 18 (all genuine) |
| Base Qwen3.5-4B, function paths fixed afterwards *(post hoc)* | 39 | 3 | 5 (all genuine) |
| Run 4-AD: run 3's data + 1,918 checked Adaptive Data rewrites *(pre-registered ablation; LoRA rank 64)* | 92 | 5 (4 genuine) | 9 (8 genuine) |

- **As asked, the 397B model scores like our base model on real ops.** Run 3 leads it 10 vs 1 on the 53 ops (p = 0.012) and 76 vs 1 on held-out (p ≈ 10⁻²¹). Most of its answers call `backend.ops` functions that do not exist, such as `backend.ops.sqrt` for `backend.ops.numpy.sqrt`: our prompt does not say where each function lives, and our training data teaches it.
- **With only those paths rewritten for it afterwards, the 397B model passes more real ops than run 3** (18 vs 10; strict 13 vs 5, p = 0.096, not significant; genuine 13 vs 3, p = 0.021), while run 3 still leads on held-out (21 vs 7, p = 0.013). 6 of its 18 are merged ops it may have seen in pre-training. It is a mixture of experts (397B parameters, about 17B active), served by Adaption with up to 4,096 new tokens, against our 4B on a free T4 with 1,536.
- **The same rewrite lifts our base model to 5 of 53 and 39 of 103** ([`POSTHOC_PLAN_2.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/POSTHOC_PLAN_2.md), planned before it ran). Run 3 still leads by far on held-out (56 vs 4, p ≈ 10⁻¹²). On the real ops its lead (7 vs 2, p = 0.18) is not significant, and only 2 of the base model's 4 new passes are ops run 3 also gained: part of run 3's real-op gain may be the function layout alone, and 53 ops are too few to say how much. 21 of the base model's 53 answers still end before a complete code block (run 3: 1).
- **Adaptive Data in training made no significant difference** (run 4-AD, pre-registered): against run 3, held-out v2 92 vs 91, the 53 ops 9 vs 10 strict, 8 vs 8 genuine and 7 vs 6 with our verifier (every paired p = 1). Individual answers changed: its `arccosh` is now correct, and it loses `cdist`.

- **What the 53 are:** the 32 clean-queue ops, 4 "exposed" ops close to training functions, and 17 "recent
  gold" ops merged after the training cut-off.
- **Released:**
  - 3 of the model's answers as Keras `.patch` files (`cdist`, `rsqrt`, `sinc`), each passing both Keras's
    tests and our verifier, for ops that still have no fallback upstream (they apply cleanly to Keras master as of
    Dec 15, 2026);
  - a [verifier notebook on Kaggle](https://www.kaggle.com/code/dhirajmatam/kerasops-verifier) and a [results explorer](https://huggingface.co/spaces/Bond789/kerasops);
  - the code on [GitHub](https://github.com/Dhiraj099/kerasops);
  - a [Kaggle reproduction notebook](https://www.kaggle.com/code/dhirajmatam/kerasops-reproduce): a fresh run from the public release reproduced 5 of 32 on numpy + jax, the same 5 ops as recorded.
- **Adaption:**
  - AutoScientist trained this adapter (run 3), one of 6 runs in all (run 4-AD, an Adaptive Data ablation; and a
    pre-registered 27B tier);
  - Visualize: 5 charts of the final training data and a row lookup;
  - a pre-registered Adaptive Data pilot was stopped by its gate (40% of rows failed our prompt checks); its code
    rewrites verified 38% as written. With Keras's function layout added to the blueprint and prompts left untouched (run 4-AD,
    pre-registered), 85% of 2,095 rewrites verify; an ablation adapter trained on them shows no significant
    difference from run 3 (held-out v2 92 vs 91, the 53 ops 9 vs 10; `ADAPTIVE_DATA_STUDY.md`).
- **Repository:** `Bond789/kerasops-qwen3.5-4b-lora` (AutoScientist run `ac601297-09c4-4d1e-a620-27028f0a2935`).
- **Data, code and every graded result:**
  [`Bond789/kerasops-backend-agnostic-ops`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops).
  Every results-table number here is recomputed from the raw files in `docs/NUMBERS.md`.
- **¹ Two of these passes are not right, although Keras's tests accept them:**
  - `arccosh` uses log2 instead of the natural log. Keras's only arccosh value test uses inputs ≤ 1.
  - `rgb_to_grayscale` returns float32 for integer images. Keras's dtype test is float-only.

  Our verifier rejects both (see Findings). The counts are the pre-registered test-based ones.
- **"Strict"** Keras-op counts include the 3 TensorFlow-referenced image tests, which TensorFlow-free CI skips.
  **"Genuine"** also requires that the fallback do its own computation rather than call the native op
  (see Findings).

## Model details
- **Base:** `Qwen/Qwen3.5-4B`. **Adapter:** LoRA r 32, alpha 64, dropout 0.05, on q/k/v/o/gate/up/down.
  3 epochs, learning rate 1.5e-4 (cosine), loss on answers only.
- **Who chose the settings:** we fixed LoRA (not full fine-tuning) and loss on answers only. AutoScientist
  chose everything else, including the LoRA shape, epochs and learning rate. Its search used 2 of the 3 rounds allowed (each round is a full training run),
  with an LLM-judge win rate of 0.6602. That win rate is Adaption's own judge on a split of our training data: it is not
  accuracy, and it is not comparable across runs.
- **Training data:** `adaption_sft_v4.csv`, 2,298 rows from 679 tasks (no augmentation; reasoning off).
  - Every synthetic task (643) passed our 5 checks (contract, values and dtypes on all 4 backends; gradients and JIT on jax).
  - The other 36 are merged Keras helpers (72 rows), used as merged. That includes the buggy `_squareplus` (see
    Findings).
  - Details are in the [dataset card](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops).
- **Decoding for every greedy result:** chat template with thinking off; greedy; at most 1,536 new tokens.
  verified@8's slots 1–7 sample instead (below).

## How the model was selected (pre-registered)
- **`SELECTION_PROTOCOL.md`** was committed before any trained model was evaluated. It chose run 2a among
  runs 1, 2a and 2b on held-out v1 (`SELECTION_RESULT.md`).
- **Addendum 2** then retired held-out v1 to diagnostic use, because its error analysis had shaped the v4 data.
  The final choice became run 2a vs run 3, on **held-out v2** only.
- **Result:** run 3 won, 91/103 against 88/103 (exact McNemar p = 0.63). This was recorded in
  `SELECTION_RESULT_2.md` before any run 3 Keras-op result existed.
- **Selection-protocol rule 4** (the choice stands even if a non-selected run scores higher on the clean queue): on the 53 real Keras ops, run 3 scores below runs 2a and 2b:
  - strict 10 vs 12 and 12;
  - genuine 8 vs 9 and 11;
  - clean queue 5 vs 6 and 7.

  No pair of trained runs differs significantly on either held-out set (p = 0.12–0.87). The gap is reported and
  not acted on, so that we never select on the test set.

## Results: one greedy answer per task, all models
Deltas are against each model's own base. Keras-op cells are strict / genuine; the TF-free count is noted where
it differs.

| Split | Base 4B | Run 1 (4B, v2) | Run 2a (4B, v3) | **Run 3 (4B, v4)** | Base 9B | Run 2b (9B, v3) |
|---|---:|---:|---:|---:|---:|---:|
| **Held-out v2 (103)** | 8 | 94 | 88 | **91 (+83 tasks)** | 0 | 86 |
| Held-out v1 (128, diagnostic) | 0 | 87 | 93 | **91** | 0 | 89 |
| **Clean queue (32)** | 0 / 0 | 4 / 4 | 6 / 5 (TF-free 7) | **5 / 5**¹ | 0 / 0 | 7 / 7 |
| Exposed queue (4) | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 0 | 0 / 0 | 1 / 1 |
| Recent gold (17) | 1 / 1 | 3 / 2 | 6 / 4 | 4 / 3 | 0 / 0 | 4 / 3 |
| **All 53 Keras ops** | 1 / 1 | 7 / 6 | 12 / 9 (TF-free 13) | **10 / 8**¹ | 0 / 0 | 12 / 11 |

- **Run 3's passes:**
  - clean queue: `cdist`, `rsqrt`, `sinc`, plus `arccosh` (wrong maths) and `rgb_to_grayscale` (wrong dtype for
    integer images), which pass Keras's tests anyway;
  - recent gold: `divide_no_nan`, `exp2`, `fabs`, plus `gcd`, which is a passthrough;
  - exposed: `arctanh`, also a passthrough.
- **Splits:**
  - *Clean queue:* 32 Keras ops with no merged helper at keras@5c5480d and no near-duplicate in training.
    `logsumexp`, `tril` and `triu` share part of a technique with training functions; they are kept, with
    that note.
  - *Exposed:* `logaddexp`, `logaddexp2`, `arctanh`, `tri`.
  - *Recent gold:* 17 ops whose helpers were merged after the training cut-off.
  - *Held-out v2:* 103 synthetic ops, frozen in git before any v4 row existed, graded by the same 5 checks.
- **Held-out v2 looks easier than v1,** and the runs reorder between the two sets. No pair of trained runs
  differs significantly (`runs/results_heldout_v2_table.md`).
- **Descriptive (not pre-registered):** run 3's mean per-op share of NumPy Keras tests passed (0 when none could run) is 57.0% (base 4B: 8.0%).
  23 ops pass at least 90% of their NumPy tests, 13 of them near-misses.

**Why the remaining ops fail** (53 Keras ops, greedy; `RUN_COMPARISON.md`):

| Cause | Base 4B | Run 3 |
|---|---:|---:|
| passed | 1 | 10 |
| invented API path | 16 | 3 |
| forbidden import | 13 | 0 |
| cut off (ran out of tokens) | 21 | 1 |
| undefined name | 0 | 3 |
| contract (Gate 1) | 0 | 1 |
| wrong logic | 2 | 35 |

Training removes most of the base model's Keras-internals failures (invented API paths, forbidden imports,
running out of tokens). "Wrong logic" is the remaining bucket.
- By our reading of each op's first failing test: 16 of run 3's 35 are shape, axis or indexing errors, 12 are numeric
  mismatches, 5 are dtype errors and 2 are coding errors.
- The mostly synthetic training data covers these real-API rules thinly.

## System results (never the headline, never used for selection)
**verified@8** (`SELECTION_PROTOCOL_ADDENDUM_2.md` section 5; `VERIFIED8_IMPLEMENTATION.md`):
- **Method:** draw 8 answers (slot 0 greedy; slots 1–7 at temperature 0.7, top_p 0.95, top_k off, seeds 1–7).
  Keep the first one our frozen verifier accepts, and grade it once with Keras's tests. If none is accepted, the
  system abstains, which counts as a fail.
- **The verifier** (`scripts/op_verifier.py`, `scripts/verifier_specs.py`) was committed before any sample. It
  never reads or runs Keras's tests.
  - Gate 1 lints the code, including the passthrough check.
  - Gates 2 and 4 compare values and dtypes against each backend's native op, on all 4 backends.
  - Gates 3 (gradients) and 5 (JIT) run on jax.

| k | Clean queue (32) | Exposed (4) | Recent gold (17) | All 53 |
|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 3 | 6 |
| 2 | 6 | 0 | 4 | 10 |
| 4 | 7 | 1 | 4 | 12 |
| **8** | **8** | **1** | **4** | **13** |

- **Why k = 1 gives 6 rather than greedy's 10:** the verifier rejects 4 of run 3's 10 greedy passes, namely
  2 passthroughs (`gcd`, `arctanh`) and 2 wrong implementations (`arccosh`, `rgb_to_grayscale`). In those
  cases, the system abstains.
- **All 13 passes are genuine.** The system offers an answer for 18 of the 53 ops, and 13 of those pass Keras's
  tests. With the same system, base 4B scores 1/53.
- **Calibration, before any sample:**
  - 17/17 merged Keras helpers were accepted, after the specs had been adjusted on those same helpers during
    development (`VERIFIED8_IMPLEMENTATION.md`);
  - 54/55 mutated helpers were rejected. The survivor computes the same values: it is an equivalent program.
- **Retrospective, on 318 greedy answers from all 6 models:** the verifier accepted 40, and 29 of those pass
  Keras's tests. It agrees with Keras's tests on 294/318.
  - Its 11 false accepts are concentrated on a few ops: `hypot` (4), `ldexp` (3), `vdot` (2), `logaddexp` and
    `logaddexp2` (`VERIFIER_KNOWN_LIMITATIONS.md`).
  - 265 of those answers had already been graded when the verifier was written.
  - On run 3's 53, graded after, it agrees on 45/53. Of the 8 disagreements, 4 are rejections we stand by
    (`gcd`, `arctanh`: passthroughs; `arccosh`: wrong maths; `rgb_to_grayscale`: wrong dtype). The other 4 are
    false accepts (`hypot`, `ldexp`, `logaddexp`, `vdot`).

**repair@4** (`SELECTION_PROTOCOL_ADDENDUM_4.md`; `REPAIR_RESULT.md`): when the verifier rejects an answer,
its error report goes back to the model, for up to 3 rounds.
- **Result:** run 3 gets 7/53 (clean queue 3/32), all genuine, and 7 of 11 accepted answers pass. Base 4B gets
  2/53. For run 3, repair adds one op, while sampling adds seven.
- **Why:** run 3 mostly hands back the same code: 30 of 43 answers in round 1 were unchanged. Its repair
  training rows fixed small, planted bugs, in which the broken code is a median 93% similar to the fix.
- **Why repair@4 is below one greedy answer:** the system abstains whenever the verifier says no. The verifier
  rejects 4 of run 3's 10 greedy passes, and each rejection is defensible:
  - `gcd` and `arctanh` are passthroughs;
  - `arccosh` is mathematically wrong;
  - `rgb_to_grayscale` returns the wrong dtype for integer images, which Keras's float-only dtype test doesn't
    check.

## Findings
- **Test-based grading has a blind spot.** Keras's tests force the fallback path on, but every test backend
  also has the native op. So a "fallback" that just calls `backend.ops.numpy.<op>` passes every test while
  implementing nothing, and it would fail on exactly the backend that needs it.
  - The verifier's passthrough check caught these greedy passes: run 1 `empty_like`; run 2a `empty_like`, `gcd`,
    `cross`; run 2b `gcd`; run 3 `gcd`, `arctanh` (`runs/passthrough_audit.md`).
  - We report genuine counts beside strict ones, withdrew run 2a's `cross` patch, and `make_patches.py` refuses
    passthroughs.
- **Keras's tests can pass a wrong fallback.** Run 3's `arccosh` computes `log2(x + sqrt(x² − 1))` instead of
  the natural log, which is 44% too large for every x > 1 (1.900 instead of 1.317 at x = 2). It passes every Keras
  test, because the only arccosh value test uses inputs ≤ 1, where just x = 1 is in the domain. Our
  verifier, which never sees Keras's tests, rejected it. We withdrew its patch.
- **An open Keras bug, reproduced independently.** With the agnostic path on, `keras.ops.squareplus` returns
  integer inputs as truncated integers, while the native path returns floats. This is tracked upstream in
  [keras-team/keras#23702](https://github.com/keras-team/keras/issues/23702), and the fallback is still
  unfixed on master (checked Dec 15).
  - **Our patch** passes all 13 existing tests with the agnostic path forced on, where the merged code passes 5
    on each backend. It passes 24/24 once the tests are parameterized over both paths
    (`patches/squareplus.patch`, `scripts/repro_squareplus.py`).
  - **Who wrote it:** authored outside the model (with Claude, not model output).
  - **A caveat:** the buggy merged helper is also one of our 36 gold training helpers (2 of the 72 gold rows).
- **OpenVINO differs from the other backends.** On keras-openvino@89acd6a, `keras.ops.max` and `keras.ops.min`
  ignore NaN: `max([1, nan, 3])` is 3.0, while numpy, jax and mlx give NaN.
- **A CI gap.** TensorFlow-free CI skips 3 image-op correctness tests that use `tf.image` as the reference. We
  re-run them with TensorFlow, which is why our Keras-op counts are called strict.

## Verified Keras patches (`patches/INDEX.md`)
A model-written patch is released only if it passes Keras's tests **and** our test-blind verifier. We added this rule on Dec 10, after an audit found the two cases below.
`scripts/make_patches.py` inserted run 3's greedy answers with the code unedited apart from ruff formatting, and
parameterized the ops' tests over both paths. Each released patch is ruff-clean and passes every test for its
op on all 4 backends, with the agnostic flag at its default and forced on, with TensorFlow installed:

| Patch | Tests passed |
|---|---|
| `cdist` | 80/80 |
| `rsqrt` | 22/22 |
| `sinc` | 26/26 |
| `squareplus` fix (authored outside the model) | 24/24 |

- **Withdrawn** (`patches/not_released/`):
  - `arccosh` (wrong maths, though it passes 26/26);
  - `rgb_to_grayscale` (wrong dtype for integer images, though it passes 16/16).
- **Run 2a's earlier patches** are archived in `patches/run2a/`.

## Scaling: what we tried and what it needs
- **Same data, larger model.** Run 2b (9B, v3) against run 2a (4B, v3) is a same-data pair. AutoScientist chose
  different settings for each (9B: LoRA r 16, 6 epochs; 4B: r 32, 3 epochs). Compared with the 4B:
  - clean queue: the 9B was 1 strict op higher (7 vs 6), and 2 genuine (7 vs 5);
  - all 53: tied at 12 strict, and 2 genuine higher (11 vs 9);
  - held-out: lower on both sets.
- **27B.** The first pre-registered 27B run (Dec 10) was refused: 27–35B models need at least 10,000 training rows
  (`PHASE2_LOG.md`). The second (`PHASE2B_SCALING_PROTOCOL.md`, Dec 16) used our 4,216 verified rows plus 5,784
  platform general-diversity rows.
  - **Result:** fine-tuned Qwen3.6-27B passes 18 of the 53 ops (16 genuine; base 3, p = 0.0003). It is released
    as [`Bond789/kerasops-qwen3.6-27b-lora`](https://huggingface.co/Bond789/kerasops-qwen3.6-27b-lora).
  - **Control:** the base 27B with only its function paths fixed afterwards passes 17. So on real ops,
    fine-tuning added Keras's layout and contract, not more of what the ops compute (`runs/phase2b_report.md`).
  - Addendum 2 had said there would be no further training run after run 3. Phases 2 and 2b had their own
    protocols and select nothing, but they depart from that line; run 4-AD did too (Addendum 6).
  - Growing the verified data, especially tasks built on real library functions, is the next step.

## Limitations
- **Real-op accuracy is modest:** 10/53 strict with one greedy answer, and 2 of those 10 are not right
  (`arccosh`, `rgb_to_grayscale`).
  - Before using a generated helper upstream, run Keras's tests **and** an independent numeric check on
    in-domain inputs.
  - Also check that the helper does not just call the native op.
  - Keras's tests alone can miss a wrong formula.
- **Synthetic vs real:** 88% on held-out synthetic tasks, 19% on real Keras ops. The training tasks are mostly
  invented compositions. Real-API rules are under-represented ([dataset card](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops)).
- **Repair:** the model rarely fixes its own code from an error report (repair@4 above).
- **Held-out gates:** Gate 4 gives every input the same dtype, so mixed-dtype promotion is under-tested. Outside
  `domain="any"`, Gate 2 checks all-zeros as the only boundary point.
- **Verifier coverage:** the frozen verifier has known false accepts and false rejects
  (`VERIFIER_KNOWN_LIMITATIONS.md`).
- **Scope:** Keras 3 backend-agnostic helpers under `keras/src/ops/` only.

## Use
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-4B", torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, "Bond789/kerasops-qwen3.5-4b-lora")   # run 3 adapter, keys already remapped for PEFT
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")

# Every task in the dataset's data/tasks_*.jsonl carries its full prompt (built by
# scripts/dataset_schema_and_dpo.build_prompt). Here: the first of the 53 real Keras ops.
import json
from huggingface_hub import hf_hub_download
path = hf_hub_download("Bond789/kerasops-backend-agnostic-ops", "data/tasks_eval_v2.jsonl", repo_type="dataset")
prompt = json.loads(open(path).readline())["prompt"]

text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                               add_generation_prompt=True, enable_thinking=False)
inputs = tok(text, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=1536, do_sample=False)   # greedy, as in every result here
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))   # <spec>, then def _<op>(...)
```
For the merged weights, load `Bond789/kerasops-qwen3.5-4b` with `AutoModelForCausalLM.from_pretrained` instead of
the two `from_pretrained` lines above.
- **Adapter keys:** Adaption exports Qwen3.5 adapters with VLM parameter names.
  `scripts/fix_adaption_qwen_adapter.py` remaps them, and the released adapter is already fixed.
  `scripts/generate.py` refuses to run if an adapter only partly loads.

## Reproduce
Everything runs on free Kaggle GPUs (generation) and CPU (grading). Training ran on Adaption.

```bash
# 1. Train on Adaption AutoScientist (raw mode, SFT LoRA; run 3 = v4, 2,298 rows)
python scripts/adaption_run.py prepare --csv data/adaption_sft_v4.csv --expect-rows 2298 --state state_v4_4b.json
python scripts/adaption_run.py launch --state state_v4_4b.json --voucher <YOUR_VOUCHER_CODE>
python scripts/adaption_run.py wait --state state_v4_4b.json --out adapter_r3.tar.bin

# 2. Generate on Kaggle (notebooks/kaggle_batch_r3.ipynb: Keras ops + held-out v1 + v2; notebooks/kaggle_verified8.ipynb; notebooks/kaggle_repair.ipynb)
python scripts/generate.py --tasks data/tasks_r3_all.jsonl --out runs/completions_r3.jsonl \
  --adapter /kaggle/working/fixed_adapter_r3 --batch-size 4

# 3. Grade: held-out v2 (selection), then the Keras ops (strict) and held-out v1
scripts/grade_hv2.sh runs_r3.zip r3_hv2 r3
scripts/grade_r3_phase_b.sh

# 4. System results
python scripts/op_verifier.py verify --tasks data/tasks_eval_v2.jsonl --completions runs/completions_v8_r3.jsonl \
  --repo verify_wt --out runs/verifier_v8_r3.jsonl
python scripts/repair_loop.py report --selected runs/completions_repair_r3_selected.jsonl \
  --results runs/results_repair_r3_ops_strict.jsonl --passthrough --out runs/repair_report_r3.json

# 5. Every results-table number on this card
python scripts/final_numbers.py
```
[`kaggle_reproduce.ipynb`](https://www.kaggle.com/code/dhirajmatam/kerasops-reproduce) is the short version, about 25 minutes on a free Kaggle T4. It downloads the
released adapter, regenerates run 3's answers for the 32 clean-queue ops (or all 53), and grades them with
Keras's tests on numpy and jax. The full 4-backend grading runs on any CPU machine.
- **Greedy generation repeats.** In a separate session, run 3's answers came out byte for byte the same on all
  53 ops.
- **Across repair rounds,** identical prompts gave identical answers 74 times out of 75. The exception was one
  case of GPU floating-point noise.

## Authorship and tools
Individual entry by Dhiraj (Keras/KerasHub contributor: [GSoC 2025 final report](https://docs.google.com/document/d/1lSHaGIklScyBom974Uner6lNIJvKeXMZFCr_1YXhBgA/edit?usp=sharing); merged PRs keras-hub [#2290](https://github.com/keras-team/keras-hub/pull/2290) and [#2346](https://github.com/keras-team/keras-hub/pull/2346), keras-team/kinetic [#275](https://github.com/keras-team/kinetic/pull/275)), who conceived and directed the project, set the requirements for the 4-backend grading, verification gates, and pre-registered protocols, ran the Adaption and Kaggle jobs, and reviewed all results and releases. AI tools were used throughout under his direction (Claude Code for scripts, harness, grading runs, and documentation—carrying nearly all git commits; Gemini for synthetic task batches, early prototypes, and reviews).
Dhiraj's accounts: Hugging Face `Bond789`, Kaggle `dhirajmatam`, GitHub `Dhiraj099`.

Pinned: keras@5c5480d, keras-mlx@ccf75b0, keras-openvino@89acd6a. License: Apache-2.0.
