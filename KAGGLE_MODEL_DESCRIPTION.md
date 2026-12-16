# KerasOps: Keras 3 backend-agnostic op writer (Qwen3.5-4B: LoRA adapter and merged weights)

**Links:** [Hugging Face: LoRA adapter](https://huggingface.co/Bond789/kerasops-qwen3.5-4b-lora) · [merged weights](https://huggingface.co/Bond789/kerasops-qwen3.5-4b) · [dataset, code and every result](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops) · [verifier notebook](https://www.kaggle.com/code/dhirajmatam/kerasops-verifier) · [results explorer](https://huggingface.co/spaces/Bond789/kerasops) · [GitHub](https://github.com/Dhiraj099/kerasops) · [reproduction notebook](https://www.kaggle.com/code/dhirajmatam/kerasops-reproduce)

## Overview
A `Qwen/Qwen3.5-4B` model, fine-tuned as a LoRA adapter with
[Adaption AutoScientist](https://docs.adaptionlabs.ai/autoscientist/running-autoscientist/), that writes the
private backend-agnostic fallback helper (`def _<op>(...)`) for a Keras 3 op, built only from other Keras ops.
That fallback is what a new ML backend needs when it doesn't implement the op natively
([keras-team/keras#24167](https://github.com/keras-team/keras/issues/24167)).

Two variations: `lora`, the adapter, and `merged`, the adapter merged into the base weights (checked against the
adapter: the same top prediction at 99.96% of 74,794 positions).

**Keras-op results are graded by Keras's own test suite** on 4 backends: numpy, jax, mlx and openvino.
Held-out synthetic ops have no Keras tests, so they are graded by our 5 checks (contract, values and dtypes on all 4 backends; gradients and JIT on jax).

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
- **"Strict" counts:** Keras-op counts include the 3 TensorFlow-referenced image tests, which TensorFlow-free CI
  skips.
- **"Genuine":** the fallback also does its own computation instead of calling the native op.
- **verified@8:** draws 8 answers and keeps the first one our verifier accepts. The verifier never sees Keras's
  tests. This is a system result, never used to choose the model.
- **¹ Two of these pass Keras's tests but are not right.**
  - `arccosh` uses log2 instead of the natural log; Keras's only arccosh value test uses inputs ≤ 1.
  - `rgb_to_grayscale` returns float32 for integer images.

  Our verifier rejects both, as it does the 2 native passthroughs (`gcd`, `arctanh`), so 6 of the 10 pass both Keras's tests and our verifier.
- **Three answers are released as Keras `.patch` files** for ops that still have no fallback upstream; they apply
  cleanly to Keras master as of Dec 15, 2026 (not submitted upstream): `cdist`,
  `rsqrt` and `sinc`, with the code unedited apart from ruff formatting. Each passes every test for its op on all
  4 backends, and passes our test-blind verifier.

## Model details
- **Training:** LoRA r 32 / alpha 64 on the q/k/v/o and gate/up/down projections; 3 epochs; learning rate 1.5e-4.
  AutoScientist's search used 2 of the 3 rounds allowed (each round is a full training run).
  - We fixed LoRA and loss on answers only; AutoScientist chose the rest.
  - Run `ac601297-09c4-4d1e-a620-27028f0a2935`.
- **Data:** 2,298 training rows from 679 tasks, with no augmentation.
  - Every synthetic task (643) passed 5 checks (contract, values and dtypes on all 4 backends; gradients and JIT on jax).
  - The other 36 are merged Keras helpers, used as merged.
- **Selection:** pre-registered in git. Run 3 was chosen over run 2a on held-out v2 (91 vs 88 of 103) before
  any of its Keras-op results existed.
  - On the real Keras ops, runs 2a and 2b score slightly higher (12/53 strict). This is reported and not acted
    on.
  - No pair of trained runs differs significantly on held-out (p = 0.12–0.87).
- **Decoding:** chat template with thinking off; greedy; 1,536 new tokens.
- **Adaption tools:**
  - AutoScientist: 6 training runs (run 4-AD, an Adaptive Data ablation; and a pre-registered 27B tier, released separately);
  - Visualize: 5 charts of the training data and a row lookup;
  - Adaptive Data: a pre-registered 300-row pilot, stopped by its gate because 40% of rows failed our prompt checks. Its code rewrites verified 38% as written. With Keras's function layout added to the blueprint and prompts left untouched (run 4-AD, pre-registered), 85% of 2,095 rewrites verify on 4 backends; an ablation adapter trained on them shows no significant difference from run 3 (held-out v2 92 vs 91, the 53 ops 9 vs 10).
  - Hosted inference: the pre-registered Qwen3.5-397B reference ran through Adaption's API.

**Made with Adaption Visualize** from plain-language questions over our training data: how it grew from v2 to v4,
and which kinds of repair each version added.

![Adaption Visualize: rows by family and data version](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/resolve/main/visualize/1_family_by_version.png)

![Adaption Visualize: repair families by data version](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/resolve/main/visualize/3_repair_family_by_version.png)

## Findings
- **Test-based grading has blind spots.**
  - A "fallback" that just calls the native op passes all of Keras's tests, because every test backend has the
    op.
  - A wrong `arccosh` (log2 instead of the natural log) passes too, because Keras's only arccosh value test uses
    inputs ≤ 1.

  Our verifier, which never sees Keras's tests, catches both. We report genuine counts.
- **An open Keras bug, reproduced independently and patched.** With the agnostic path on, `squareplus`
  truncates integer inputs. It is tracked upstream in
  [keras-team/keras#23702](https://github.com/keras-team/keras/issues/23702). Our patch, authored outside the model (with Claude, not model output), passes
  all 13 existing tests with the agnostic path forced on, where the merged code passes 5. It passes 24/24 once
  the tests are parameterized.
- **OpenVINO's `max`/`min` ignore NaN,** unlike numpy, jax and mlx.
- **Self-repair barely helps.** Showing the model the verifier's error report for up to 3 rounds (repair@4)
  reaches 7/53, against verified@8's 13/53. The model mostly repeats its code.

## Limitations
- **One greedy answer passes 10/53 real Keras ops, and 2 of those 10 are not right.** Before using a helper
  upstream, run Keras's tests and an independent numeric check, and check that it does not just call the native
  op.
- **The gap from synthetic to real:** 88% on held-out synthetic tasks against 19% on real Keras ops. Of the 43
  real-op failures, 35 are logic errors (16 shape, axis or indexing; 12 numeric; 5 dtype; 2 coding). The other 8
  are invented API paths, undefined names, one cut-off answer and one contract failure.
- **Scale helps, but fine-tuning adds the contract, not the knowledge.** Our pre-registered 27B tier passes 18
  of the 53 ops (base 3). But the base 27B with its function paths fixed afterwards passes 17, so on real ops
  fine-tuning taught Keras's layout and contract, not more of what the ops compute.

## Usage
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen3.5-4B"
adapter_id = "Bond789/kerasops-qwen3.5-4b-lora"   # run 3 adapter, keys already remapped for PEFT (also on this page)

tokenizer = AutoTokenizer.from_pretrained(base_id)
model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(model, adapter_id)
model.eval()
# Prompts: scripts/dataset_schema_and_dpo.build_prompt (every eval task in the dataset carries its prompt).
# Decode with the chat template, enable_thinking=False, greedy, max_new_tokens=1536.

# Or the merged weights (the `merged` variation here, or Hugging Face), without PEFT:
model = AutoModelForCausalLM.from_pretrained("Bond789/kerasops-qwen3.5-4b", torch_dtype=torch.bfloat16, device_map="auto")
```

## Links
- **Hugging Face model:** https://huggingface.co/Bond789/kerasops-qwen3.5-4b-lora
- **Dataset, code and every graded result:** https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops
- **Every results-table number, recomputed from the raw files:**
  https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/docs/NUMBERS.md
- **Verifier notebook on Kaggle** (Keras's tests on numpy and jax, plus the passthrough check and our test-blind
  verifier): https://www.kaggle.com/code/dhirajmatam/kerasops-verifier
- **Results explorer** (every answer and its grade): https://huggingface.co/spaces/Bond789/kerasops
- **Code on GitHub:** https://github.com/Dhiraj099/kerasops
- **Kaggle reproduction notebook** (about 25 minutes on a free Kaggle T4; grades with Keras's tests on numpy and jax,
  while the full 4-backend grading runs on any CPU machine):
  https://www.kaggle.com/code/dhirajmatam/kerasops-reproduce

**Authorship and tools.** Individual entry by Dhiraj (Keras/KerasHub contributor: [GSoC 2025 final report](https://docs.google.com/document/d/1lSHaGIklScyBom974Uner6lNIJvKeXMZFCr_1YXhBgA/edit?usp=sharing); merged PRs keras-hub [#2290](https://github.com/keras-team/keras-hub/pull/2290) and [#2346](https://github.com/keras-team/keras-hub/pull/2346), keras-team/kinetic [#275](https://github.com/keras-team/kinetic/pull/275)), who conceived and directed the project, set the requirements for the 4-backend grading, verification gates, and pre-registered protocols, ran the Adaption and Kaggle jobs, and reviewed all results and releases. AI tools were used throughout under his direction (Claude Code for scripts, harness, grading runs, and documentation—carrying nearly all git commits; Gemini for synthetic task batches, early prototypes, and reviews).
Dhiraj's accounts: Hugging Face `Bond789`, Kaggle `dhirajmatam`, GitHub `Dhiraj099`.

License: Apache-2.0. Pinned: keras@5c5480d, keras-mlx@ccf75b0, keras-openvino@89acd6a.
