# HackCulture submission: The Adaptive Intelligence Challenge

## Project title
**KerasOps: a small open-weights model that writes Keras 3 backend-agnostic op fallbacks, graded by Keras's own tests**

## Brief description (for the form)
KerasOps is a small open-weights model that writes Keras 3 backend-agnostic op fallbacks. A new ML backend
(MLX, OpenVINO, new accelerators) needs this code instead of implementing hundreds of ops by hand.

We fine-tuned Qwen3.5-4B with Adaption AutoScientist on 2,298 rows, every one executed and verified on 4 backends
(numpy, jax, mlx, openvino). Each result splices the model's answer into Keras and runs Keras's own test suite
on all 4.

From base to ours:
- held-out tasks: 8 → 91 of 103;
- clean Keras op queue: 0 → 5 of 32;
- all 53 Keras ops: 1 → 10, or 13 (all genuine) when our test-blind verifier picks from 8 samples.

Five answers ship as zero-edit Keras patches. We also found that test-based grading can't tell a real fallback
from one that calls the native op. We reproduced an open Keras bug (#23702) and patched it, and found that
OpenVINO's max/min ignore NaN.

Model selection was pre-registered in git. Negative results are reported: self-repair, the Adaptive Data gate
and a refused 27B run. Open weights, data, a verifier Space and one-click Kaggle reproduction.

## The problem
Bringing up a new backend in Keras 3 means implementing hundreds of ops, unless each op has a backend-agnostic
fallback built from other Keras ops ([keras-team/keras#24167](https://github.com/keras-team/keras/issues/24167)).
A good fallback is exacting work: a private helper, a dispatch guard, dtype promotion, and gradient-safe edge
cases.

Untuned `Qwen/Qwen3.5-4B` gets 0 of 32 open ops and 1 of 53 overall. It fails on Keras internals, not maths:
- 21 answers run out of tokens;
- 16 invent API paths;
- 13 use forbidden imports;
- only 2 have wrong logic.

## Results (every number recomputed from the raw graded files in `docs/NUMBERS.md`)

| | Held-out v2 (103 synthetic ops) | Clean Keras op queue (32) | All 53 Keras ops |
|---|---:|---:|---:|
| Base Qwen3.5-4B | 8 (7.8%) | 0 | 1 |
| **Run 3 (selected), one greedy answer** | **91 (88.3%)** | **5 (15.6%)** | **10 (18.9%); 8 genuine** |
| Run 3 + verified@8 *(system result)* | – | **8 (25.0%)** | **13 (24.5%), all genuine** |

- **Strict:** Keras-op counts include the 3 TensorFlow-referenced image tests that TensorFlow-free CI skips.
- **Genuine:** the fallback also does its own computation instead of calling the native op.
- **verified@8:** the first of 8 answers that our frozen verifier accepts. The verifier never sees Keras's tests;
  13 of the 18 answers it accepted pass. The base model with the same system gets 1/53.
- **Selection was pre-registered.** Run 3 was chosen over run 2a on held-out v2 (91 vs 88; McNemar p = 0.63)
  before any of its Keras results existed. On the real ops, runs 2a and 2b score slightly higher (12/53 strict).
  We report that and do not switch (rule 4).

## How we used Adaption
- **AutoScientist:** 4 controlled SFT LoRA runs (4B and 9B; data v2 → v3 → v4), with hyperparameters chosen by
  AutoScientist. A fifth, a pre-registered 27B run on the same data, was refused before it started: 27–35B models
  need at least 10,000 rows, and ours has 2,298 verified rows. We report this as our measured scaling limit.
- **Visualize:** 6 charts of how the data grew from v2 to v4, each number checked against the CSV
  (`visualize/`).
- **Adaptive Data:** a pre-registered 300-row pilot with a stop gate. Adaption's grade for the data rose from D
  to A, but only 107 of 281 rewrites (38%) passed our 4-backend execution check, so the gate stopped us from
  training on it. The study and the 107 verified rewrites are released (`ADAPTIVE_DATA_STUDY.md`).

## Findings
1. **Test-based grading has a blind spot.** Keras's tests force the fallback path on, but every test backend
   also has the native op. So a "fallback" that calls `backend.ops.numpy.<op>` passes every test while
   implementing nothing. Our verifier flags these (`runs/passthrough_audit.md`). We report genuine counts
   everywhere, withdrew one earlier patch (`cross`), and the patch builder refuses passthroughs.
2. **An open Keras bug, reproduced independently.** With the agnostic path on, `squareplus` truncates integer
   inputs. It is tracked upstream in [keras-team/keras#23702](https://github.com/keras-team/keras/issues/23702),
   and the fallback is still unfixed on master. Our patch, written by Claude, takes the affected tests from 5/13
   to 24/24 on all 4 backends.
3. **OpenVINO's `max`/`min` ignore NaN** (`max([1, nan, 3])` is 3.0), unlike numpy, jax and mlx.
4. **Self-repair barely helps a 4B model.** Sending the verifier's error report back for up to 3 rounds
   (repair@4) reaches 7/53 against verified@8's 13/53, because the model mostly repeats its code. Our data
   predicts this: its repair rows fix planted one-line bugs and are 93% identical to the fix
   (`REPAIR_RESULT.md`).
5. **Synthetic vs real.** 88% on held-out synthetic tasks against 19% on real Keras ops. 35 of the 43 real-op
   failures are wrong logic on real-API rules that the mostly synthetic training data covers thinly. That points
   to the next dataset (`DATASET_CARD.md`).

## Evidence for each judging criterion
- **Improvement over baseline:**
  - held-out v2: 8 → 91 of 103;
  - clean queue: 0 → 5 of 32;
  - all 53 Keras ops: 1 → 10 strict, or 13 with verified@8;
  - mean per-op NumPy Keras-test pass rate: 8.0% → 57.0%.
- **Quality and originality of the dataset:**
  - every one of 679 tasks passed 5 gates on 4 real backends before any row was written;
  - leakage-checked against every eval and held-out op;
  - its strengths and weaknesses measured and published (`DATASET_CARD.md`).
- **Real-world impact:**
  - 5 zero-edit Keras patches;
  - an upstream bug reproduced and patched;
  - a grading blind spot and a CI gap documented;
  - an OpenVINO divergence found;
  - a public verifier anyone can paste a helper into.
- **Technical use of Adaption:**
  - AutoScientist across 4 runs and 2 model sizes, with a 27B attempt;
  - Visualize to inspect data growth;
  - Adaptive Data with a pre-registered execution gate.
- **Open release quality:**
  - open weights on Hugging Face and Kaggle, with model and dataset cards;
  - every completion and graded result;
  - a pre-registration trail in git;
  - a one-click Kaggle reproduction on a free T4.

## Integrity
- **Rules before results:** every selection rule was committed in git before the results it governs
  (`SELECTION_PROTOCOL.md`; addenda 2, 3 and 4; `PHASE2_SCALING_PROTOCOL.md`).
- **Negative results are reported, not hidden:**
  - run 3 trails runs 2a and 2b on the real ops;
  - a withdrawn patch;
  - the Adaptive Data gate;
  - repair@4;
  - the refused 27B run.
- **Compute:** training ran on Adaption; generation ran on free Kaggle GPUs; grading runs on any CPU machine.

## Links
- **Model (LoRA, open weights):** https://huggingface.co/Bond789/kerasops-qwen3.5-4b-lora · Kaggle: [KAGGLE_MODEL_URL]
- **Dataset, code and every result:** https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops
- **Verifier Space:** https://huggingface.co/spaces/Bond789/kerasops-verifier
- **One-click reproduction:** `kaggle_reproduce.ipynb` (about 25 minutes on a free Kaggle T4).

**Authorship and tools.** [AUTHORSHIP]
