# HackCulture submission: The Adaptive Intelligence Challenge

## Project title
**KerasOps: a small open-weights model that writes Keras 3 backend-agnostic op fallbacks, graded by Keras's own tests**

**Links:**
- [Model (HF)](https://huggingface.co/Bond789/kerasops-qwen3.5-4b-lora) (LoRA adapter) · [merged full weights](https://huggingface.co/Bond789/kerasops-qwen3.5-4b)
- [Model on Kaggle](https://www.kaggle.com/models/dhirajmatam/kerasops-qwen3.5-4b) (variations `lora` and `merged`)
- [Dataset, code and every result](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops)
- [Verifier notebook on Kaggle](https://www.kaggle.com/code/dhirajmatam/kerasops-verifier) · [results explorer (Space)](https://huggingface.co/spaces/Bond789/kerasops)
- [Code on GitHub](https://github.com/Dhiraj099/kerasops)
- [Kaggle reproduction notebook](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/kaggle_reproduce.ipynb)

![Base Qwen3.5-4B vs KerasOps: held-out 8 to 91 of 103; real Keras ops 1 to 10 of 53, 13 with verified@8](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/resolve/main/docs/headline.png)

**Check it yourself:**
1. **See our verifier catch a bug that Keras's tests miss.** Open the [verifier notebook on Kaggle](https://www.kaggle.com/code/dhirajmatam/kerasops-verifier):
   its saved output shows run 3's `arccosh` passing all 14 of Keras's tests on numpy and jax, while our test-blind
   verifier rejects it, because it uses log2 instead of the natural log. To re-run it, click **Copy & Edit**, then
   **Run All** (about 5 minutes on a free CPU), or paste your own fallback into its last cell.
2. **Reproduce the results.** The [reproduction notebook](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/kaggle_reproduce.ipynb) downloads the released model and data,
   regenerates the clean queue on a free Kaggle T4 and grades it on numpy and jax (about 25 minutes).
3. **Check any number.** [`docs/NUMBERS.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/docs/NUMBERS.md) is regenerated from the raw graded files by
   `scripts/final_numbers.py`.

## Brief description (for the form)
KerasOps is an open-weights Qwen3.5-4B model that writes Keras 3 backend-agnostic op fallbacks: the code every new
backend (MLX, OpenVINO, new accelerators) otherwise needs for hundreds of ops by hand.

Trained with Adaption AutoScientist on 2,298 training rows from 679 tasks (643 synthetic tasks checked on numpy, jax,
mlx and openvino, plus 36 merged Keras helpers). Visualize charts describe the final data; a pre-registered Adaptive
Data pilot was stopped by its gate (40% of rows failed our prompt checks); its code rewrites verified 38% as written
and 82% once Keras's function paths are fixed (post hoc).
Real Keras ops are graded by Keras's own tests on all 4 backends.

Results, base to ours. Pre-registered headline, the 32 real Keras ops with no fallback upstream: 0 → 5 with one greedy
answer (2 of the 5 are wrong in ways Keras's tests miss) and 0 → 8 with verified@8 (p = 0.008). All 53 real Keras ops:
1 → 10 (8 genuine, i.e. not just calling the native op; 6 also pass our verifier). Used as intended, sampling 8
answers and keeping one only if our test-blind verifier accepts it, the system offers fallbacks for 18 ops and skips
35: 13 of the 18 pass all of Keras's tests, and those tests, run with the fallback path forced on, catch the other 5.
Synthetic held-out tasks: 8 → 91 of 103.

Three answers are Keras patches (`cdist`, `rsqrt`, `sinc`) for ops that still have no fallback upstream, and they apply
cleanly to current Keras master. Our verifier caught answers that Keras's tests wrongly pass (native passthroughs; a
log2 `arccosh`).

Selection was pre-registered, and negative results are reported. Open weights (adapter and merged), data, a verifier
notebook and Kaggle reproduction.

## The baseline
The task is tracked upstream in [keras-team/keras#24167](https://github.com/keras-team/keras/issues/24167). Untuned
`Qwen/Qwen3.5-4B` gets 0 of 32 clean-queue Keras ops and 1 of 53 overall. It fails on Keras internals, not maths:
- 21 answers run out of tokens;
- 16 invent API paths;
- 13 use forbidden imports;
- only 2 have wrong logic.

## Results (every table number recomputed from the raw graded files in `docs/NUMBERS.md`)

| | Held-out v2 (103 synthetic ops) | Clean queue (32): pre-registered headline | All 53 Keras ops |
|---|---:|---:|---:|
| Base Qwen3.5-4B | 8 (7.8%) | 0 | 1 |
| Base Qwen3.5-4B, function paths fixed afterwards *(post hoc)* | 39 (37.9%) | 3 | 5 (all genuine; 4 also pass our verifier) |
| **Run 3 (selected), one greedy answer** | **91 (88.3%)** | **5 (15.6%)**¹ | **10 (18.9%); 8 genuine**¹ |
| Run 3 + verified@8 *(system result)* | – | **8 (25.0%)** | **13 (24.5%), all genuine** |
| Untuned Qwen3.5-397B, as asked *(reference; 397B-parameter mixture of experts)* | 16 (15.5%) | 1 | 1 (1 genuine; 1 also passes our verifier) |
| Untuned Qwen3.5-397B, function paths fixed afterwards *(post hoc)* | 77 (74.8%) | 12 | 18 (all genuine; 14 also pass our verifier) |

**In one line:** on the pre-registered headline (the 32 clean-queue ops) 0 → 5 with one greedy answer and 0 → 8 with verified@8; on all 53 Keras ops, those passing *every* Keras test on all 4 backends 1 → 10 (8 genuine; 6 also pass our verifier), and with verified@8 the system answers 18 of 53 ops, 13 of them (72%) passing Keras's tests and our verifier, and abstains on the other 35; synthetic held-out 8 → 91 of 103 (88.3%); mean share of each Keras op's NumPy tests passed (0 when none could run) 8.0% → 57.0% (descriptive).

**Uncertainty** (Wilson 95% intervals; exact paired McNemar tests against the base model, computed after the fact; selection used only the pre-registered rule):
- held-out v2: 91/103 (80.7–93.2%); 83 tasks pass only with run 3 and none only with the base (p ≈ 2×10⁻²⁵);
- all 53 Keras ops, strict: 10/53 (10.6–31.4%); 9 against 0 (p = 0.004). Counting genuine passes only, 7 against 0
  (p = 0.016). Counting only passes our verifier also accepts, 5 against 0 (p = 0.06, not significant at 0.05);
- clean queue (32), strict: 5 against 0 (p = 0.06, not significant at 0.05);
- the verified@8 system: 13/53 (14.9–37.6%) against the base model's 1/53 with the same system; 12 against 0
  (p = 0.0005).

**For scale: a much larger model** (pre-registered reference; details in [`REFERENCE_RESULT.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/REFERENCE_RESULT.md)). Untuned Qwen3.5-397B (a mixture of experts: 397B parameters, about 17B active), served by Adaption with the same prompts and grading (but up to 4,096 new tokens, against our 1,536), gets 16/103 held-out and 1/53 Keras ops (1 genuine, 1 passing our verifier), like our base model on the real ops. Against run 3 (exact McNemar): held-out 76 tasks vs 1 (p ≈ 10⁻²¹); Keras ops strict 10 vs 1 (p = 0.012), genuine 8 vs 1 (p = 0.039). Most of its answers call `backend.ops` functions that do not exist, such as `backend.ops.sqrt` for `backend.ops.numpy.sqrt` (the first error in 74 of its 87 held-out failures): our prompt does not say where each function lives, and our training data teaches it. *Post hoc*, with only those paths rewritten, it gets 77/103 held-out, where run 3 still leads (21 vs 7, p = 0.013), and 18/53 Keras ops, more than run 3 (strict 13 vs 5, p = 0.096, not significant; genuine 13 vs 3, p = 0.021), though 6 of its 18 are merged ops it may have seen in pre-training. In short: fine-tuning taught a 4B model Keras's layout and dtype rules, which a far larger model does not follow as prompted; with its paths fixed for it, the larger model passes more real ops. Caveats: possible pre-training exposure to Keras source; it runs on Adaption's servers, run 3 on a free T4.

**How much of run 3's gain is only the function layout?** *(Post hoc, planned in [`POSTHOC_PLAN_2.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/POSTHOC_PLAN_2.md) before it ran.)* The same path rewrite, applied to the base 4B model's answers, lifts it to 39/103 held-out and 5/53 Keras ops (3 of the 32 clean-queue ops; all 5 genuine, 4 also pass our verifier). On held-out, run 3 still leads by far (56 tasks vs 4, p ≈ 10⁻¹²). On the real ops the picture is less clear: the fix lifts the base from 1 to 5 (run 3: 10), but only 2 of its 4 new passes are ops run 3 also gained, and neither step is significant (as asked vs fixed: 4 vs 0, p = 0.125; fixed vs run 3: 7 vs 2, p = 0.18). So part of run 3's real-op gain may be the layout alone; 53 ops are too few to say how much. 21 of the base model's 53 answers still end before a complete code block (run 3: 1).

- **Held-out tasks are graded by our 5 checks** (contract, values and dtypes on all 4 backends; gradients and JIT on jax), because synthetic ops have no Keras tests.
- **¹ Two passes are not right.** `arccosh` (log2 instead of the natural log) and `rgb_to_grayscale` (float32 for
  integer images) pass Keras's tests but are wrong. Our verifier rejects both. The counts are the pre-registered
  test-based ones.
- **Strict:** Keras-op counts include the 3 TensorFlow-referenced image tests that TensorFlow-free CI skips.
- **Genuine:** the fallback also does its own computation instead of calling the native op.
- **verified@8:** the first of 8 answers that our frozen verifier accepts. The verifier never sees Keras's tests;
  13 of the 18 answers it accepted pass. The base model with the same system gets 1/53.
- **Selection was pre-registered.** Run 3 was chosen over run 2a on held-out v2 (91 vs 88; McNemar p = 0.63)
  before any of its Keras results existed. On the real ops, runs 2a and 2b score slightly higher (12/53 strict).
  We report that and do not switch, per rule 4 of our selection protocol (the choice stands even if a non-selected run scores higher on the clean queue).

## How we used Adaption
- **AutoScientist:** 4 SFT LoRA runs (4B and 9B; data v2 → v3 → v4). We fixed LoRA and loss on answers only;
  AutoScientist chose the rest, differently per run.
  - A fifth, a pre-registered 27B run on the same data, was refused before it started: 27–35B models need at least
    10,000 rows, and ours has 2,298.
  - The one larger model accepted, gpt-oss-20b, is a different family, so we did not run it.

Every AutoScientist run, for cross-checking against Adaption's logs. Selection followed the pre-registered chain:
the original protocol picked run 2a on held-out v1 (`SELECTION_RESULT.md`), then Addendum 2 compared only run 3
with the incumbent, run 2a, on held-out v2 (`SELECTION_RESULT_2.md`). So run 1, despite the highest held-out v2
count, was not a candidate at that step. No pair of trained runs differs significantly on either held-out set
(smallest exact McNemar p = 0.12, `docs/NUMBERS.md`). Win rates come from Adaption's own judge on a split of each
run's own training data, so they are not comparable across runs.

| Run | AutoScientist run id | Base | Data | Settings AutoScientist chose | Adaption win rate | Held-out v1 / v2 | 53 Keras ops, strict (genuine) |
|---|---|---|---|---|---:|---:|---:|
| 1 | `da0f12cb-b9f5-4d6d-9d61-7b368e87760a` | Qwen3.5-4B | v2, 1,494 rows | LoRA r 32, 3 epochs, lr 5e-5 | 0.6241 | 87/128 · 94/103 | 7 (6) |
| 2a | `40f3b0b4-8f63-4a84-95b4-469abb7f5c2d` | Qwen3.5-4B | v3, 1,818 rows | LoRA r 32, 3 epochs, lr 1e-4 | 0.6791 | 93/128 · 88/103 | 12 (9) |
| 2b | `21dffc53-2890-4327-96ef-cdb83908e360` | Qwen3.5-9B | v3, 1,818 rows | LoRA r 16, 6 epochs, lr 1e-4 | 0.6383 | 89/128 · 86/103 | 12 (11) |
| **3 (selected)** | `ac601297-09c4-4d1e-a620-27028f0a2935` | Qwen3.5-4B | v4, 2,298 rows | LoRA r 32, 3 epochs, lr 1.5e-4 (search used 2 of 3 allowed rounds) | 0.6602 | 91/128 · 91/103 | 10 (8) |
| 27B attempt | none: refused before a run was created (27–35B models need at least 10,000 rows) | Qwen3.6-27B | v4, 2,298 rows | – | – | – | – |
| *Base 4B* | – | Qwen3.5-4B | – | – | – | 0/128 · 8/103 | 1 (1) |
| *Base 9B* | – | Qwen3.5-9B | – | – | – | 0/128 · 0/103 | 0 (0) |

- **Visualize:** 5 charts of the training data (its growth from v2 to v4, and code features by family and kind)
  and a row lookup, each number checked against the CSV (`visualize/`).
- **Hosted inference:** the pre-registered large-model reference (Qwen3.5-397B, 156 answers) ran through Adaption's
  API (`REFERENCE_RESULT.md`).
- **Adaptive Data:** a pre-registered 300-row pilot with a stop gate.
  - Adaption's grade for the data rose from D to A.
  - Only 107 of 281 checkable rewrites (38%) passed our 4-backend execution check. The other 19 rows were not
    rewritten or had no reference to check against.
  - Most failures called `backend.ops.*` functions that do not exist, which our own blueprint wording may have
    encouraged.
  - The gate stopped us from training on it: 40% of rows failed our prompt-integrity or format checks (the bar
    was 30%). The low code yield alone would have locked completions to the original code.
  - *Post hoc* (`POSTHOC_PLAN_2.md`, planned before it ran): with only those function paths rewritten, 124 of the
    174 rejected rewrites pass, so 231 of 281 (82%) verify. On the code, Keras's private layout was the main
    problem. The prompt checks are unaffected, so the gate decision stands. The study, the 107 + 124 verified
    rewrites, and our suggestion to Adaption are released (`ADAPTIVE_DATA_STUDY.md`).

## Findings
1. **Keras's tests can pass a wrong fallback, in two ways.**
   - Every test backend also has the native op, so a "fallback" that calls `backend.ops.numpy.<op>` passes every
     test while implementing nothing.
   - Run 3's `arccosh` uses log2 instead of the natural log (44% too large for every x > 1), yet passes, because the only arccosh
     correctness test uses inputs ≤ 1.

   Our verifier, which never sees Keras's tests, catches both (`runs/passthrough_audit.md`). We report genuine
   counts, withdrew three patches (`cross`, `arccosh`, `rgb_to_grayscale`), and, since an audit on Dec 10, release a
   model-written patch only if it passes Keras's tests and our verifier.
2. **An open Keras bug, reproduced independently.** With the agnostic path on, `squareplus` truncates integer
   inputs. It is tracked upstream in [keras-team/keras#23702](https://github.com/keras-team/keras/issues/23702),
   and the fallback is still unfixed on master. Our patch, authored outside the model (with Claude, not model output), passes all 13 existing tests with
   the agnostic path forced on, where the merged code passes 5. It passes 24/24 once the tests are
   parameterized. The buggy helper is also one of our 36 gold training helpers (2 of the 72 gold rows).
3. **OpenVINO's `max`/`min` ignore NaN** (`max([1, nan, 3])` is 3.0), unlike numpy, jax and mlx.
4. **Self-repair barely helps a 4B model.** Sending the verifier's error report back for up to 3 rounds
   (repair@4) reaches 7/53 against verified@8's 13/53, because the model mostly repeats its code
   (`REPAIR_RESULT.md`). Our data predicts this: its repair rows fix a single planted mutation, and the broken
   code is a median 93% similar to the fix ([dataset card](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops)).
5. **Synthetic vs real.** 88% on held-out synthetic tasks against 19% on real Keras ops. Of the 43 real-op
   failures, 35 are logic errors (16 shape, axis or indexing; 12 numeric; 5 dtype; 2 coding), by our reading of
   each op's first failing test. The mostly synthetic training
   data covers these real-API rules thinly, which points to the next dataset ([dataset card](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops)).

## Evidence for each judging criterion
- **Improvement over baseline:**
  - held-out v2: 8 → 91 of 103;
  - clean queue: 0 → 5 of 32 (2 of which pass Keras's tests but are wrong);
  - all 53 Keras ops: 1 → 10 strict (8 genuine; 6 also pass our verifier), or 13 with verified@8 (all 13 also
    pass our verifier);
  - mean per-op share of NumPy Keras tests passed (0 when none could run): 8.0% → 57.0%.
- **Quality and originality of the dataset:**
  - every synthetic task (all 643; the other 36 of the 679 tasks are merged Keras helpers) passed 5 gates (values and dtypes on all 4 real backends; gradients and JIT on jax) before any of its rows was written;
  - leakage-checked against every eval and held-out op;
  - its strengths and weaknesses measured and published ([dataset card](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops));
  - the evaluation is packaged as a reusable benchmark with a leaderboard of all 6 models
    ([KerasOps-Bench](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/docs/KERASOPS_BENCH.md)).
- **Real-world impact:**
  - 3 model answers released as Keras `.patch` files that apply cleanly to current Keras master, each passing both Keras's tests and our
    verifier (not submitted upstream);
  - an open upstream bug reproduced and patched (patch authored outside the model, with Claude; not model output);
  - two grading blind spots (native passthrough; Keras's arccosh test) and a CI gap documented;
  - an OpenVINO divergence found;
  - a public Kaggle verifier notebook anyone can paste a helper into (Keras's tests on numpy and jax, plus the passthrough check and our test-blind verifier), and a static results-explorer Space.
- **Technical use of Adaption:**
  - AutoScientist across 4 runs and 2 model sizes, with a pre-registered 27B attempt;
  - Visualize to inspect data growth;
  - Adaptive Data with a pre-registered execution gate.
- **Open release quality:**
  - open weights on Hugging Face and Kaggle, with model and dataset cards;
  - every completion and graded result;
  - a pre-registration trail in git;
  - a Kaggle reproduction notebook for a free T4.

## Integrity
- **Rules before results:** every model-selection and evaluation protocol was committed in git before the
  results it governs (`SELECTION_PROTOCOL.md`; addenda 2, 3 and 4; `PHASE2_SCALING_PROTOCOL.md`).
- **Later additions are disclosed:**
  - the patch-release rule, added after an audit;
  - a 6,000-character cap in repair prompts;
  - the 27B attempt's departure from Addendum 2's "no further run" line. It never ran.
- **Negative results are reported, not hidden:**
  - run 3 trails runs 2a and 2b on the real ops;
  - three withdrawn patches;
  - the Adaptive Data gate;
  - repair@4;
  - the refused 27B run.
- **Compute:** training ran on Adaption; generation ran on free Kaggle GPUs; grading runs on any CPU machine.
- **Every results-table number** is recomputed from the raw graded files:
  https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/docs/NUMBERS.md

## Links
- **Model (LoRA, open weights):** https://huggingface.co/Bond789/kerasops-qwen3.5-4b-lora · Kaggle: https://www.kaggle.com/models/dhirajmatam/kerasops-qwen3.5-4b (variations `lora` and `merged`)
- **Merged full weights:** https://huggingface.co/Bond789/kerasops-qwen3.5-4b
- **Dataset, code and every result:** https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops
- **Verifier notebook on Kaggle** (Keras's tests on numpy and jax, plus the passthrough check and our test-blind
  verifier): https://www.kaggle.com/code/dhirajmatam/kerasops-verifier
- **Results explorer** (static Space): https://huggingface.co/spaces/Bond789/kerasops
- **Code on GitHub:** https://github.com/Dhiraj099/kerasops
- **Kaggle reproduction notebook** (about 25 minutes on a free Kaggle T4; grades on numpy and jax, while the full
  4-backend grading runs on any CPU machine): https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/kaggle_reproduce.ipynb

**Authorship and tools.** Individual entry by Dhiraj (Google Summer of Code 2025 contributor with the Keras team: [final report](https://docs.google.com/document/d/1lSHaGIklScyBom974Uner6lNIJvKeXMZFCr_1YXhBgA/edit?usp=sharing); merged PRs in keras-team/keras-hub [#2290](https://github.com/keras-team/keras-hub/pull/2290) and [#2346](https://github.com/keras-team/keras-hub/pull/2346) and keras-team/kinetic [#275](https://github.com/keras-team/kinetic/pull/275)), who conceived and directed the project: chose the problem (`keras#24167`), designed the 4-backend grading, verification gates and pre-registered protocols, ran the Adaption and Kaggle jobs, and reviewed every result and release. AI tools were used under Dhiraj's direction under HackCulture Rule 2: Claude Code wrote nearly all code and documentation and ran the grading (nearly all git commits carry its author tag); Gemini drafted the synthetic task batches and reviewed documentation.
Dhiraj's accounts: Hugging Face `Bond789`, Kaggle `dhirajmatam`, GitHub `Dhiraj099`.
