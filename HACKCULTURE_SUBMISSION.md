# HackCulture submission: The Adaptive Intelligence Challenge

## Project title
**KerasOps: a small open-weights model that writes Keras 3 backend-agnostic op fallbacks, graded by Keras's own tests**

**Links:**
- [Model (HF)](https://huggingface.co/Bond789/kerasops-qwen3.5-4b-lora) (LoRA adapter) · [merged full weights](https://huggingface.co/Bond789/kerasops-qwen3.5-4b)
- [Model on Kaggle](https://www.kaggle.com/models/dhirajmatam/kerasops-qwen3.5-4b) (variations `lora` and `merged`)
- [Dataset, code and every result](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops)
- [Verifier notebook on Kaggle](https://www.kaggle.com/code/dhirajmatam/kerasops-verifier) · [results explorer (Space)](https://huggingface.co/spaces/Bond789/kerasops)
- [Code on GitHub](https://github.com/Dhiraj099/kerasops)
- [Kaggle reproduction notebook](https://www.kaggle.com/code/dhirajmatam/kerasops-reproduce)

![Base Qwen3.5-4B vs KerasOps: synthetic held-out 8 to 91 of 103; all 53 real Keras ops 1 to 10 with one greedy answer (p = 0.004), 13 with verified@8; the 32 pre-registered headline ops 0 to 5 (p = 0.06), 8 with verified@8, a separate system result](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/resolve/main/docs/headline.png)

**Check it yourself:**
1. **See our verifier catch a bug that Keras's tests miss.** Open the [verifier notebook on Kaggle](https://www.kaggle.com/code/dhirajmatam/kerasops-verifier):
   its saved output shows run 3's `arccosh` passing all 14 of Keras's tests on numpy and jax, while our test-blind
   verifier rejects it, because it uses log2 instead of the natural log. To re-run it, click **Copy & Edit**, then
   **Run All** (about 5 minutes on a free CPU), or paste your own fallback into its last cell.
2. **Reproduce the results.** The [reproduction notebook](https://www.kaggle.com/code/dhirajmatam/kerasops-reproduce) downloads the released model and data,
   regenerates the clean queue on a free Kaggle T4 and grades it on numpy and jax (about 25 minutes). Its saved
   run reproduced 5 of 32, the same 5 ops as recorded, with 29 of 32 answers identical.
3. **Check any number.** [`docs/NUMBERS.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/docs/NUMBERS.md) is regenerated from the raw graded files by
   `scripts/final_numbers.py`.

## Brief description (for the form)
KerasOps trains open models to write the code Keras 3 is missing on some backends: backend-agnostic op fallbacks,
which each new backend (MLX, OpenVINO, new accelerators) otherwise needs op by op (keras-team/keras#24167). It is
graded the hard way: each answer is spliced into Keras, and Keras's own unmodified tests run on numpy, jax, mlx and
openvino.

Base model → ours, one greedy answer on 53 real Keras ops:
- the released Qwen3.5-4B: 1 → 10 (p = 0.004); on the pre-registered headline, the 32 ops Keras still lacks, 0 → 5
  (p = 0.06);
- a pre-registered Qwen3.6-27B tier: 3 → 18 (p = 0.0003).

All 6 of our training runs beat their base. Controls set the limits: base models with their function paths fixed
by hand come close on real ops (27B: 17), and a pre-registered test on 9 ops Keras merged after our freeze found
no gain for the 4B. On 103 synthetic held-out ops: 8 → 91 (4B), 17 → 98 (27B).

A real-world check: our 4B wrote a sinc fallback on Dec 10; four days later a Keras maintainer opened a PR with
the same approach (#24627), and our answer passes all 26 of its tests. Our test-blind verifier catches what Keras's
tests miss, such as an arccosh using log2; I have opened a fix for that Keras test upstream (keras-team/keras#24655).

Adaption: AutoScientist trained all 6 runs (the 27B with platform general-diversity rows to meet its data floor);
Visualize charts the verified training data. Adaptive Data rewrote all 2,298 training rows: with Keras's function
layout in the blueprint, 85% of the code rewrites verify on 4 backends (38% in an earlier pilot); an ablation
trained on them shows no significant difference from run 3.

Pre-registered in git, every answer and grade released, negative results included. Open adapters, merged weights,
data, code, and Kaggle verifier and reproduction notebooks.

## The baseline
The task is tracked upstream in [keras-team/keras#24167](https://github.com/keras-team/keras/issues/24167). Untuned
`Qwen/Qwen3.5-4B` gets 0 of 32 clean-queue Keras ops and 1 of 53 overall. It fails on Keras internals, not maths:
- 21 answers run out of tokens;
- 16 invent API paths;
- 13 use forbidden imports;
- only 2 have wrong logic.

## Results (every table number recomputed from the raw graded files in `docs/NUMBERS.md`)

| | Held-out v2 (103 synthetic ops) | Clean queue (32): pre-registered headline² | All 53 Keras ops |
|---|---:|---:|---:|
| Base Qwen3.5-4B | 8 (7.8%) | 0 | 1 |
| **Run 3 (selected), one greedy answer** | **91 (88.3%)** | **5 (15.6%)**¹ | **10 (18.9%); 8 genuine**¹ |
| Run 3 + verified@8 *(separate system result)*² | – | 8 (25.0%) | 13 (24.5%), all genuine |

² The pre-registered headline is the clean queue with one greedy answer: 0 → 5 (p = 0.06, not significant). verified@8 (8 samples, keep the first one our verifier accepts) is a separate, pre-registered system result, never the headline. Controls, including a 397B model, are below.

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
- **AutoScientist:** 6 SFT LoRA runs (4B, 9B and 27B; data v2 → v3 → v4, then v4 plus Adaptive Data for the run
  4-AD ablation). We fixed LoRA and loss on answers only; AutoScientist chose the rest, differently per run.
  - A first pre-registered 27B run was refused before it started: 27–35B models need at least 10,000 rows, and
    ours had 2,298.
  - The second (`PHASE2B_SCALING_PROTOCOL.md`) added 5,784 platform general-diversity rows to our 4,216
    verified rows. It passes 18 of the 53 ops (base 3; paths-fixed base 17).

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
| 4-AD (ablation) | `ab239356-34df-48bf-91de-c51314fd998d` | Qwen3.5-4B | v4 + 1,918 checked Adaptive Data rewrites, 4,216 rows | LoRA r 64, 3 epochs, lr 1.5e-4 (2 of 3 rounds) | 0.7343 | 94/128 · 92/103 | 9 (8) |
| 27B attempt | none: refused before a run was created (27–35B models need at least 10,000 rows) | Qwen3.6-27B | v4, 2,298 rows | – | – | – | – |
| 27B tier (separate) | `12d2388c-fc2f-4039-b0f4-20431f896e45` | Qwen3.6-27B | 4,216 verified rows + 5,784 general-diversity rows | LoRA r 32, 3 epochs, lr 1.5e-4 (3 of 3 rounds) | 0.4268 | 111/128 · 98/103 | 18 (16) |
| *Base 4B* | – | Qwen3.5-4B | – | – | – | 0/128 · 8/103 | 1 (1) |
| *Base 9B* | – | Qwen3.5-9B | – | – | – | 0/128 · 0/103 | 0 (0) |
| *Base 27B* | – | Qwen3.6-27B | – | – | – | 21/128 · 17/103 | 3 (3) |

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
  - **Run 4-AD, pre-registered before it ran** (`SELECTION_PROTOCOL_ADDENDUM_6.md`): with Keras's function layout
    added to the blueprint and prompts left untouched, Adaptive Data adapted all 2,298 training rows and 85% of its
    changed-code rewrites verify on 4 backends as written (1,778 of 2,095; pilot: 38%). In all, 1,918 rewritten rows pass our checks (1,777 verified code changes and 141 rewrites of the spec text only).
    AutoScientist trained an ablation adapter on run 3's 2,298 rows plus those 1,918 (it chose LoRA rank 64; run
    3: 32). Graded exactly like run 3, it is statistically indistinguishable from run 3 (held-out v2 92 vs 91; the
    53 ops 9 vs 10 strict, 7 vs 6 with our verifier; every paired p = 1), so run 3 stays the released model.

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
- **Improvement over baseline** (graded by Keras's own tests on 4 backends):
  - all 53 real Keras ops: 1 → 10 strict (p = 0.004; 8 genuine; 6 also pass our verifier);
  - the pre-registered headline, the 32 clean-queue ops: 0 → 5 (p = 0.06; 2 of the 5 pass Keras's tests but are
    wrong, and our verifier rejects both);
  - held-out v2 (103 synthetic ops): 8 → 91 (p ≈ 2×10⁻²⁵);
  - verified@8, a separate system result: 13 of 53, all genuine (base model with the same system: 1);
  - consistent across all 6 training runs (4 data versions, 3 model sizes): each beats its own base model on the
    53 ops (7–18 from 0–3, strict p ≤ 0.031, 5 of 6 survive Bonferroni; genuine 6–16); one op lost in all. Same
    53 ops, so consistency rather than independent replication (`docs/NUMBERS.md`);
  - the pre-registered 27B tier: 3 → 18 of the 53 ops (16 genuine, p = 0.0003), clean queue 1 → 10 (p = 0.012);
    but its base with function paths fixed afterwards passes 17, so on real ops fine-tuning added the layout and
    contract, not op knowledge (`runs/phase2b_report.md`);
  - a pre-registered fresh test found no gain: on 9 ops Keras merged after our Dec 7 freeze, graded by the
    maintainers' new tests, run 3 and the base model each pass 1, both only by calling the native op (0 genuine
    each). Pooled with the 53 ops, base 2 → run 3 11 of 62 (p = 0.012). Run 4-AD passes 5, 3 genuine
    (`SELECTION_PROTOCOL_ADDENDUM_7.md`, `runs/fresh_report.md`);
  - controls: run 3 leads an untuned 397B model as prompted (10 vs 1 real ops); with function paths fixed
    afterwards, the 397B model passes more real ops, and the same fix lifts our base model from 1 to 5
    (`REFERENCE_RESULT.md`);
  - mean per-op share of NumPy Keras tests passed (0 when none could run): 8.0% → 57.0%.
- **Quality and originality of the dataset:**
  - every synthetic task (all 643; the other 36 of the 679 tasks are merged Keras helpers) passed 5 gates (values and dtypes on all 4 real backends; gradients and JIT on jax) before any of its rows was written;
  - leakage-checked against every eval and held-out op;
  - its strengths and weaknesses measured and published ([dataset card](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops));
  - the evaluation is packaged as a reusable benchmark with a leaderboard of our 6 models plus 4 reference, control and ablation rows
    ([KerasOps-Bench](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/docs/KERASOPS_BENCH.md)).
- **Real-world impact:**
  - 3 model answers released as Keras `.patch` files that apply cleanly to current Keras master, each passing both Keras's tests and our
    verifier (not submitted upstream);
  - an open upstream bug reproduced and patched (patch authored outside the model, with Claude; not model output);
  - two grading blind spots (native passthrough; Keras's arccosh test) and a CI gap documented, with a test fix for
    the arccosh gap prepared for upstream (`upstream/`);
  - an OpenVINO divergence found;
  - a public Kaggle verifier notebook anyone can paste a helper into (Keras's tests on numpy and jax, plus the passthrough check and our test-blind verifier), and a static results-explorer Space.
- **Technical use of Adaption:**
  - AutoScientist across 6 runs and 3 model sizes, including a pre-registered 27B tier;
  - hosted inference for the pre-registered 397B reference (156 answers);
  - Visualize to inspect the training data;
  - Adaptive Data with a pre-registered execution gate: 38% of its code rewrites verified on 4 backends as
    written in the pilot; with Keras's function layout in the blueprint (run 4-AD, pre-registered), 85% of 2,095;
    the ablation trained on the 1,918 rows that pass shows no significant difference from run 3
    (`ADAPTIVE_DATA_STUDY.md`).
- **Open release quality:**
  - open weights on Hugging Face and Kaggle, with model and dataset cards;
  - every completion and graded result;
  - a pre-registration trail in git;
  - a Kaggle reproduction notebook for a free T4.

## Integrity
- **Rules before results:** every model-selection and evaluation protocol was committed in git before the
  results it governs (`SELECTION_PROTOCOL.md`; addenda 2 to 7; `PHASE2_SCALING_PROTOCOL.md`; `PHASE2B_SCALING_PROTOCOL.md` and its
  addendum 1; `POSTHOC_PLAN_2.md`).
- **Later additions are disclosed:**
  - the patch-release rule, added after an audit;
  - a 6,000-character cap in repair prompts;
  - the 27B attempts' departure from Addendum 2's "no further run" line: the first was refused, the second (the
    27B tier) selects nothing;
  - the 27B tier's batch size (8 → 16, for time), its two GPUs and its interrupted grading (`PHASE2B_LOG.md`);
  - run 4-AD's departure from the same line. Addendum 6 pre-registered it as an Adaptive Data ablation that can
    never replace run 3.
- **Negative results are reported, not hidden:**
  - run 3 trails runs 2a and 2b on the real ops;
  - three withdrawn patches;
  - the Adaptive Data gate;
  - repair@4;
  - the refused 27B run;
  - the 27B tier's real-op gain matching what fixing its function paths does;
  - the fresh test: no gain for run 3.
- **Compute:** training ran on Adaption; generation ran on free Kaggle GPUs (the 27B tier on two rented A100s);
  grading runs on any CPU machine.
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
  4-backend grading runs on any CPU machine): https://www.kaggle.com/code/dhirajmatam/kerasops-reproduce

**Authorship and tools.** Individual entry by Dhiraj (Keras/KerasHub contributor: [GSoC 2025 final report](https://docs.google.com/document/d/1lSHaGIklScyBom974Uner6lNIJvKeXMZFCr_1YXhBgA/edit?usp=sharing); merged PRs keras-hub [#2290](https://github.com/keras-team/keras-hub/pull/2290) and [#2346](https://github.com/keras-team/keras-hub/pull/2346), keras-team/kinetic [#275](https://github.com/keras-team/kinetic/pull/275)), who conceived and directed the project, set the requirements for the 4-backend grading, verification gates, and pre-registered protocols, ran the Adaption and Kaggle jobs, and reviewed all results and releases. AI tools were used throughout under his direction (Claude Code for scripts, harness, grading runs, and documentation—carrying nearly all git commits; Gemini for synthetic task batches, early prototypes, and reviews).
Dhiraj's accounts: Hugging Face `Bond789`, Kaggle `dhirajmatam`, GitHub `Dhiraj099`.
