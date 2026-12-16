---
license: apache-2.0
language:
- en
task_categories:
- text-generation
tags:
- keras
- keras-3
- backend-agnostic
- code-generation
- sft
- repair
- adaption
size_categories:
- 1K<n<10K
configs:
- config_name: training_v4
  data_files: data/adaption_sft_v4.csv
  default: true
- config_name: training_run4ad
  data_files: data/adaption_sft_4ad.csv
- config_name: heldout_v2
  data_files: data/tasks_heldout_v2.jsonl
---

# Keras 3 Backend-Agnostic Op Fallback Dataset (v2 → v4 + Eval v2 + Held-Out v1 & v2)

A curated SFT dataset (**v2: 1,494 rows**; **v3: 1,818 rows**; **v4: 2,298 rows**), with every synthetic task verified on 4 backends, and an evaluation suite (**53 Keras ops** + **128-task held-out v1** + **103-task held-out v2**) for training and evaluating models that write backend-agnostic private op helpers (`def _<op_name>(...):`) for Keras 3 ([keras-team/keras#24167](https://github.com/keras-team/keras/issues/24167)).

- **Dataset repository:** [`Bond789/kerasops-backend-agnostic-ops`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops)
- **Model trained on v4 (run 3, selected under a pre-registered rule):** [`Bond789/kerasops-qwen3.5-4b-lora`](https://huggingface.co/Bond789/kerasops-qwen3.5-4b-lora)

Every synthetic training task and held-out task passed 5 automated verification gates on **4 real Keras 3 backends** (`numpy`, `jax`, `mlx`, `openvino`): contract (Gate 1), values (Gate 2) and dtypes (Gate 4) on all 4, gradients (Gate 3) and JIT (Gate 5) on jax, on `keras@5c5480d`.

**Links:**
- [Model on Hugging Face](https://huggingface.co/Bond789/kerasops-qwen3.5-4b-lora) (LoRA adapter) · [merged full weights](https://huggingface.co/Bond789/kerasops-qwen3.5-4b)
- [Model on Kaggle](https://www.kaggle.com/models/dhirajmatam/kerasops-qwen3.5-4b) (variations `lora` and `merged`)
- [Verifier notebook on Kaggle](https://www.kaggle.com/code/dhirajmatam/kerasops-verifier) · [results explorer (Space)](https://huggingface.co/spaces/Bond789/kerasops)
- [Code on GitHub](https://github.com/Dhiraj099/kerasops)
- [Kaggle reproduction notebook](https://www.kaggle.com/code/dhirajmatam/kerasops-reproduce): a fresh run from the public release reproduced 5 of 32 on numpy + jax, the same 5 ops as recorded
- Project overview: `PROJECT_README.md` in this repository (the code repository's `README.md`)

![Base Qwen3.5-4B vs KerasOps: synthetic held-out 8 to 91 of 103; all 53 real Keras ops 1 to 10 with one greedy answer (p = 0.004), 13 with verified@8; the 32 pre-registered headline ops 0 to 5 (p = 0.06), 8 with verified@8, a separate system result](docs/headline.png)

**At a glance:**
- **Results:** training Qwen3.5-4B on v4 (run 3) moves held-out v2 from 8 to 91 of 103. On the 53 real Keras
  ops:
  - the mean share of each op's NumPy tests passed (0 when none could run) goes from 8.0% to 57.0% (descriptive);
  - ops passing every Keras test on all 4 backends go from 1 to 10 (8 genuine; 6 also pass our verifier;
    footnote ¹ below);
  - with verified@8, the system answers 18 of 53 ops, and 13 of those (72%) pass Keras's tests and our
    verifier, all genuine.
  - for scale, untuned Qwen3.5-397B (a 397B-parameter mixture of experts) gets 16/103 and 1/53 as asked
    (pre-registered), and 77/103 and 18/53 once its invented function paths are rewritten afterwards (post hoc;
    `REFERENCE_RESULT.md`, `docs/KERASOPS_BENCH.md`);
  - the base 4B model with the same path rewrite gets 39/103 and 5/53 (post hoc; `POSTHOC_PLAN_2.md`): run 3 still
    leads far on held-out (p ≈ 10⁻¹²); on the real ops its remaining lead (7 vs 2) is not significant (p = 0.18).
- **Also released:**
  - a verifier notebook on Kaggle (`kaggle_verifier.ipynb`: Keras's tests, the passthrough check and our test-blind
    verifier) and a static results explorer Space (`space_static/`);
  - KerasOps-Bench (`docs/KERASOPS_BENCH.md`): the evaluation as a reusable benchmark, with a leaderboard of our 6 models plus 4 reference, control and ablation rows;
  - 5 Adaption Visualize charts and a row lookup;
  - a gated 300-row Adaptive Data pilot, and Adaptive Data's rewrite of all 2,298 training rows for run 4-AD (85% of
    changed-code rewrites verified;
    the ablation trained on them shows no significant difference from run 3);
  - 3 model-written Keras `.patch` files.

## Dataset Versions (v2 → v3 → v4)

| Version | Total Rows | Distinct Target Ops | Repair Share | Notes |
| --- | ---: | ---: | ---: | --- |
| **v2** (`adaption_sft_v2.csv`) | **1,494** | **510** | 34% | Used for Run 1 (`Qwen3.5-4B`, `da0f12cb…`); `984` from-scratch + `510` repair; `25.5%` template share |
| **v3** (`adaption_sft_v3.csv`) | **1,818** | **618** | 34% | Used for Run 2a (`4B`, `40f3b0b4…`) and Run 2b (`9B`, `21dffc53…`); `1,200` from-scratch + `618` repair; `21%` template share; adds `synth_catalog_gemini_7/8.py` (**108/108 verified**, **12 near-duplicates excluded**) |
| **v4** (`adaption_sft_v4.csv`) | **2,298** | **679** | **42.5%** | Used for Run 3 (`4B`, `ac601297…`); v3 + `480` new rows (`61×3=183` from `synth_catalog_v4_gemini9.py` [12 of Gemini's 73 tasks excluded as near-copies of eval ops or sharing a constant with a held-out v2 task; 61/61 kept tasks verified] + `297` `mutations_v4.py` repairs: 140 wrong formula, 32 stability guard, 50 invalid API, 25 undefined name, 50 dtype). Designed solely from held-out v1 error analysis (no Keras-op answers used). The 61 new tasks have a maximum code-token Jaccard similarity of `0.45` to held-out v2, under the pre-registered `0.46` threshold. |

- **Automated leakage check:** Passed across eval v1, eval v2, held-out v1, and held-out v2 (`no eval op targeted or defined`).
- **Visualize export (`data/visualize_v4.csv`):** **`2,298` rows** (v4, a superset of v3; built by `scripts/make_visualize_v4.py`). Facets: **`family`**, **`data_version`**, **`kind`**, **`repair_family`**, **`source`**. Charts: `visualize/` (made in Adaption Visualize, each number checked against the CSV; `visualize/README.md`). (Earlier `data/visualize_v2.csv` identified the thinnest v2 families as array creation `84` rows and integer arithmetic `75` rows, motivating v3.)

### Source Breakdown (`1,494` v2 → `1,818` v3 → `2,298` v4)

| Source | Rows | Notes |
| --- | ---: | --- |
| `gold_keras_commit` | 72 | 36 merged Keras 3 backend-agnostic ops (from-scratch + repair) |
| `seed` | 30 | Hand-authored seed tasks (`scripts/synth_catalog_seed.py`) |
| `template` | 381 | Programmatic compositions (`127/139` verified) |
| `gemini_1`–`gemini_3` (Batch 1) | 579 | Elementwise special functions, reductions, shape/layout, NN ops (`193/197` verified, 5 near-dups excluded) |
| `gemini_4`–`gemini_6` (Batch 2) | 432 | Array creation with `dtype`, integer arithmetic, offset/axis, `data_format` image, small linalg (`144/145` verified, 10 near-dups excluded) |
| **v2 Subtotal** | **1,494** | **510 unique target ops** |
| `gemini_7`–`gemini_8` (Run-2 Batch) | +324 | NumPy-API keyword-argument utilities (`axis`, `keepdims`, `dtype`, `k`, `ddof`, `data_format`); 108/108 verified, 12 near-dups excluded |
| **v3 Total** | **1,818** | **618 unique target ops (21% template share)** |
| `v4_gemini9` (Batch 9) | +183 | 61 boundary-singularity / unit-rescale tasks × (decompose, decompose_ref, repair); 12 of 73 excluded, 61/61 kept tasks verified |
| `mutations_v4.py` repairs (`synth_catalog_*`, `synth_templates`) | +297 | One verifier-rejected mutation of a verified helper per task, paired with the verifier report and the verified code |
| **v4 Total** | **2,298** | **679 unique target ops; repair share 42.5%** |

Facet view for Adaption Visualize: `data/visualize_v4.csv` (charts in `visualize/`). Two of the charts, made in Adaption Visualize from plain-language questions, show how the training data grew from v2 to v4 and which kinds of repair each version added:

![Adaption Visualize: rows by family and data version](visualize/1_family_by_version.png)

![Adaption Visualize: repair families by data version](visualize/3_repair_family_by_version.png)

### Held-Out v2 Construction & Timeline (`data/dataset_notes_v4.md`)
- **Held-out v2 (`data/tasks_heldout_v2.jsonl`, 103 tasks):** Written to held-out v1's recipe and domain mix (physics, chemistry, finance, statistics, signal processing, geometry, biology; ~30% singular-point tasks) and verified on all 4 backends (25 candidates removed for training-concept overlap, v1 variants, code overlap, or verification failure; `data/heldout_v2_exclusions.json`). Not described as blind-authored because the authors had read v1's error analysis; the safeguard is order and recipe.
- **Freeze timeline:** Held-out v2 was frozen in git at `21:54:49 IST` (`8ab2329`, `tasks_heldout_v2.jsonl` sha256 `e1bd4c6c…b9384`); Gemini's v4 batch arrived `~22:13`; the first v4 rows were written `22:14:47`; the identical held-out v2 bytes were committed to Hugging Face `~22:20`.

## Benchmark results (greedy pass@1; every table number recomputed in `docs/NUMBERS.md`)

Keras-op cells are **strict / genuine**:
- **Strict** includes the 3 TensorFlow-referenced image tests that TensorFlow-free CI skips.
- **Genuine** also requires that the fallback do its own computation instead of calling the native op.

| Split | Base 4B | Run 1 (4B, v2) | Run 2a (4B, v3) | **Run 3 (4B, v4, selected)** | Base 9B | Run 2b (9B, v3) |
|---|---:|---:|---:|---:|---:|---:|
| **Held-out v2 (103)** | 8 | 94 | 88 | **91** | 0 | 86 |
| Held-out v1 (128, diagnostic) | 0 | 87 | 93 | 91 | 0 | 89 |
| **Clean queue (32)** | 0 / 0 | 4 / 4 | 6 / 5 (TF-free 7) | **5 / 5**¹ | 0 / 0 | 7 / 7 |
| Exposed queue (4) | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 0 | 0 / 0 | 1 / 1 |
| Recent gold (17) | 1 / 1 | 3 / 2 | 6 / 4 | 4 / 3 | 0 / 0 | 4 / 3 |
| **All 53 Keras ops** | 1 / 1 | 7 / 6 | 12 / 9 (TF-free 13) | **10 / 8**¹ | 0 / 0 | 12 / 11 |

- **¹ Two of run 3's passes are not right, although Keras's tests accept them.**
  - `arccosh` uses log2 instead of the natural log; Keras's only arccosh value test uses inputs ≤ 1.
  - `rgb_to_grayscale` returns float32 for integer images; Keras's dtype test is float-only.

  Our verifier rejects both. The counts are the pre-registered test-based ones.
- **Selection (pre-registered).** `SELECTION_PROTOCOL.md` chose run 2a on held-out v1 (`SELECTION_RESULT.md`).
  Addendum 2 then made held-out v1 diagnostic, because its error analysis shaped v4, and chose between runs 2a
  and 3 on held-out v2 only. Run 3 won 91 vs 88 (exact McNemar p = 0.63), recorded in `SELECTION_RESULT_2.md`
  before any run 3 Keras-op result existed.
- **Selection-protocol rule 4** (the choice stands even if a non-selected run scores higher on the clean queue). Run 3 is below runs 2a and 2b on the real Keras ops. This is reported and not acted on. No pair
  of trained runs differs significantly on either held-out set (p = 0.12–0.87;
  `runs/results_heldout_v2_table.md`).
- **System results** are never the headline and never used for selection:
  - **verified@8** (first of 8 answers that our verifier accepts): run 3 reaches 13/53, all genuine (clean
    queue 8/32); 13 of the 18 accepted answers pass. Base 4B gets 1/53.
  - **repair@4** (the verifier's report sent back for up to 3 rounds): run 3 reaches 7/53 (`REPAIR_RESULT.md`).
- **The verifier behind both** (`scripts/op_verifier.py`, `scripts/verifier_specs.py`) was committed before any
  sample and never reads Keras's tests. It accepted 17/17 merged Keras helpers (after its specs were adjusted on those same helpers during development) and rejected 54/55 mutants.

## Data quality: what we measured (Dec 10, on `data/sft_full_v4.jsonl`)
**Strengths:**
- 2,298 rows, with 0 duplicate prompts.
- None of the 53 Keras eval ops, held-out v1 or held-out v2 appears among the training ops.
- Every synthetic task (all 643; the other 36 of the 679 tasks are merged Keras helpers) passed the 5 gates before any of its rows was written.

**A caveat on the gold rows.** The other 36 tasks are merged Keras helpers (72 rows), used as merged and not run
through our gates. They include:
- the buggy `_squareplus` (keras-team/keras#23702);
- a `layer_normalization` helper that fails our Gate 1 lint.

**Weakness 1: mostly invented ops.** About 44 of the 679 ops have real library names. 36 of those are the merged
Keras helpers (72 rows, from 33 commits), and about 8 are synthetic (`logit`, `xlogy`, `huber`, ...). The rest
are invented compositions such as `cube_abs_over_sum_sq`.
- Real-API rules (axes, offsets, indexing modes, `tensordot` axes) are under-represented.
- That is where run 3's real-op failures are. Of 43, 35 are logic errors (16 shape, axis or indexing; 12 numeric;
  5 dtype; 2 coding), and 8 are API, name, cut-off or contract failures. It also fits 88% on held-out synthetic
  tasks against 19% on real ops.

**Weakness 2: repair rows are near-copies.** 976 rows (42.5%) are repairs of a single planted mutation: 940 from
synthetic tasks and 36 from the gold helpers.
- In the 940 synthetic ones, the broken code is a median 93% similar to the fix (difflib ratio).
- This fits run 3 repeating its code under repair@4.

**The next version** would add:
- a pool of tasks built on real numpy and scipy functions;
- repair rows built from the model's own real failures;
- fewer near-copy repairs;
- verified answers sampled from the model.

**Scaling.** A pre-registered 27B run on this exact data was refused by AutoScientist: 27–35B models need at
least 10,000 rows (`PHASE2_LOG.md`). A second, pre-registered 27B run (`PHASE2B_SCALING_PROTOCOL.md`) trained on
the 4,216 rows of `training_run4ad` plus 5,784 platform general-diversity rows; domain augmentation rows stayed at 0.
It passes 18 of the 53 Keras ops (base 3), though the base with its function paths fixed passes 17
(`runs/phase2b_report.md`).

## Adaptive Data (`ADAPTIVE_DATA_STUDY.md`)
- **Run 4-AD** (pre-registered in `SELECTION_PROTOCOL_ADDENDUM_6.md` before it ran): with Keras's function layout
  added to the blueprint and prompts left untouched, Adaptive Data adapted all 2,298 training rows. **1,778 of
  2,095 changed-code rewrites (85%) verify on 4 backends as written**, against 38% in the pilot below; rewrites
  calling a nonexistent `backend.ops` function fell from 54.7% of rows to 0.2%. In all, 1,918 rewritten rows pass our checks (1,777 verified code changes and 141 rewrites of the spec text only);
  with run 3's 2,298 rows they make the 4,216-row `training_run4ad` set (`data/adaption_sft_4ad.csv`; Adaptive
  Data's full output is `data/adaptive_4ad_0b4b7ef0.jsonl`), which trained an ablation adapter with AutoScientist
  (LoRA rank 64; run 3: 32). Graded exactly like run 3, it shows no significant difference from run 3
  (held-out v2 92 vs 91; the 53 ops 9 vs 10 strict, 7 vs 6 with our verifier; every paired p = 1), so run 3 stays
  the released model.

### The pilot
- **What we ran:** a 300-row pilot, pre-registered with a stop gate (`SELECTION_PROTOCOL_ADDENDUM_3.md`).
- **Adaption's grade:** rose from D to A (summary) and from B to A (detailed).
- **What our verifier found:** 107 of 281 checkable rewrites (38%) pass 4-backend verification. Of the 174
  rejected, 148 call `backend.ops.*` functions that do not exist. Our own blueprint text may have encouraged this
  (see the study's fairness note).
- **Outcome:** the gate stopped us from training on it: 40% of rows failed our prompt-integrity or format checks
  (the bar was 30%). The low code yield alone would have locked completions to the original code.
- **Post hoc** (`POSTHOC_PLAN_2.md`, planned before it ran): with only those function paths rewritten, 124 of the
  174 rejected rewrites pass the same check, so 231 of 281 (82%) verify. On the code, Keras's private layout was
  the main problem. The prompt checks are unaffected, so the gate decision stands.
- **Released:** `data/adaptive_pilot_831aaf21.jsonl` (all 300 rows), `data/adaptive_pilot_verified.jsonl`
  (the 107 rewrites verified as written) and `data/adaptive_pilot_verified_pathfix.jsonl` (the 124 that verify
  after the path fix, with the number of paths fixed in each).

## Native-passthrough finding
Keras's tests force the backend-agnostic path on, but every test backend also has the native op. So a
"fallback" that calls `backend.ops.numpy.<op>(...)` passes Keras's tests while implementing nothing.
- **Flagged greedy passes** (`runs/passthrough_audit.md`): run 1 `empty_like`; run 2a `empty_like`, `gcd`,
  `cross`; run 2b `gcd`; run 3 `gcd`, `arctanh`.
- **What we do about it:** genuine counts are reported beside strict ones, and the patch builder refuses
  passthroughs.

## Limitations
- **Mixed-dtype promotion is under-tested in held-out.** Gate 4 gives every input the same dtype, so reading the
  dtype only from the first argument is not caught (24 of 32 such multi-input run 1 answers passed).
- **Mixed boundary points are not tested in held-out.** Outside `domain="any"`, Gate 2 tests all-zeros as the
  only boundary point, so asymmetric boundaries such as `a=0, b>0` go untested.
- **Held-out v2 appears easier than v1.** Run 1 goes from 68.0% to 91.3%, and base 4B from 0/128 to 8/103.
- **Synthetic tasks inherit the gates' blind spots.** They are Gemini-authored to our recipes and verified by
  our gates (`VERIFIER_KNOWN_LIMITATIONS.md` covers the verified@8 specs).

## Verified patches and other findings (`patches/INDEX.md`)
- **Released, from run 3's answers:** `cdist` (80/80), `rsqrt` (22/22), `sinc` (26/26), with the code unedited
  apart from ruff formatting. Each passes on all 4 backends, with the agnostic flag at its default and forced on,
  and passes our test-blind verifier.
- **Withdrawn** (`patches/not_released/`):
  - `arccosh` is mathematically wrong (log2 instead of the natural log), yet passes 26/26, because Keras's only
    arccosh value test uses inputs ≤ 1;
  - `rgb_to_grayscale` returns float32 for integer images (Keras's dtype test is float-only).
- **`squareplus`:** an open Keras bug ([keras-team/keras#23702](https://github.com/keras-team/keras/issues/23702)),
  reproduced independently. Our patch, authored outside the model (with Claude, not model output), passes all 13 existing tests with the agnostic path forced on, where
  the merged code passes 5. It passes 24/24 once the tests are parameterized.
- **OpenVINO:** on keras-openvino@89acd6a, `keras.ops.max` and `keras.ops.min` ignore NaN, unlike numpy, jax
  and mlx. This dropped 16 synthetic tasks during verification.
- **Earlier release:** run 2a's patches are archived in `patches/run2a/`.

**Authorship and tools.** Individual entry by Dhiraj (Keras/KerasHub contributor: [GSoC 2025 final report](https://docs.google.com/document/d/1lSHaGIklScyBom974Uner6lNIJvKeXMZFCr_1YXhBgA/edit?usp=sharing); merged PRs keras-hub [#2290](https://github.com/keras-team/keras-hub/pull/2290) and [#2346](https://github.com/keras-team/keras-hub/pull/2346), keras-team/kinetic [#275](https://github.com/keras-team/kinetic/pull/275)), who conceived and directed the project, set the requirements for the 4-backend grading, verification gates, and pre-registered protocols, ran the Adaption and Kaggle jobs, and reviewed all results and releases. AI tools were used throughout under his direction (Claude Code for scripts, harness, grading runs, and documentation—carrying nearly all git commits; Gemini for synthetic task batches, early prototypes, and reviews).
Dhiraj's accounts: Hugging Face `Bond789`, Kaggle `dhirajmatam`, GitHub `Dhiraj099`.
