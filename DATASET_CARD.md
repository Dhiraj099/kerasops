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
---

# Keras 3 Backend-Agnostic Op Fallback Dataset (v2 → v4 + Eval v2 + Held-Out v1 & v2)

A curated, 4-backend-verified SFT dataset (**v2: 1,494 rows**; **v3: 1,818 rows**; **v4: 2,298 rows**) and evaluation suite (**53 Keras ops** + **128-task held-out v1** + **103-task held-out v2**) for training and evaluating models that write backend-agnostic private op helpers (`def _<op_name>(...):`) for [Keras 3](https://github.com/keras-team/keras/issues/24167).

- **Dataset repository:** [`Bond789/kerasops-backend-agnostic-ops`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops)
- **Selected final model repository:** `Bond789/kerasops-qwen3.5-4b-lora` (selected run: `[R3]` — Run 2a vs. Run 3 decided by held-out v2 `pass@1`)

Every synthetic training task and held-out task passed 5 automated verification gates across **4 real Keras 3 backends** (`numpy`, `jax`, `mlx`, `openvino`) on `keras@5c5480d`.

## Dataset Versions (v2 → v3 → v4)

| Version | Total Rows | Distinct Target Ops | Repair Share | Notes |
| --- | ---: | ---: | ---: | --- |
| **v2** (`adaption_sft_v2.csv`) | **1,494** | **510** | 34% | Used for Run 1 (`Qwen3.5-4B`, `da0f12cb…`); `984` from-scratch + `510` repair; `25.5%` (`26%`) template share |
| **v3** (`adaption_sft_v3.csv`) | **1,818** | **618** | 34% | Used for Run 2a (`4B`, `40f3b0b4…`) and Run 2b (`9B`, `21dffc53…`); `1,200` from-scratch + `618` repair; `21%` template share; adds `synth_catalog_gemini_7/8.py` (**108/108 verified**, **12 near-duplicates excluded**) |
| **v4** (`adaption_sft_v4.csv`) | **2,298** | **679** | **42.5%** | Used for Run 3 (`4B`, `ac601297…`); v3 + `480` new rows (`61×3=183` from `synth_catalog_v4_gemini9.py` [12 of Gemini's 73 tasks excluded as near-copies of eval ops or sharing a constant with a held-out v2 task; 61/61 kept tasks verified] + `297` `mutations_v4.py` repairs: 140 wrong formula, 32 stability guard, 50 invalid API, 25 undefined name, 50 dtype). Designed solely from held-out v1 error analysis (no Keras-op answers used). Max overlap of the 61 new tasks with held-out v2 is `0.45` (`≤ 0.46`). |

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

Facet view for Adaption Visualize: `data/visualize_v4.csv` (charts in `visualize/`).

### Held-Out v2 Construction & Timeline (`data/dataset_notes_v4.md`)
- **Held-out v2 (`data/tasks_heldout_v2.jsonl`, 103 tasks):** Written to held-out v1's recipe and domain mix (physics, chemistry, finance, statistics, signal processing, geometry, biology; ~30% singular-point tasks) and verified on all 4 backends (25 candidates removed for training-concept overlap, v1 variants, code overlap, or verification failure; `data/heldout_v2_exclusions.json`). Not described as blind-authored because the authors had read v1's error analysis; the safeguard is order and recipe.
- **Freeze timeline:** Held-out v2 was frozen in git at `21:54:49 IST` (`8ab2329`, `tasks_heldout_v2.jsonl` sha256 `e1bd4c6c…b9384`); Gemini's v4 batch arrived `~22:13`; the first v4 rows were written `22:14:47`; the identical held-out v2 bytes were committed to Hugging Face `~22:20`.

## Pre-Registered Model-Selection Rule & Benchmark Results

> **Model selection ([`SELECTION_PROTOCOL.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/SELECTION_PROTOCOL.md) & [`SELECTION_PROTOCOL_ADDENDUM_2.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/SELECTION_PROTOCOL_ADDENDUM_2.md)):** Phase 1 selected Run 2a by held-out v1 `pass@1` (`93/128`, `SELECTION_RESULT.md`). Under Addendum 2 §3, held-out v1 is diagnostic and **held-out v2 (103 tasks)** selects between **Run 2a and Run 3 only** (`[R3]`). All models are reported on every split; the **32-op clean-queue headline is never used for selection** (avoids selecting on the test set).

**Headline Keras-op counts are strict** (TF-free tests plus the 3 TF-referenced image correctness tests re-run with TensorFlow). **Genuine counts** (passes strict Keras tests AND does its own computation, excluding `native_passthrough` fallbacks) and **TF-free counts** are shown alongside, never instead:

- **Held-out v2 (`data/tasks_heldout_v2.jsonl`, 103 tasks, Addendum 2 selection):** Base 4B `8/103 (7.8%)`, Run 1 `94/103 (91.3%, +83.5 pp)`, Run 2a `88/103 (85.4%, +77.7 pp)`, Base 9B `0/103 (0.0%)`, Run 2b `86/103 (83.5%, +83.5 pp)`, Run 3 `[R3]`.
  - *Honest reporting (`runs/results_heldout_v2_table.md`):* v2 looks easier than v1 (Run 1 `68.0% → 91.3%`; Base 4B `0/128 → 8/103`), Runs 1 and 2a flip order between v1 and v2, and no pair differs significantly on either set (exact two-sided McNemar `p` in `0.12–0.87`). Run 1's lead on v2 is reported and not acted on (not a candidate under Addendum 2).
- **Held-out v1 (`data/tasks_heldout.jsonl`, 128 tasks, diagnostic; max code-token overlap `0.46` against v2 training when it was built, `0.57` against v3 training under the current `scripts/overlap_check.py` metric):** Base 4B `0/128 (0.0%)`, Run 1 `87/128 (68.0%)`, Run 2a `93/128 (72.7%)`, Base 9B `0/128 (0.0%)`, Run 2b `89/128 (69.5%)`, Run 3 `[R3]`.
- **Clean queue (`eval_queue_clean`, 32 ops, headline; `logsumexp`, `tril`, `triu` kept with partial-overlap disclosure):** Base 4B `0/32` (gen `0/32`), Run 1 `4/32` (gen `4/32`), Run 2a `6/32 (18.8%)` (TF-free `7/32`; gen `5/32`), Base 9B `0/32` (gen `0/32`), Run 2b `7/32 (21.9%)` (gen `7/32`), Run 3 `[R3]`.
- **All queue (`eval_queue`, 36 ops, incl. 4 exposed: `logaddexp`, `logaddexp2`, `arctanh`, `tri`):** Base 4B `0/36` (gen `0/36`), Run 1 `4/36` (gen `4/36`), Run 2a `6/36 (16.7%)` (TF-free `7/36`; gen `5/36`), Base 9B `0/36` (gen `0/36`), Run 2b `8/36 (22.2%)` (gen `8/36`), Run 3 `[R3]`.
- **Recent gold (`eval_recent_gold`, 17 ops, separate):** Base 4B `1/17` (gen `1/17`), Run 1 `3/17` (gen `2/17`), Run 2a `6/17 (35.3%)` (gen `4/17`), Base 9B `0/17` (gen `0/17`), Run 2b `4/17 (23.5%)` (gen `3/17`), Run 3 `[R3]`.
- **All 53 Keras ops:** Base 4B `1/53` (gen `1/53`), Run 1 `7/53` (gen `6/53`), Run 2a `12/53 (22.6%)` (TF-free `13/53`; gen `9/53`), Base 9B `0/53` (gen `0/53`), Run 2b `12/53 (22.6%)` (gen `11/53`), Run 3 `[R3]`.
- **Descriptive, not pre-registered:** Mean per-op NumPy Keras test pass rate (`≥90%` / near-misses): Base 4B `8.0%` (`1/0`), Run 1 `56.7%` (`21/14`), Run 2a `59.2%` (`23/11`), Base 9B `6.8%` (`0/0`), Run 2b `56.7%` (`21/9`), Run 3 `[R3]`.

## Native-Passthrough Finding & `verified@8` Verifier

Our `verified@8` verifier uncovered a blind spot in test-based grading (`runs/passthrough_audit.md`): Keras's tests force the backend-agnostic path on, but every test backend also provides the native op, so a "fallback" calling `backend.ops.numpy.<op>(...)` passes Keras's tests while implementing nothing. Five greedy answers were flagged (`Run 1`: `empty_like`; `Run 2b`: `gcd`; `Run 2a`: `empty_like`, `gcd`, `cross`), motivating the genuine counts alongside strict counts above and the withdrawal of Run 2a's `cross` patch.

The frozen `verified@8` verifier (`scripts/op_verifier.py`, `scripts/verifier_specs.py`, `VERIFIED8_IMPLEMENTATION.md`) never reads Keras's unit tests, calibrated at **17/17** merged helpers accepted and **54/55** mutants rejected, and achieved **23/30 (77%)** precision and **249/265** agreement on the 265 retrospective greedy answers. `verified@8` results (`[R3]`) are reported strictly as a **system-level result**, never as the headline and never for selection.

## Limitations

- **Mixed-dtype promotion is under-tested in held-out:** Gate 4 gives every input the same dtype, so reading dtype only from the first argument is not caught (`24` of `32` such multi-input Run-1 answers passed).
- **Mixed boundary points are not tested in held-out:** Outside `domain="any"`, Gate 2 tests all-zeros as the only boundary point, leaving asymmetric boundaries such as `a=0, b>0` untested.
- **Held-out v2 appears easier than v1** (Run 1: `68.0%` → `91.3%`; Base 4B: `0/128` → `8/103`), and no pair of trained runs differs significantly on either set (`runs/results_heldout_v2_table.md`).
- **Test-based grading has a blind spot:** a fallback that calls the native op passes Keras's tests on every backend that has the op; we report "genuine" counts alongside (`runs/passthrough_audit.md`).
- **Synthetic tasks are Gemini-authored to our recipes and verified by our gates**, so they inherit the gates' blind spots (`VERIFIER_KNOWN_LIMITATIONS.md` for the verified@8 specs).

## Verified Patches & Verifier Findings (`patches/INDEX.md`)
- **Released Run 2a patches (5 ops + `squareplus` fix):** `arccosh` (`26/26`), `cdist` (`80/80`), `hsv_to_rgb` (`16/18` TF-free, also verified with TF), `rsqrt` (`22/22`), `sinc` (`26/26`), plus hand-written `squareplus` fix (`24/24` vs. `5/13` forced-agnostic baseline; `repro_squareplus.py` exits `1 → 0`). `rgb_to_grayscale` (TF-reference failure) and `cross` (withdrawn: `native_passthrough`) are in `patches/not_released/`.
- **OpenVINO `max`/`min` finding:** Native `keras.ops.max`/`min` on `keras-openvino@89acd6a` ignore `NaN`.
