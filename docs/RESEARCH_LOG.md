> **Historical log, kept as written through Dec 9, 2026.** Later corrections and results are in the cards,
> `docs/NUMBERS.md`, `REFERENCE_RESULT.md` and `POSTHOC_PLAN_2.md`; where they differ, those win.

# KerasOps: package v1.13 (Claude, 9 Dec 2026): run 3 trained; base 9B graded; verified@8 verifier and sampler committed before any sample

A small model that writes Keras backend-agnostic `_<op>()` fallbacks, graded by Keras's own tests.
Pinned to keras@5c5480d (2026-12-07), keras-mlx@ccf75b0, keras-openvino@89acd6a.

## What's here

| Path | What it is |
|---|---|
| `data/gold_all.jsonl` | All 53 merged `_<op>()` helpers with the backend-agnostic guard (49 numpy, 3 nn, 1 math), with PR, date, public spec and numpy-backend reference |
| `data/train_gold.jsonl` | 36 helpers merged before 2026-11-04 (training) |
| `data/tasks_eval.jsonl` | 35 eval tasks: 17 `eval_recent_gold` (merged 2026-11-04 to 12-07) + 18 `eval_queue` (no helper yet, no open PR). Leakage check passes |
| `data/collected_ids.txt` | pytest node IDs for numpy/math/linalg/image op tests at the pinned commit |
| `data/synth_rows_seed.jsonl` | 44 verified synthetic rows from 10 seed tasks (decompose, decompose_ref, repair) |
| `data/sft_rows_gold.jsonl`, `data/gold_specs.json` | 105 gold SFT rows (36 gold + 69 repair) and their editable `<spec>` texts |
| `runs/oracle_results.jsonl` | Grader calibration: 17/17 merged eval helpers pass on 4 backends |
| `scripts/keras_test_grader.py` | `sweep` / `grade`: splices a candidate into a Keras worktree, runs the op's own tests with the agnostic path forced on, on numpy/jax/mlx/openvino; adds Gate-1 lint |
| `scripts/force_agnostic_plugin.py` | pytest plugin that pins the agnostic flag on (parameterized tests otherwise reset it to False) |
| `scripts/generate.py` | Kaggle GPU generation: Qwen3.5-4B (or + LoRA), greedy, thinking off; asserts LoRA weights actually loaded |
| `kaggle_baseline.ipynb` | One-click baseline: generate, then grade |
| `scripts/synth_build.py`, `synth_catalog_seed.py` | Synthetic task verifier (5 gates x 4 backends) and row builder, with bug mutations for repair rows |
| `scripts/mine_gold.py`, `build_tasks.py` | Rebuild the data from a Keras checkout |
| `scripts/repro_squareplus.py` | Repro of an open bug in merged Keras code (keras-team/keras#23702; below) |
| `gemini_diff/*.diff` | Changes to Gemini's scripts, for review |

## Verified today
- Grader: merged `hypot` passes 114-116 tests per backend on all 4; a broken version fails about 80; a missing-guard version passes tests but fails Gate 1.
- Sweep of merged helpers with the agnostic path forced on: 49 of 53 ops have collected tests; jax 2,326 passed / 0 failed, numpy 2,318 passed / 0 failed. No tests collected for `rms_normalization`, `layer_normalization`, `squareplus` (nn_test.py needs torch, not installable here; Kaggle has it) and `cbrt`.
- Oracle run: all 17 `eval_recent_gold` merged helpers spliced back through the grader pass on numpy, jax, mlx and openvino (17/17), so the grader does not reject correct code. Note `fliplr`/`flipud` have only 4 tests each.
- `_sinc` (queue op) written by Claude: 14/14 tests on numpy, jax, mlx, openvino. It's a candidate PR once Dhiraj has reviewed and understood it.
- Seed synthetic generator: 10/10 tasks pass all gates on 4 backends -> 44 rows; planted bugs are rejected (missing guard 10/10, public `ops` 10/10, single-where autodiff caught on jax).

## Runs (Adaption AutoScientist, all raw mode, SFT LoRA, augmentation 0, reasoning off, voucher)
| Run | Model | Data | Run ID | State file | Adaption result |
|---|---|---|---|---|---|
| 1 | Qwen/Qwen3.5-4B | v2 (1,494) | da0f12cb-b9f5-4d6d-9d61-7b368e87760a | adaption_state.json | succeeded 2026-12-09 09:14 IST, 3/3 rounds, best win rate 0.6241 (target 0.7) |
| 2a | Qwen/Qwen3.5-4B | v3 (1,818) | 40f3b0b4-8f63-4a84-95b4-469abb7f5c2d | state_v3_4b.json | succeeded 2026-12-09 09:57 IST, 3/3 rounds, best win rate 0.6791 (LoRA r32, 3 epochs, lr 1e-4) |
| 2b | Qwen/Qwen3.5-9B | v3 (1,818) | 21dffc53-2890-4327-96ef-cdb83908e360 | state_v3_9b.json | succeeded 2026-12-09 10:05 IST, 3/3 rounds, best win rate 0.6383 (LoRA r16, 6 epochs, lr 1e-4) |
| 3 | Qwen/Qwen3.5-4B | v4 (2,298) | ac601297-09c4-4d1e-a620-27028f0a2935 | state_v4_4b.json | succeeded 2026-12-09 23:20 IST, stopped after 2/3 rounds, best win rate 0.6602 (LoRA r32, 3 epochs, lr 1.5e-4; target 0.7; dataset 317c408e-efeb-47d2-aabd-4a69dadcbf59); final training run per addendum 2. Win rates are on each run's own split, so selection vs run 2a uses held-out v2 only |

## Final results (selected model: run 3, per addendum 2)
Selection record: `SELECTION_RESULT_2.md`. Run 3 was chosen over run 2a on held-out v2 (91/103 vs 88/103, exact McNemar p = 0.63), committed before any run 3 Keras-op result was graded. Keras-op counts are strict (TF-free selection plus the 3 TF-referenced image tests); "genuine" also requires that the fallback does its own computation (`runs/passthrough_audit.md`). Paired tests: `runs/results_heldout_v2_table.md`.

| Split | Base 4B | Base 9B | Run 1 (4B, v2) | Run 2b (9B, v3) | Run 2a (4B, v3) | **Run 3 (4B, v4), selected** |
|---|---:|---:|---:|---:|---:|---:|
| Held-out v2 (103, selection metric) | 8 | 0 | 94 | 86 | 88 | **91 = 88.3%** (+80.6 pp vs base 4B) |
| Held-out v1 (128, diagnostic) | 0 | 0 | 87 | 89 | 93 | 91 = 71.1% |
| Clean queue (32, headline): strict / genuine | 0 / 0 | 0 / 0 | 4 / 4 | 7 / 7 | 6 / 5 | **5 / 5 = 15.6%** |
| Exposed queue (4) | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 1 | 0 / 0 | 1 / 0 |
| All queue (36) | 0 / 0 | 0 / 0 | 4 / 4 | 8 / 8 | 6 / 5 | 6 / 5 |
| Recent gold (17) | 1 / 1 | 0 / 0 | 3 / 2 | 4 / 3 | 6 / 4 | 4 / 3 |
| All 53 Keras ops: strict / genuine | 1 / 1 | 0 / 0 | 7 / 6 | 12 / 11 | 12 / 9 | **10 / 8 = 18.9% / 15.1%** |
| Adaption win rate (tie-break only) | – | – | 0.6241 | 0.6383 | 0.6791 | 0.6602 |

- **Rule 4 (reported, not acted on):** run 3 scores below runs 2a and 2b on the real Keras ops (strict 10/53 vs 12/53; genuine 8 vs 9 and 11; clean queue 5 vs 6 and 7). Selection used held-out v2 only, as pre-registered, and the trained runs do not differ significantly on either held-out set.
- **Run 3's Keras-op passes (strict):** queue `arccosh`, `arctanh`*, `cdist`, `rgb_to_grayscale`, `rsqrt`, `sinc`; recent gold `divide_no_nan`, `exp2`, `fabs`, `gcd`* (\* fallback calls the native op). Its `rgb_to_grayscale` also passes the `tf.image` reference test (run 2a's did not).
- **Correction (Dec 10, after an independent audit):** `arccosh` (log2 instead of the natural log) and `rgb_to_grayscale` (float32 for integer images) pass Keras's tests but are not right; their patches are withdrawn to `patches/not_released/`, and 3 run 3 patches are released (`cdist`, `rsqrt`, `sinc`). The line below is kept as it was written.
- **Patches (`patches/INDEX.md`):** run 3's 5 verified queue ops (`arccosh`, `cdist`, `rgb_to_grayscale`, `rsqrt`, `sinc`; tested unedited on 4 backends with the flag default and forced, TensorFlow installed) + the `squareplus` fix. Run 2a's earlier patches are archived in `patches/run2a/`.
- **verified@8** (system-level, addendum 2 §5): running on Kaggle for run 3 and the base 4B control.
- **Adaptive Data:** pilot study and the pre-registered decision not to train on it: `ADAPTIVE_DATA_STUDY.md`, addendum 3.

## Results before addendum 2: all runs (run 2a was selected under the original protocol)
Full tables: `runs/results_table_all_strict.md` (headline), `runs/results_table_all.md` (TF-free count), `RUN_COMPARISON.md`.
Selection record: `SELECTION_RESULT.md`. It was committed from the held-out results before any 2a/2b Keras-op result was graded.

**Headline counts are strict.** Keras skips three image-op correctness tests when TensorFlow is not installed, because they use `tf.image` as the reference. Our grading environment has no TensorFlow (Keras's TF-free CI skips them too), so we re-ran exactly those tests with TensorFlow installed (`runs/tf_reference_check_*.jsonl`).

| Split | Base 4B | Base 9B | Run 1 (4B, v2) | Run 2b (9B, v3) | **Run 2a (4B, v3), selected** |
|---|---:|---:|---:|---:|---:|
| Held-out synthetic (selection metric) | 0/128 | 0/128 | 87/128 | 89/128 | **93/128 = 72.7%** |
| Clean queue (headline) | 0/32 | 0/32 | 4/32 | 7/32 | 6/32 = 18.8% |
| Exposed queue | 0/4 | 0/4 | 0/4 | 1/4 | 0/4 |
| All queue | 0/36 | 0/36 | 4/36 | 8/36 | 6/36 |
| Recent gold | 1/17 | 0/17 | 3/17 | 4/17 | **6/17 = 35.3%** |
| All 53 Keras ops | 1/53 | 0/53 | 7/53 | 12/53 | 12/53 = 22.6% |
| Adaption win rate (tie-breaker only) | – | – | 0.6241 | 0.6383 | 0.6791 |

Base 9B (`Qwen/Qwen3.5-9B`, no adapter) is run 2b's matched base. It passes nothing: on the 53 Keras ops it invents API paths (27) or runs out of tokens (20).

- **The TF check changes one result.** Run 2a's `rgb_to_grayscale` passes every TF-free test but fails the `tf.image` reference test, because it drops the channel axis. Run 1's `rgb_to_grayscale` and run 2a's `hsv_to_rgb` pass it.
- **The TF-free counts, as Keras's TF-free CI would report them,** are run 2a 7/32 clean queue and 13/53 all Keras ops. The other runs' numbers are unchanged.
- **Small finding for Keras:** in TF-free CI, nothing checks `rgb_to_grayscale`'s output values or shape. Its only correctness test needs TensorFlow, and the shape tests go through the symbolic path.
- **Keras ops run 2a passes (strict):**
  - queue: `arccosh`, `cdist`, `cross`*, `hsv_to_rgb`, `rsqrt`, `sinc`
  - recent gold: `divide_no_nan`, `empty_like`*, `fabs`, `fliplr`, `flipud`, `gcd`*
  - \* passes Keras's tests, but its fallback calls the native op (see the next section).
- **Protocol rule 4:** run 2b scores higher than run 2a on the clean queue (7/32 vs 6/32) and all queue (8/36 vs 7/36 TF-free, 6/36 strict). This is reported and does not change the selection, which uses held-out pass@1 only. The two runs tie on all 53 Keras ops (12/53).
- **Run 2b vs the 9B base:** +69.5 pp held-out, +21.9 pp clean queue (the 9B base passes nothing).
- **9B vs 4B:** on the same v3 data, the 9B model scores lower on held-out (89 vs 93).
- **Patches:** `patches/` holds 5 of run 2a's verified queue ops. `rgb_to_grayscale` (TF reference) and `cross` (native passthrough) are in `patches/not_released/`. See `patches/INDEX.md`.

### Finding: "fallbacks" that call the native op (found by the verified@8 verifier, 2026-12-09)
Keras's tests force the backend-agnostic path on, but every backend they run on also has the native op. So a fallback that just calls `backend.ops.numpy.<op>(...)` itself passes them while implementing nothing; it would fail on exactly the backend the fallback is for. The verified@8 verifier's lint flags this (`native_passthrough`), and its retrospective check on our earlier greedy answers found five that pass Keras's tests this way: run 1 `empty_like`; run 2b `gcd`; run 2a `empty_like`, `gcd` and `cross` (`cross` pads 2-vectors itself, then calls the native `cross`). Counting only answers that pass Keras's tests **and** do their own computation (`runs/passthrough_audit.md`):

| Split | Base 4B | Base 9B | Run 1 | Run 2b | Run 2a (selected) |
|---|---:|---:|---:|---:|---:|
| Clean queue (32) | 0/32 | 0/32 | 4/32 | 7/32 | 5/32 (6) |
| All queue (36) | 0/36 | 0/36 | 4/36 | 8/36 | 5/36 (6) |
| Recent gold (17) | 1/17 | 0/17 | 2/17 (3) | 3/17 (4) | 4/17 (6) |
| All Keras ops (53) | 1/53 | 0/53 | 6/53 (7) | 11/53 (12) | 9/53 (12) |

(In brackets: the strict Keras-test count, when it differs.) The selection is unchanged: it uses held-out pass@1 only, and held-out ops have no native op to call. Under protocol rule 4 this is reported and not acted on. Run 2a's `cross` patch is withdrawn, and `make_patches.py` now refuses a native-passthrough answer. The held-out evaluation cannot have this problem, because its ops do not exist natively.

## Results so far: base vs run 1 (graded 2026-12-09)
Full table: `runs/results_table_r1.md` (JSON alongside). Grading: Keras's own tests on numpy, jax, mlx and openvino for the 53 Keras ops; 5 gates x 4 backends for the 128 held-out tasks. A task passes only if it passes everywhere.

| Split | Tasks | base (Qwen3.5-4B) | r1 |
|---|---:|---:|---:|
| Held-out synthetic (selection metric) | 128 | 0/128 | **87/128 = 68.0%** |
| Clean queue (headline, never used for selection) | 32 | 0/32 | 4/32 = 12.5% |
| Exposed queue (disclosed, excluded from headline) | 4 | 0/4 | 0/4 = 0.0% |
| All queue | 36 | 0/36 | 4/36 = 11.1% |
| Recent-gold Keras ops | 17 | 1/17 | 3/17 = 17.6% |
| All 53 Keras ops | 53 | 1/53 | 7/53 = 13.2% |

- **Keras ops r1 passes:** `cdist`, `rgb_to_grayscale`, `rsqrt`, `sinc` (queue); `divide_no_nan`, `empty_like`, `fabs` (recent gold).
- **Descriptive, not pre-registered:** the share of an op's Keras tests that pass on numpy, averaged over the 53 ops, rises from 8.0% to 56.7%. 14 ops pass at least 90% of their numpy tests but still fail somewhere (e.g. `hypot` 112/114, `ldexp` 68/69).
- **Failure causes on Keras ops:**
  - invented API paths: 16 -> 5
  - forbidden imports: 13 -> 0
  - cut off: 21 -> 0
  - contract (Gate 1): 0 -> 1
  - wrong logic: 2 -> 40 (r1 now writes complete, runnable code whose remaining errors are semantic; with passed 1 -> 7 the counts sum to 53)
- **Held-out error analysis:** `runs/r1_heldout_error_analysis.md`.
- **Repeat 4B base run:** a Kaggle run intended as the 9B baseline actually used the 4B model (MODEL left at 4B). Its files are `runs/*base4b_repeat*` and `runs/results_table_base_repeat.md`. It reproduces the 4B baseline exactly: Keras ops 1/53, held-out 0/128, same failure categories (99/181 outputs byte-identical). The notebooks now assert that TAG and MODEL agree. A real 9B base run is pending.
- **Grader speed-up:** `keras_test_grader.py grade --fail-fast` stops testing an op after its first failing backend (used for r1 ops after the first 16). Backends run in the order numpy, jax, mlx, openvino, so overall pass/fail and the descriptive numpy pass rate are unaffected; per-backend counts are missing only for the backends after the first failing one. `--resume` continues an interrupted grading run.
- **Selection:** run 2a (see the section above).

Base held-out baseline graded: 0/128 (89 crashes on invented API paths, 30 forbidden imports, 9 contract). Full base table: `runs/results_table_base.md`.

## v1.7
- **v3 dataset (`data/adaption_sft_v3.csv`, `data/sft_full_v3.jsonl`): 1,818 rows** = 1,200 from scratch + 618 repair (34%), 618 distinct functions, template share 21%. Adds Gemini's run-2 batch (`synth_catalog_gemini_7/8.py`): array creation with `dtype`, integer arithmetic, reductions with axis/keepdims/ddof, offset/shift with `k`, and `data_format` image utilities. 108/108 verified on numpy, jax, mlx, openvino; 12 near-duplicates of eval ops excluded (ptp-, inner/vdot-, correlate-, cdist-, meshgrid- and rgb_to_grayscale-like; reasons in `synth_build.NEAR_DUPLICATE_EXCLUDE`).
- `assemble_dataset.py`: held-out rows are never assembled into training; the leakage check now covers eval v1, eval v2 and held-out names; `--tag` writes versioned outputs (v3 here; v1/v2 files unchanged).
- **Run-2 options (decide after run-1 grading):** (a) Qwen3.5-4B warm-started from run 1 on v3 (push run 1's raw adapter to HF first); (b) Qwen3.5-4B fresh on v3; (c) Qwen3.5-9B on v3 (`adaption_run.py --model Qwen/Qwen3.5-9B --state state_9b.json`). Same settings otherwise (raw, SFT, LoRA, augmentation 0, reasoning off).
- **Gemini's review applied:** `REPO_README.md` (patches provenance; headline wording "no merged helper at keras@5c5480d" + partial-overlap note; JSON snippet fix), `patches/INDEX.md` provenance note (sinc/rsqrt are Claude stand-ins), `space/README.md` + `space/requirements.txt` added, Space repo links now Space variables (`KOPS_MODEL_URL`, `KOPS_DATASET_URL`, `KOPS_CODE_URL`); fixed a missing `import os` in `space/app.py`. Gemini's updated cards + `HACKCULTURE_SUBMISSION.md` included.

## v1.6
- **Held-out synthetic eval (`data/tasks_heldout.jsonl`): 128 applied-science formula tasks** (physics, chemistry, finance, statistics, signal processing, geometry, biology), never trained on; all 128 pass every gate on 4 backends with their reference code. Max code-token overlap with any training function: 0.46 against the v2 training rows at the time (0.57 against v3 under the current `scripts/overlap_check.py` metric; no near-copies). Graded with `scripts/heldout_eval.py` (5 gates x 4 backends vs each task's reference; Gate 3 now flags any non-finite gradient where the verified reference's gradient is finite, so unguarded sqrt/log at a boundary is caught).
- **Kaggle task files:** `data/tasks_r1_all.jsonl` (181 = 53 Keras ops + 128 held-out) for the trained run; `data/tasks_heldout.jsonl` for the base model on held-out; `data/tasks_cutoff_base.jsonl` (21) for the optional 4,096-token robustness check. `kaggle_generate.ipynb` lists the settings.
- **Patches (`patches/`):** `scripts/make_patches.py` turns passing answers into idiomatic, ruff-clean Keras patches (helper placement, routing, imports, `BACKEND_AGNOSTIC_OPS` test parameterization) verified on 4 backends with the flag default and forced. Included: `sinc` 26/26, `rsqrt` 22/22 (stand-ins written by Claude), and the **`squareplus` bug fix** 24/24 (before: 5/13 with the agnostic path forced). Torch-only nn tests not run (no torch here).
- **Results explorer (`explorer/`):** one self-contained HTML (`index.html`, base; `demo_two_models.html` layout demo). Rebuild with `explorer/build_explorer.py --model NAME:RESULTS:COMPLETIONS ...`.
- **KerasOps Verifier Space (`space/`):** Gradio app for CPU: paste a helper, run Gate 1 + Keras tests on numpy/jax with the agnostic path forced; unsafe code blocked. Self-test 5/5 (10-16 s per check).
- **Release kit (`release/`):** `push_to_hub.py` (adapter / merged / dataset repo with data + code + results), `push_to_kaggle.py` (Kaggle Model + Dataset), `merge_adapter.py`; `kaggle_reproduce.ipynb` (one-click judge reproduction); `scripts/summarize_results.py` (results table incl. clean queue and held-out).
- **Visualize:** `data/visualize_v4.csv` (v4 = run 3 data, a superset of v3 = run 2a data; built by `scripts/make_visualize_v4.py`, adds a `data_version` and a `repair_family` facet). Earlier: `data/visualize_v2.csv` = v2 training rows + family/feature columns (source, kind, family, repair bug, lines, double-where, dtype/axis/data_format args). Thinnest families: array creation 84 rows, integer arithmetic 75.
- **adaption_run.py --model** (e.g. Qwen/Qwen3.5-9B) with separate state files.
- **Run-2 training batch (NumPy-API-shaped tasks): not produced.** The agent was stopped by Anthropic safeguards twice (false positive per the error text). Options: rerun in a new session / other model, or Gemini writes it; Claude verifies either way.
- Repo skeleton: `REPO_README.md`, `LICENSE` (Apache 2.0), `.gitignore`.

## v1.5
- **53-task baseline** (`runs/baseline_v2_summary.json`): clean queue **0/32** (headline), all queue 0/36, recent-gold 1/17, all 1/53. Causes over 53: 21 cut off while rambling, 16 invented API paths, 13 forbidden imports, 2 wrong logic.
- **Exposed eval ops (rule):** an eval op is exposed if some training function implements the same core formula up to a constant or comparison. Exposed: `logaddexp`, `logaddexp2` (8 training functions use the stable max + log1p(exp(-|x|)) identity), `arctanh` (affine `logit`), `tri` (eye/band mask construction). Graded and reported, not in the headline. Partial (kept in the headline, disclosed): `logsumexp`, `tril`, `triu`. Training data unchanged (Gemini's audit + Claude's wider scan).
- **Headline = clean queue, 32 ops.** Also reported: all 36 queue ops, recent-gold 17, Adaption win rate.
- Notebook: adapter cell accepts `ADAPTER_ARCHIVE = 'auto'` (finds a tar, tar.zst or Kaggle-unpacked adapter under /kaggle/input).
- Gemini's cards (MODEL_CARD, DATASET_CARD, KAGGLE_MODEL_DESCRIPTION, RESULTS_TABLE_TEMPLATE) included; need the exposed-op headline update.

## v1.4
- **Run 1 (Adaption):** `da0f12cb-b9f5-4d6d-9d61-7b368e87760a`, Qwen/Qwen3.5-4B, SFT LoRA, chat format, loss on answers only, augmentation 0, reasoning off, 3 rounds, target win rate 0.7, on the v2 dataset (`data/adaption_sft_v2.csv`, 1,494 rows). Launched with `scripts/adaption_run.py` (raw datasets must be mapped as `original_prompt` / `original_completion`).
- **Run 1 result:** 3/3 rounds, best Adaption win rate 0.6241 (target 0.7). Best hyperparameters chosen by AutoScientist: LoRA r=32, alpha=64, dropout 0.05 on q/k/v/o/gate/up/down projections, 3 epochs, lr 5e-5 cosine (min ratio 0.1), batch 8, warmup 0.05, weight decay 0.01, loss on answers only. Record: `runs/run1_adaption_result.json`. Adapter archive 161 MB.
- **Adapter path tested:** `scripts/test_adapter_path.py` builds a tiny random Qwen3.5, trains-shape a LoRA on the VLM wrapper (as Adaption does), runs the key fix, loads it exactly as `generate.py` does, and checks the logits change. `generate.py` now also fails if any non-zero `lora_B` tensor in the adapter file did not load (a partial key mismatch used to pass silently).

- **v2 dataset:** v1 + Gemini batch 2 (144/145 tasks verified on 4 backends; 10 near-duplicates of eval ops excluded, reasons in `synth_build.NEAR_DUPLICATE_EXCLUDE`). 1,494 rows: 984 from scratch, 510 repair (34%), 510 distinct functions, template share 26%.
- **Eval v2 (`data/tasks_eval_v2.jsonl`): 53 tasks = 17 recent-gold + 36 queue** (18 new queue ops in `data/tasks_eval_new.jsonl`: logaddexp, meshgrid, trunc, tensordot, triu, unravel_index, count_nonzero, cross, digitize, arcsinh, arctanh, arccosh, erfc, pinv, lstsq, rgb_to_hsv, hsv_to_rgb, gaussian_blur). Chosen as composable ops with tests and no near-duplicate in the v2 training data (norm, heaviside, bartlett and others excluded for that reason; pad_images/crop_images excluded because they are already composed in Keras). Checked: no v2 training row targets or defines any of them.
- **Import ablation (fairness):** removing the forbidden import lines from the 11 affected base answers rescues none (8 then fail on invented API paths, 3 on undefined names): `runs/baseline_import_ablation.json`.
- **Notebook:** `kaggle_generate.ipynb` replaces `kaggle_baseline.ipynb`: generation only, plus an adapter cell (unpacks tar or tar.zst, detects the module prefix from the model structure, fixes the copy; the original archive stays untouched for run-2 warm start).

## v1.3: baseline (Qwen/Qwen3.5-4B, greedy, thinking off, max 1,536 new tokens, same prompt as training)
Graded here on numpy, jax, mlx, openvino with the fixed grader (`runs/results_base_v2.jsonl`):
- **eval_queue: 0/18 pass@1** (headline split: no correct answer exists anywhere yet)
- eval_recent_gold: 1/17 (only `fabs`)
- Failure causes (`runs/baseline_failure_taxonomy.json`): 12 invented API paths (`backend.ops.reshape`, `backend.ops.mean`, `backend.floatx()` instead of `backend.ops.numpy.*` / `config.floatx()`); 11 forbidden imports (`from keras import dtypes` -> circular import); 9 rambling answers cut off at 1,536 tokens; 2 wrong logic.
- Decision: GO. 32 of 34 failures are Keras-internals knowledge or output discipline, which the training data targets directly. Real proof is the trained model's queue score.
- Grader fix in v1.3: the prompt promises names in scope (rule 6) that `math.py`, `image.py`, `nn.py` and `linalg.py` don't import (`image.py` lacks even `config`). The grader now adds the missing promised imports when splicing (`scope_shim` in splice notes); a correct `rsqrt` passes 12/12 on 4 backends. Baseline regraded with the fix: unchanged totals.
- Protocol note: both models get the same 1,536-token budget. A robustness re-run of the 9 cut-off tasks with a larger budget is optional.
- From now on Kaggle only generates; grading runs in Claude's workspace (4 backends).

## v1.2: training dataset (1,062 rows, ready to upload)
- `data/adaption_sft.csv`: `prompt`,`completion` only. Upload with `processing_mode="raw"` (no rewriting of code). `data/sft_full.jsonl`: same rows plus metadata (source, kind, op) for Visualize. `data/dataset_report.json`: counts.
- Built by `scripts/assemble_dataset.py --max-repairs-per-task 1 --max-template-share 0.4`: 696 from-scratch rows (36 gold + 330 decompose + 330 decompose-with-reference) + 366 repair rows (34%); template share 36%; 366 distinct target functions.
- Sources: gold 72 (36 + 36 repairs, Gemini-polished specs), Gemini catalogs 579 (193/197 tasks verified on numpy/jax/mlx/openvino; 5 near-duplicates of eval ops excluded: pearson_pair_axis~corrcoef, reverse_first/last_axis~flipud/fliplr, two log-sum-exp implementations~logsumexp), templates 381 (127/139 verified), seed 30.
- Leakage check: no eval op targeted or defined in any completion; no duplicate prompts.
- Every task is dropped unless it passes all gates on all 4 backends. 16 tasks fell to one OpenVINO quirk: native `keras.ops.max`/`min` ignore NaN (`max([1, nan, 3])` = 3.0 on OpenVINO, NaN on numpy/jax/mlx), a second real cross-backend difference.

## v1.1 fixes (from Gemini's review + follow-up checks)
1. `synth_build.py`: repair prompts no longer drop the `Returns:` description (24/24 rows were affected).
2. `synth_build.py`: `decompose_ref` prompts now carry a full reference-function block, same structure as eval prompts.
3. `gold_rows.py` (new): 36 gold rows get `<spec>` blocks (rule-generated, conservative; editable in `data/gold_specs.json`) plus 69 Gate-1-verified repair rows -> `data/sft_rows_gold.jsonl` (105 rows).
4. `generate.py`: sets `pad_token`, default `--batch-size 4`, retries one prompt at a time on CUDA OOM.
5. `keras_test_grader.py`: Gemini's reroute check found a real hole. 5 queue ops (`lcm`, `ldexp`, `logaddexp2`, `nan_to_num`, `rsqrt`) store the native op as `call_fn = backend.ops.<m>.<op>`, which was not rerouted (some tests would have hit the native op). 3 gold ops (`exp2`, `gcd`, `divide_no_nan`) bind `call_fn = _<op>` at import, which would have made every candidate fail at import. Both now use late-bound lambdas, and the grader reports `UNROUTED_REFERENCES` if any native reference is left.

## A known bug in merged Keras code, reproduced: `squareplus`
> **Update (Dec 10):** this bug was already reported upstream, in keras-team/keras#23702 (open since Sep 21, 2026), which names the `_squareplus` fallback's cast. We reproduced it independently; we did not discover it. PR #24163 (merged Nov 11) fixed the native backends but not the fallback.

With the agnostic path on, `keras.ops.squareplus(int32 [1,2,3])` returns int32 `[1,2,3]`; the native path returns float32 `[1.618, 2.414, 3.303]`. `_squareplus` casts the result back to `x.dtype`, and `test_squareplus` (dtype) is not parameterized with `BACKEND_AGNOSTIC_OPS`, so CI never runs the fallback on ints. Fix: promote with `dtypes.promote_to_float_dtype` like the numpy backend, and parameterize the dtype test. Needs an approved issue first (PR validation converts PRs without one to draft).

## Changes to Gemini's scripts (see `gemini_diff/`)
1. **API paths (critical):** on keras master, `keras.src.backend` has no `convert_to_tensor`, `convert_to_numpy`, `standardize_dtype` or `floatx`. They are `backend.ops.convert_to_tensor`, `backend.ops.convert_to_numpy`, `keras.src.backend.common.standardize_dtype` and `config.floatx()`. Unfixed, Gates 2 and 4 error on every candidate, and the `_sinc` example taught a broken API.
2. **Gate 1 `.shape`:** rejected 12 of 53 merged helpers. Now `len(x.shape)` and f-strings pass, and `x.shape[i]` / `tuple(x.shape)` are warnings (merged argpartition, cov and nanquantile use them). Result: 52/53 merged helpers pass; the remaining one (`layer_normalization`, 2025) really assigns a bare `x.shape`.
3. **Gate 1 public API:** `from keras import ops` plus `ops.sin(...)` was not caught; now flagged.
4. **Gates 3/4 per-op rules:** new optional `native_fn`. The dtype must match the native op (fmax, fmin and fmod keep ints), and NaN gradients are flagged only where the native gradient is finite (cbrt and fmod are undefined at 0). Without this, 5 of 14 merged elementwise ops failed; with it 13/14, and the 14th is the real squareplus bug.
5. **Prompt rules:** `backend.ops.convert_to_tensor`; `promote_to_float_dtype` / `result_type`; the `.shape` nuance; names in scope (`python_math`, `canonicalize_axis`, ...); optional numpy-backend reference section (`OpExample.reference_impl`).

## Adaption facts that change the plan
- DPO on Adaption needs at least 12,000 rows, whatever the model (supported-models page), so round 2 is a warm-start SFT with repair rows unless we can generate 12k+ verified pairs.
- Upload in `processing_mode="raw"`; minimum 1,000 SFT rows for Qwen3.5-4B.

## Run the baseline (Kaggle)
1. Upload `kops_day1.zip` as a Kaggle dataset; new notebook from `kaggle_baseline.ipynb`; GPU on, internet on.
2. Run all cells. Download `runs_base.zip` and send it back. Claude can grade on all 4 backends here.
