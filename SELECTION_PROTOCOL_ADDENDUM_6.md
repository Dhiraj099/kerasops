# Selection protocol, addendum 6: Adaptive Data with Keras's function layout (`run 4-AD`)

Status: written and committed on 2026-12-15 (about 20:00 IST) **before** any Adaptive Data call for this run,
before any training, and published with the release before either runs. Nothing below changes after the
first Adaptive Data call; deviations are recorded in a later commit, with the reason.

## 1. Why
- **The pilot** (Addendum 3, `ADAPTIVE_DATA_STUDY.md`): Adaptive Data's code rewrites verified on 4 backends
  38% of the time as written (107 of 281). Post hoc, with only Keras's private function paths fixed, 82% verify
  (231 of 281; `POSTHOC_PLAN_2.md`). 40% of pilot rows also failed our prompt-integrity checks, because the
  rephrased prompts dropped required content, and the gate stopped the pilot at study-only.
- **The challenge FAQ asks for training data prepared with Adaptive Data.** Runs 1-3 trained on raw uploads.
- **Hypotheses**, stated before the run:
  1. a blueprint that states Keras's function layout raises the share of changed-code rewrites that verify as
     written well above the pilot's 38%;
  2. adding the execution-verified rewrites to run 3's training data changes held-out v2 and real-op results.
     No direction is assumed, and a null or negative result is reported the same way.

## 2. Selection is unchanged
- **Run 3 stays the selected, released primary model whatever `run 4-AD` shows.** `run 4-AD` is never a
  selection candidate (Selection protocol rule 3: the Keras-op splits are never used for selection).
- If it completes, its adapter is released as a separately labelled Adaptive Data ablation
  (`Bond789/kerasops-qwen3.5-4b-4ad-lora`), and every result below is reported.

## 3. Data
- **Input:** a fresh upload of `data/adaption_sft_v4.csv` (run 3's 2,298 rows) in adapt mode, by
  `scripts/adaptive_data_4ad.py` (Dhiraj runs it; it needs the Adaption API key).
- **Adaptive Data `adapt` on all rows.** Settings differ from the pilot in exactly three ways:
  1. **prompt rephrase off:** training keeps the original prompts (below), so this removes the pilot's
     prompt-integrity failures as a confound;
  2. **deduplication off:** one adapted row per original row;
  3. **blueprint v2:** the pilot's blueprint plus Keras's function layout (the exact text is `BLUEPRINT` in
     `scripts/adaptive_data_4ad.py`).

  Unchanged from the pilot: reasoning traces off, completion length "concise".
- **Each adapted row is checked by `scripts/verify_adapted.py`, unchanged:**
  - check 2 (completion code): unchanged code passes; changed code must pass Gate 1 and Gates 2-5 on numpy,
    jax, mlx and openvino against the original task's verified reference; rows with no catalog reference (the
    real Keras gold rows) pass only if their code is unchanged;
  - check 3 (format): a `<spec>` block, then exactly one python block, with no top-level imports;
  - check 1 (prompt integrity) is computed and reported but not used, because training rows keep the original
    prompt.
- **No path fix or other edit is applied to Adaptive Data's output.**
- **Training set:** all 2,298 v4 rows unchanged, plus one extra row for each adapted row whose completion
  differs from the original and passes checks 2 and 3. The extra row is the original prompt with Adaptive
  Data's completion. `scripts/build_4ad_data.py` builds it and prints the counts.
- **Go / no-go (mechanical):** train only if at least 200 extra rows pass. Otherwise stop and report the yield.
- **Yield reported against the pilot:** the share of changed-code rows that verify as written (pilot: 38%), by
  row kind (repair, decompose, decompose_ref), and the count of extra rows.

## 4. Training
- AutoScientist on `Qwen/Qwen3.5-4B` with run 3's launch settings (`runs/run3_adaption_result.json`):
  SFT, chat format, loss on the answer only, LoRA, augmentation 0, reasoning off, `max_iterations=3`,
  `target_win_rate=0.7`, on a raw-mode upload of the training set (`scripts/adaption_run.py`).
- The run id, settings, rounds and win rate are recorded in `runs/run4ad_adaption_result.json`. Win rates are on
  each run's own split, so they are not compared across runs.

## 5. Evaluation (identical to run 3)
- Greedy decoding with the chat template, thinking off, 1,536 new tokens, on a Kaggle T4.
- **Held-out v2** (103 synthetic ops): our 5 checks on 4 backends.
- **The 53 Keras ops:** strict (Keras's tests on numpy, jax, mlx and openvino plus the 3 TF-referenced image
  tests), genuine (not a native passthrough), and the frozen verifier.
- **Paired exact McNemar tests against run 3** on held-out v2, all 53 ops strict and the clean queue. They are
  descriptive; nothing is selected on them.
- No verified@8 and no repair rounds for `run 4-AD`.

## 6. Timing
- If a step is not finished by 2026-12-17 18:00 IST, the cards report how far it got and nothing more.
