# Selection protocol, addendum 3: Adaptive Data ablation run (`run 3-AD`)

Status: thresholds and design fixed (this commit) **before** any adapted row was inspected, and before
any run 3 Keras-op result was read. The go/no-go decision below is applied mechanically to the
300-row pilot. Whether the run then goes ahead is recorded in a later commit, with the pilot numbers.

## 1. What this amends
- **It amends Addendum 2 §1 ("No run 4").** It adds one measurement-only ablation run, `run 3-AD`.
- **Why:** the challenge FAQ asks that training data be prepared with Adaptive Data. Runs 1-3 trained on
  raw-mode uploads, which keep every row exactly the verified code.
- **Not a reaction to run 3's results.** This addendum is committed before run 3's Keras-op results
  were read. When it was written:
  - run 3's Keras grading had output 1 of 53 rows (`corrcoef`, failed);
  - the verifier's summary line for run 3's greedy answers had been printed (10/53 verified,
    5 native passthrough);
  - nothing else had been seen.
- **`run 3-AD` is never a selection candidate.** Run 3 remains the pre-registered primary model whatever
  happens. If `run 3-AD` scores higher, it is released alongside run 3 as a separately labelled
  Adaptive Data ablation adapter.

## 2. Data for `run 3-AD`
- **Input:** a new upload of `data/adaption_sft_v4.csv` (2,298 rows; dataset `831aaf21…`), processed
  by Adaptive Data `adapt`. Settings:
  - recipes: prompt rephrase and deduplication on, reasoning traces off;
  - completion length: concise;
  - a blueprint asking it to keep code behaviour and the Keras contract.
- **Dedup stays on.** The `2,298 → N` row count is reported as part of what Adaptive Data did, with
  family/kind/repair-family counts before and after.
- **Each adapted row is checked against the original row it came from:**
  1. **Prompt integrity (automated).** The rephrased prompt must keep:
     - the helper name `_<op>` with the exact parameter names and defaults of the original signature;
     - the target module path;
     - the `Returns:` / behaviour contract text;
     - the NumPy reference block, on rows that had one;
     - the wrong code and the verifier report, on repair rows;
     - the hard-rules list (guard, `backend.ops.*` only, no backend imports);
     - the output-format instruction (`<spec>` block, then one python code block).
  2. **Completion.** If the code in the adapted completion is unchanged from the original (after
     whitespace normalisation), the row passes. If it changed, it must pass Gate 1 plus Gates 2-5 on
     numpy, jax, mlx and openvino against the original task's verified reference (`synth_build.py`).
     Rows with no catalog reference (the 72 real Keras gold rows) pass only if their code is unchanged.
  3. **Format.** The completion must be a `<spec>` block followed by exactly one python code block,
     with no top-level imports.
- **A row failing any check is replaced by its original verified v4 row** (fallback). The rate is
  reported for each check.

## 3. Go / no-go on the 300-row pilot (fixed before inspection)
- **Rule (b), adapted completions:** used if at least 70% of the pilot rows whose code changed pass
  check 2.
- **Rule (a), completions locked:** otherwise, completions are locked to the original verified code
  and only rephrased prompts are used.
- **Stop at study-only (no `run 3-AD`)** if either holds:
  - more than 30% of pilot rows fail checks 1 or 3;
  - in a manual semantic spot-check of 20 passing rows, chosen by a fixed seed
    (`random.Random(3).sample`), more than 2 subtly corrupt the maths, an edge-case constraint or the
    return contract.

## 4. Training and evaluation
- **Training:** a fresh LoRA on `Qwen/Qwen3.5-4B`, AutoScientist, the same settings as run 3.
- **Evaluation, the same as run 3:**
  - held-out v2 (103) and held-out v1 (128, diagnostic);
  - the 53 Keras ops: strict, TF-free and genuine;
  - Adaption's quality grade before and after;
  - the pipeline yield table: % deduplicated, % prompt-integrity pass, % completions modified,
    % modified completions verified, % fallback.
- **`verified@8` is not run on `run 3-AD`**; Addendum 2 §5 scopes it to the selected model and base 4B.
- **Every result is reported, whatever it shows.**
