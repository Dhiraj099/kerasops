# Post-hoc plan 2 (written 2026-12-15, before either check below is run)

Two descriptive checks, prompted by a cold review of the release. Neither changes the selected model, the released
weights or any pre-registered number. Both use the same mechanical function-path rewrite as the large-model
reference's post-hoc check (`scripts/reference_path_fix.py`: `backend.ops.<name>` becomes `backend.ops.<sub>.<name>`
only when `<name>` is missing at the top level and exists in exactly one submodule; nothing else changes). Both
results are reported whatever they show.

## 1. The base model with its function paths fixed
- **Question:** how much of the base-to-run-3 gain is Keras's function layout?
- **Inputs:** base Qwen3.5-4B's recorded greedy answers (`runs/completions_base.jsonl` +
  `runs/completions_base_new.jsonl` for the 53 Keras ops; `runs/completions_base4b_hv2.jsonl` for held-out v2).
- **Grading:** as for the reference (`scripts/grade_reference_pathfix.sh`, with `--fail-fast`): strict and genuine on
  the 53 ops, our 5 checks on held-out v2, and the frozen verifier.
- **Reported:** a row "base Qwen3.5-4B, function paths fixed afterwards (post hoc)" in `docs/KERASOPS_BENCH.md`,
  `docs/NUMBERS.md` and `REFERENCE_RESULT.md`, with exact McNemar tests against run 3.
- **Known limit:** 21 of the base model's 53 answers never close their code block (most run into the 1,536-token
  limit every model gets), and a path fix cannot repair those.

## 2. Adaptive Data's rejected rewrites with their function paths fixed
- **Question:** 148 of the 174 rejected Adaptive Data rewrites failed only on a nonexistent `backend.ops` path
  (`ADAPTIVE_DATA_STUDY.md`). How many pass the same 4-backend verification once the paths are fixed?
- **Inputs:** `data/adaptive_pilot_831aaf21.jsonl`, rewriting only the `enhanced_completion` field.
- **Checking:** `scripts/verify_adapted.py`, unchanged, on numpy, jax, mlx and openvino.
- **Reported:** the yield before and after in `ADAPTIVE_DATA_STUDY.md` and the cards, as product feedback (a
  one-line layout fix applied to Adaptive Data's output) and as a measured route to using its rewrites. No model is
  trained on them for this release.

## Run note (added after running, Dec 15)
The first run (`scripts/grade_posthoc_plan2.sh`) stopped during the verifier step of part 1, after the strict
results were written. The remaining commands (the verifier step, then part 2) were re-run unchanged; their output
is in `runs/posthoc_plan2_main.log`. Results: `REFERENCE_RESULT.md`, `docs/NUMBERS.md`, `docs/KERASOPS_BENCH.md` (part
1) and `ADAPTIVE_DATA_STUDY.md` (part 2; `scripts/adaptive_pathfix_release.py` prints its table).
