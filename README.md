# KerasOps: a small model that writes Keras 3 backend-agnostic op fallbacks, graded by Keras's own tests

**The problem.** Every new ML backend for Keras 3 (Apple MLX, Intel OpenVINO, new accelerators) has to
implement hundreds of ops by hand. The alternative is that each op gets a *backend-agnostic fallback*
built only from other Keras ops ([keras-team/keras#24167](https://github.com/keras-team/keras/issues/24167)).
Writing those fallbacks is exacting work: a private helper, a dispatch guard, dtype promotion, and
gradient-safe edge cases. Untuned `Qwen/Qwen3.5-4B` gets **0 of 32** open ops right.

**What we built.** A Qwen3.5-4B LoRA trained with Adaption AutoScientist on 2,298 rows. Every row was
executed and checked on 4 real backends: numpy, jax, mlx and openvino. Every result below comes from
splicing the model's answer into Keras and running **Keras's own test suite** on all 4 backends.

| | Held-out v2 (103 synthetic ops) | Clean Keras op queue (32): strict / genuine | All 53 Keras ops: strict / genuine |
|---|---:|---:|---:|
| Base Qwen3.5-4B | 8 (7.8%) | 0 / 0 | 1 / 1 |
| **Run 3 (selected), greedy pass@1** | **91 (88.3%)** | **5 / 5 (15.6%)** | **10 / 8** |
| Run 3 + verified@8 *(system result)* | – | [V8] | [V8] |
| Run 3 + verifier-guided repair@4 *(system result)* | – | [RP] | [RP] |

- **"Strict"** includes Keras's TF-referenced image tests.
- **"Genuine"** also requires that the fallback does its own computation and does not just call the native
  op. Keras's tests can't tell the difference (see the findings below).
- **System results** use our verifier, which never sees Keras's tests, to choose or repair the model's own
  attempts. They are shown separately and never used for model selection.
- **Run 3 was selected on held-out v2 by a rule pre-registered in git** before its Keras results existed.
  Runs 2a and 2b score a little higher on the real ops (12/53 strict), and we report that rather than
  switch (`SELECTION_RESULT_2.md`).

## What the work produced
- **5 zero-edit Keras patches** (`patches/`): `arccosh`, `cdist`, `rgb_to_grayscale`, `rsqrt`, `sinc`. Each
  is the model's own answer, ruff-clean, and passes every test for its op on all 4 backends.
- **A real bug in merged Keras code:** with the agnostic path on, `keras.ops.squareplus` returns integer inputs
  truncated to ints, while the native path returns floats. Its dtype test never runs the fallback. Our fix
  takes it from 5/13 tests to 24/24 (`patches/squareplus.patch`, `scripts/repro_squareplus.py`).
- **OpenVINO's `max`/`min` ignore NaN,** unlike the other backends.
- **A blind spot in test-based grading:** a "fallback" that just calls the native op passes all of Keras's
  tests, because every test backend has the native op. Our verifier catches it (`runs/passthrough_audit.md`).
- **A CI gap:** 3 image-op correctness tests are skipped in TensorFlow-free runs. We grade with them included.

## How Adaption was used
- **AutoScientist:** 4 controlled SFT LoRA runs (4B and 9B; data v2 → v3 → v4). AutoScientist chose all the
  hyperparameters (`runs/run*_adaption_result.json`).
- **Visualize:** 6 charts of the training data, each checked against the CSV (`visualize/`).
- **Adaptive Data:** a pre-registered 300-row pilot. Adaption's grade for the data rose from D to A, and 107
  of the rewrites pass our 4-backend verifier (38%). Our pre-committed gate stopped training on it.
  Findings and released rows: `ADAPTIVE_DATA_STUDY.md`.

**Splits.**
- **Clean queue:** 32 Keras ops with no merged backend-agnostic helper at keras@5c5480d and no near-duplicate
  in the training data. `logsumexp`, `tril` and `triu` share part of a technique with training functions and
  are kept, with that note.
- **Exposed:** `logaddexp`, `logaddexp2`, `arctanh` and `tri`, reported separately.
- **Recent gold:** 17 ops whose helpers were merged after the training cut-off.
- **Held-out v2:** 103 synthetic ops written and frozen before the run 3 data was built, graded by 5 gates on
  4 backends.

## Links
- Model (LoRA adapter): https://huggingface.co/Bond789/kerasops-qwen3.5-4b-lora · Kaggle: [KAGGLE_MODEL_URL]
- Dataset, code, all results: https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops
- Verifier Space (paste a helper, get Keras's verdict): [SPACE_URL]
- One-click reproduction on Kaggle: `kaggle_reproduce.ipynb` · Results explorer: `explorer/index.html`

## Reproduce
See the **Reproduce** section of `MODEL_CARD.md`. In short:
1. Generate with `scripts/generate.py` (Kaggle T4).
2. Grade with `scripts/keras_test_grader.py` and `scripts/heldout_eval.py`.
3. Count with `scripts/strict_merge.py` and `scripts/passthrough_audit.py`.

## Use the model
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-4B", torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, "Bond789/kerasops-qwen3.5-4b-lora")   # key-fixed run 3 adapter
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
import json
prompt = json.loads(open("data/tasks_eval_v2.jsonl").readline())["prompt"]  # any task's prompt
```
- **Prompts** follow `scripts/dataset_schema_and_dpo.build_prompt`.
- **Decoding:** chat template with thinking off; greedy; 1,536 new tokens.

## Repository map
| Path | Contents |
|---|---|
| `data/` | training data v2-v4 (`adaption_sft_v4.csv`, `sft_full_v4.jsonl`), eval tasks (`tasks_eval_v2.jsonl`, `tasks_heldout.jsonl`, `tasks_heldout_v2.jsonl`), mined Keras gold helpers, Adaptive Data pilot rows |
| `scripts/` | verification gates, Keras-test grader, verified@8 verifier, repair loop, data builders, task catalogs, Adaption launchers |
| `runs/` | every completion and graded result, audits, run records |
| `patches/` | run 3's verified Keras patches and the `squareplus` fix (`patches/INDEX.md`) |
| `visualize/` | Adaption Visualize charts (each checked) |
| `explorer/` | interactive results explorer (single HTML file) |
| `space/` | KerasOps Verifier (Hugging Face Space, CPU) |
| `kaggle_*.ipynb` | generation, release, verified@8, repair and one-click reproduction notebooks |
| `release/` | Hugging Face / Kaggle upload scripts |

## Integrity
- **Every selection rule is committed before the results it governs:**
  `SELECTION_PROTOCOL.md`, then addenda 2, 3 and 4, with the outcomes recorded in `SELECTION_RESULT.md` and
  `SELECTION_RESULT_2.md`.
- **Negative results are reported:** run 3 trailing on Keras ops; the withdrawn `cross` patch; the
  Adaptive Data gate.
- **Full history:** `docs/RESEARCH_LOG.md`, `RUN_COMPARISON.md`.

**Authorship and tools.** [AUTHORSHIP]

Pinned: keras@5c5480d (2026-12-07), keras-mlx@ccf75b0, keras-openvino@89acd6a. License: Apache-2.0.
