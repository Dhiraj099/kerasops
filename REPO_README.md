# KerasOps: a small model that writes Keras backend-agnostic ops

Keras 3 runs one model on many backends (JAX, PyTorch, TensorFlow, NumPy, MLX, OpenVINO, Paddle, ...).
The Keras team is cutting the number of ops a new backend must implement by giving "secondary" ops a
**backend-agnostic fallback**: a private `_<op>()` helper written only with other ops
([keras-team/keras#24167](https://github.com/keras-team/keras/issues/24167)). KerasOps is a Qwen3.5-4B LoRA,
trained with Adaption's AutoScientist, that writes those helpers in the house style, graded by
**Keras's own test suite on 4 backends**.

## Results
<!-- RESULTS_TABLE -->
_Filled from `runs/results_table.md` after grading run 1._

Headline: **clean queue** = 32 Keras ops with no merged backend-agnostic helper at keras@5c5480d
(2026-12-07) and no near-duplicate in the training data (`logsumexp`, `tril` and `triu` share part of a
technique with training functions and are kept in the headline with that note; `logaddexp`, `logaddexp2`,
`arctanh` and `tri` are reported but excluded as exposed). Pass = Gate-1 contract lint + every collected
Keras test for the op passes on numpy, jax, mlx and openvino with the agnostic path forced on.

## Use the model
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-4B", torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, "YOUR_USER/kerasops-qwen3.5-4b-lora")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
import json
prompt = json.loads(open("data/tasks_eval_v2.jsonl").readline())["prompt"]  # any task's prompt
```
Prompts follow `scripts/dataset_schema_and_dpo.build_prompt`; chat template with thinking off; greedy; 1,536 new tokens.

## Reproduce
| Step | How |
|---|---|
| Rebuild data | `scripts/mine_gold.py`, `scripts/build_tasks.py`, `scripts/synth_build.py --catalog <catalog>`, `scripts/gold_rows.py`, `scripts/assemble_dataset.py` |
| Train | `scripts/adaption_run.py prepare/launch/wait` (raw mode, SFT, LoRA, augmentation 0, reasoning off) |
| Generate | `kaggle_generate.ipynb` (Kaggle GPU) |
| Grade | `scripts/keras_test_grader.py grade` (Keras tests, 4 backends) and `scripts/heldout_eval.py grade` (held-out synthetic tasks) |
| Summarize | `scripts/summarize_results.py` |
| One click | `kaggle_reproduce.ipynb` |

## Repository map
| Path | Contents |
|---|---|
| `data/` | training sets (`adaption_sft_v2.csv`, `sft_full_v2.jsonl`), eval tasks (`tasks_eval_v2.jsonl`, `tasks_heldout.jsonl`), mined Keras gold helpers |
| `scripts/` | verification gates, grader, data builders, task catalogs, Adaption launcher |
| `runs/` | completions, graded results, baseline analyses, results tables |
| `patches/` | Keras patches built by `scripts/make_patches.py` and verified on 4 backends: the `squareplus` bug fix, plus `sinc`/`rsqrt` stand-ins written by Claude to validate the tool (regenerated from passing model answers after grading) |
| `explorer/` | interactive results explorer (single HTML file) |
| `space/` | KerasOps Verifier (Hugging Face Space, CPU) |
| `release/` | Hugging Face / Kaggle upload and LoRA-merge scripts |

## Findings in Keras along the way
- `keras.ops.squareplus`: with the backend-agnostic path on, integer inputs come back truncated to ints (native path returns floats); its dtype test does not cover the fallback. Repro: `scripts/repro_squareplus.py`.
- OpenVINO backend: native `keras.ops.max` / `min` ignore NaN (`max([1, nan, 3]) = 3.0`; numpy, jax and mlx return NaN).

## License
Apache 2.0 (see `LICENSE`). Built for the Adaption "Adaptive Intelligence Challenge".
