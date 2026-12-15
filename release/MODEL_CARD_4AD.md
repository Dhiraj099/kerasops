---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: peft
pipeline_tag: text-generation
tags:
- keras-3
- backend-agnostic
- code-generation
- lora
- sft
- adaption
- autoscientist
- adaptive-data
- ablation
datasets:
- Bond789/kerasops-backend-agnostic-ops
language:
- en
---
# KerasOps run 4-AD: the Adaptive Data ablation (not the released model)

**Use [`Bond789/kerasops-qwen3.5-4b-lora`](https://huggingface.co/Bond789/kerasops-qwen3.5-4b-lora) (run 3) for
KerasOps.** This adapter is the pre-registered Adaptive Data ablation
([`SELECTION_PROTOCOL_ADDENDUM_6.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/SELECTION_PROTOCOL_ADDENDUM_6.md)),
released as that protocol committed us to.

**What changed from run 3:** only the training data. Adaption's Adaptive Data rewrote the completions of run 3's
2,298 training rows, with a blueprint that states Keras's function layout and prompts left untouched. 1,778 of the
2,095 rewrites that changed code (85%) passed our 4-backend execution check as written; in the earlier pilot, 38%
did. Run 4-AD trained with AutoScientist, on run 3's settings, on the 2,298 original rows plus the 1,918 rewrites
that passed (`data/adaption_sft_4ad.csv`).

**Result: indistinguishable from run 3.** Graded exactly like run 3; paired exact McNemar tests against it:

| | Run 3 | Run 4-AD | Run 3 only / 4-AD only |
|---|---:|---:|---|
| Held-out v2 (103 synthetic ops, our 5 checks on 4 backends) | 91 | 92 | 6 / 7, p = 1 |
| All 53 Keras ops, every Keras test on numpy, jax, mlx and openvino | 10 | 9 | 3 / 2, p = 1 |
| ... genuine (not a native passthrough) | 8 | 8 | 1 / 1, p = 1 |
| ... also passing our test-blind verifier | 6 | 7 | 2 / 3, p = 1 |
| Clean queue (32), strict | 5 | 5 | 1 / 1, p = 1 |

The ops differ: run 4-AD's `arccosh` uses the natural log and our verifier accepts it (run 3's used log2), and its
`rgb_to_grayscale` is accepted too; it loses `cdist`. Full study: [`ADAPTIVE_DATA_STUDY.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/ADAPTIVE_DATA_STUDY.md).

**Training:** AutoScientist run `ab239356`, 2 of 3 rounds; LoRA rank 64, alpha 128, dropout 0.05, all linear
projections, 3 epochs, learning rate 1.5e-4 (`runs/run4ad_adaption_result.json`). Win rates are measured on each
run's own split, so they are not compared across runs.

**Use:** the same prompts and decoding as run 3 (chat template, thinking off, greedy, 1,536 new tokens):
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-4B", torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, "Bond789/kerasops-qwen3.5-4b-4ad-lora")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
```

Part of KerasOps by Dhiraj for the Adaption Adaptive Intelligence Challenge; authorship and AI-tool use are
described on the [main model card](https://huggingface.co/Bond789/kerasops-qwen3.5-4b-lora).
