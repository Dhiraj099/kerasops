---
license: apache-2.0
base_model: Qwen/Qwen3.6-27B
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
datasets:
- Bond789/kerasops-backend-agnostic-ops
language:
- en
---
# KerasOps 27B tier: a LoRA for Qwen3.6-27B that writes Keras 3 backend-agnostic fallbacks

A separate, larger tier of [KerasOps](https://huggingface.co/Bond789/kerasops-qwen3.5-4b-lora), pre-registered before
launch ([`PHASE2B_SCALING_PROTOCOL.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/PHASE2B_SCALING_PROTOCOL.md)).
The selected 4B model (run 3) and its pre-registered headline are unchanged; this tier selects nothing.

**Task:** given a Keras op's signature and docstring, write `_<op>()`, a fallback built only from other Keras ops,
so the op works on every backend. It is graded by Keras's own tests on numpy, jax, mlx and openvino.

## Results (greedy, one answer per task; `runs/phase2b_report.md`)

| | Base Qwen3.6-27B (as asked) | Base 27B, paths fixed afterwards *(post hoc control)* | **This adapter** |
|---|---:|---:|---:|
| 53 real Keras ops, every Keras test on 4 backends | 3 | 17 | **18** (16 genuine) |
| ... clean queue (32 ops with no upstream fallback) | 1 | 11 | **10** |
| ... also accepted by our test-blind verifier | 3 | 16 | **15** |
| Held-out v2 (103 synthetic ops, our 5 checks on 4 backends) | 17 | 43 | **98** |
| Held-out v1 (128 synthetic ops) | 21 | 60 | **111** |
| 9 ops Keras merged after our Dec 7 freeze (strict / genuine) | 0 / 0 | 3 / 3 | 5 / 2 |

- **Against its base (the pre-registered comparison):** 3 → 18 on the 53 ops (+16/−1, exact McNemar p = 0.0003),
  clean queue 1 → 10 (p = 0.012), held-out v2 17 → 98.
- **What the gain on real ops is:** the base model, with only its invented function paths rewritten to Keras's real
  ones after the fact, passes 17. This adapter vs that control: +9/−8, p = 1. On real Keras ops, fine-tuning taught
  the 27B Keras's layout and contract:
  - invented paths fell from 28 to 5;
  - rambling, cut-off answers fell from 14 to 1.

  It did not teach it more of what the ops compute: 29 of its 35 failures are wrong logic. On the synthetic
  held-out tasks it added much more than paths: 43 → 98.
- **Against the selected 4B model** (descriptive, different base models): 18 vs 10 of the 53 ops, and 15 vs 6
  that are also accepted by the verifier (p = 0.012).
- **The fresh ops:** 5 of 9 pass Keras's tests, but 3 of those only call the native op, so 2 are genuine. That is
  no clear gain over the paths-fixed base.

## Training
- **Run:** AutoScientist run `12d2388c`, 3 of 3 rounds.
- **Data:** our 4,216 execution-verified rows (run 4-AD's training set) plus 5,784 platform general-diversity rows,
  which hold no Keras fallbacks. That reaches the 10,000-row floor Adaption sets for this model. Domain augmentation
  rows were kept at 0, because they would be unverified Keras code.
- **Best round:** LoRA rank 32, alpha 64, dropout 0.05 on the q/k/v/o/gate/up/down projections, 3 epochs, learning
  rate 1.5e-4.
- **Win rate:** AutoScientist's best was 0.43, the lowest of our 6 runs, although this model scores best on real
  ops. Its evaluation rows include the general rows.

**Deviations, all disclosed in [`PHASE2B_LOG.md`](https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops/blob/main/PHASE2B_LOG.md):**
- the batch size was raised from 8 to 16 for time, decided from timing alone;
- the base and fine-tuned models were generated on two A100 80GB machines (PCIe and SXM) with the same software;
- the grading was interrupted once and resumed.

## Use
Same prompts and decoding as the 4B model: chat template, thinking off, greedy, 1,536 new tokens, bf16, one 80 GB GPU.
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.6-27B", dtype="bfloat16", device_map="auto")
model = PeftModel.from_pretrained(base, "Bond789/kerasops-qwen3.6-27b-lora")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-27B")
```
The adapter keys were renamed for the text-only `Qwen/Qwen3.6-27B` checkpoint (`scripts/fix_adaption_qwen_adapter.py`,
exactly as used for the evaluation).

**Check an answer before you use it.** Keras's tests missed real bugs in our 4B models' answers, so we also run a
test-blind verifier.

Part of KerasOps by Dhiraj for the Adaption Adaptive Intelligence Challenge. Authorship and AI-tool use are described
on the [main model card](https://huggingface.co/Bond789/kerasops-qwen3.5-4b-lora).
