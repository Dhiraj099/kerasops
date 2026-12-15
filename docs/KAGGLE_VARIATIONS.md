# Kaggle Model fields: what to paste where

For `https://www.kaggle.com/models/dhirajmatam/kerasops-qwen3.5-4b`. Copy everything **between** the
`----- start` and `----- end` lines, including the lines with three backticks.

---

## Subtitle

----- start
Writes Keras 3 backend-agnostic op fallbacks, graded by Keras's own tests on 4 backends
----- end

---

## Variation `lora`: About Variation

----- start
**LoRA adapter (run 3)** for `Qwen/Qwen3.5-4B`, trained with Adaption AutoScientist.

- LoRA r 32, alpha 64, on the attention and MLP projections; keys already remapped for PEFT.
- AutoScientist run `ac601297-09c4-4d1e-a620-27028f0a2935`.
- Every result on this page was measured with this adapter.
- Same files as [Bond789/kerasops-qwen3.5-4b-lora](https://huggingface.co/Bond789/kerasops-qwen3.5-4b-lora) on Hugging Face.
----- end

## Variation `lora`: Example Use

----- start
Attach this variation to a notebook (GPU T4, Internet on). It writes the backend-agnostic fallback for `keras.ops.sinc`,
using the task's prompt from the KerasOps dataset.

```python
import json, torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-4B", torch_dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(base, "${PATH}").eval()

# One real task from the KerasOps dataset
tasks = hf_hub_download("Bond789/kerasops-backend-agnostic-ops", "data/tasks_eval_v2.jsonl", repo_type="dataset")
task = next(t for t in map(json.loads, open(tasks)) if t["task_id"] == "queue:sinc")

prompt = tok.apply_chat_template([{"role": "user", "content": task["prompt"]}],
                                 tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=1536, do_sample=False)
print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```
----- end

---

## Variation `merged`: About Variation

----- start
**Merged full weights:** the run 3 adapter merged into `Qwen/Qwen3.5-4B` (merged in float32, saved in bfloat16).
Loads with plain `transformers`, no PEFT needed.

- Checked against the adapter on run 3's 284 recorded answers: the same top prediction at 99.96% of 74,794
  positions, and a fresh greedy answer identical to the recorded one.
- Same files as [Bond789/kerasops-qwen3.5-4b](https://huggingface.co/Bond789/kerasops-qwen3.5-4b) on Hugging Face.
----- end

## Variation `merged`: Example Use

----- start
Attach this variation to a notebook (GPU T4, Internet on). It writes the backend-agnostic fallback for `keras.ops.sinc`,
using the task's prompt from the KerasOps dataset.

```python
import json, torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("${PATH}")
model = AutoModelForCausalLM.from_pretrained("${PATH}", torch_dtype=torch.float16, device_map="auto").eval()

# One real task from the KerasOps dataset
tasks = hf_hub_download("Bond789/kerasops-backend-agnostic-ops", "data/tasks_eval_v2.jsonl", repo_type="dataset")
task = next(t for t in map(json.loads, open(tasks)) if t["task_id"] == "queue:sinc")

prompt = tok.apply_chat_template([{"role": "user", "content": task["prompt"]}],
                                 tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=1536, do_sample=False)
print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```
----- end

---

## Provenance (under Metadata)

----- start
Fine-tuned from Qwen/Qwen3.5-4B with Adaption AutoScientist (run ac601297-09c4-4d1e-a620-27028f0a2935) on the
KerasOps dataset: https://huggingface.co/datasets/Bond789/kerasops-backend-agnostic-ops.
Also on Hugging Face: Bond789/kerasops-qwen3.5-4b-lora (adapter) and Bond789/kerasops-qwen3.5-4b (merged).
----- end
