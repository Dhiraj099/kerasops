"""Merge the (key-fixed) LoRA adapter into Qwen/Qwen3.5-4B and save full weights (optional release).

Run on a Kaggle GPU or any machine with ~20 GB RAM:
  python release/merge_adapter.py --adapter-dir /kaggle/working/fixed_adapter --out /kaggle/working/merged
Then: python release/push_to_hub.py merged --repo YOUR_USER/kerasops-qwen3.5-4b --merged-dir /kaggle/working/merged
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter-dir", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (8, 0) else torch.float16
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=dtype, device_map="auto")
    model = PeftModel.from_pretrained(model, a.adapter_dir)
    n_nonzero = sum(int(p.abs().sum() > 0) for n, p in model.named_parameters() if "lora_B" in n)
    assert n_nonzero > 0, "LoRA weights did not load (all lora_B are zero): fix the adapter keys first"
    merged = model.merge_and_unload()
    merged.save_pretrained(a.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)
    print(f"merged model saved to {a.out} ({n_nonzero} LoRA tensors merged)")


if __name__ == "__main__":
    main()
