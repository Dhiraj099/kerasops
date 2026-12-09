#!/usr/bin/env python3
"""End-to-end check of the adapter path on a tiny random Qwen3.5: Adaption-style adapter
(trained on the VLM wrapper) -> fix script -> load exactly as generate.py does -> counts check."""
import json, os, re, shutil, subprocess, sys, types, torch
from transformers import AutoConfig, AutoModelForCausalLM, Qwen3_5Config
from transformers import Qwen3_5ForConditionalGeneration
from peft import LoraConfig, get_peft_model
from accelerate import init_empty_weights
KOPS = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); W = os.environ.get("ADTEST_DIR", "/tmp/adtest_work"); shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
torch.manual_seed(0)
cfg = Qwen3_5Config(
    text_config=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                     num_key_value_heads=2, head_dim=16, vocab_size=512,
                     layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                     linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16, linear_value_head_dim=16),
    vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64))
base_dir = f"{W}/tiny_qwen35"
vlm = Qwen3_5ForConditionalGeneration(cfg); vlm.save_pretrained(base_dir)
print("VLM class:", type(vlm).__name__)
# --- Adaption-style adapter: trained on the VLM wrapper, 7 target modules, non-zero B
mods = "k_proj,up_proj,o_proj,q_proj,down_proj,v_proj,gate_proj".split(",")
peft_vlm = get_peft_model(vlm, LoraConfig(r=8, lora_alpha=16, target_modules=mods))
with torch.no_grad():
    for n, p in peft_vlm.named_parameters():
        if "lora_B" in n: p.normal_(0, 0.02)
raw = f"{W}/adapter_raw"; peft_vlm.save_pretrained(raw)
from safetensors import safe_open
with safe_open(f"{raw}/adapter_model.safetensors", "pt") as fh: keys = list(fh.keys())
print("raw adapter keys:", len(keys), "| example:", keys[0], "| visual keys:", sum("visual" in k for k in keys))
# --- notebook cell 3: detect target prefix from AutoModelForCausalLM
with init_empty_weights():
    m = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(base_dir))
names = [n for n, _ in m.named_modules() if ".layers." in n]
print("AutoModelForCausalLM class:", type(m).__name__, "| module path example:", names[0]); del m
target = "base_model.model.model.language_model." if any("language_model.layers" in n for n in names) else "base_model.model.model."
print("target prefix:", target)
fixed = f"{W}/fixed_adapter"
r = subprocess.run([sys.executable, f"{KOPS}/scripts/fix_adaption_qwen_adapter.py", "--input-dir", raw, "--output-dir", fixed,
                    "--target-prefix", target, "--base-model", base_dir], capture_output=True, text=True)
print("fix script rc", r.returncode, "|", (r.stdout + r.stderr).strip().splitlines()[-3:])
# --- generate.py loading block, executed verbatim
src = open(f"{KOPS}/scripts/generate.py").read()
block = src[src.index("    if a.adapter:"):src.index("    model.eval()")]
block = "\n".join(l[4:] for l in block.splitlines())
def load(adapter_dir):
    model = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.float32)
    ns = dict(a=types.SimpleNamespace(adapter=adapter_dir), model=model)
    exec(block, ns); return ns["model"]
print("\n== correct adapter"); pm = load(fixed)
ids = torch.tensor([[1, 2, 3, 4, 5]])
base = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.float32)
with torch.no_grad(): d = (pm(ids).logits - base(ids).logits).abs().max().item()
print("max |logit diff| adapter vs base:", d); assert d > 1e-4
print("\n== partially broken adapter (half the keys renamed wrongly)")
broken = f"{W}/broken_adapter"; shutil.copytree(fixed, broken)
from safetensors.torch import load_file, save_file
sd = load_file(f"{broken}/adapter_model.safetensors")
Bk = sorted(k for k in sd if "lora_B" in k); bad = set(Bk[::2])
sd = {(k.replace("layers.", "layerz.") if k in bad else k): v for k, v in sd.items()}
print("renamed", len(bad), "of", len(Bk), "lora_B keys")
save_file(sd, f"{broken}/adapter_model.safetensors")
try:
    load(broken); print("NOT CAUGHT"); sys.exit(1)
except AssertionError as e:
    print("caught:", e)
print("\nALL OK")
