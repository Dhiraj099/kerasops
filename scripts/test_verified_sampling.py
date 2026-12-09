#!/usr/bin/env python3
"""CPU check of generate.py --verified-k on a tiny random Qwen3.5 (built offline, as in
test_adapter_path.py) with a tiny byte-level BPE tokenizer trained offline on the task prompts.

Checks, on 2 tasks with --verified-k 3:
  * 6 rows, slot-major order, the documented fields and per-slot metadata;
  * slot 0 equals a plain greedy run of the same generate.py;
  * two verified runs are identical (slots 1/2 reproducible from their seeds), and slots 1/2 differ;
  * plain mode (no --verified-k) writes byte-identical output to generate.py at git HEAD;
  * --verified-k with --temperature/--samples is refused; an adapter run also works.
"""
import json, os, shutil, subprocess, sys, torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen3_5Config
from transformers import Qwen3_5ForConditionalGeneration
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

KOPS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.environ.get("VSTEST_DIR", "/tmp/vstest_work"); shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
GEN = f"{KOPS}/scripts/generate.py"
tasks = [json.loads(l) for l in open(f"{KOPS}/data/tasks_eval_v2.jsonl")][:2]
TASKS = f"{W}/tasks2.jsonl"
with open(TASKS, "w") as f:
    for t in tasks: f.write(json.dumps(t) + "\n")

# --- tiny Qwen3.5 (VLM checkpoint like the real one), same config as test_adapter_path.py
torch.manual_seed(0)
cfg = Qwen3_5Config(
    text_config=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                     num_key_value_heads=2, head_dim=16, vocab_size=512,
                     layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                     linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16, linear_value_head_dim=16),
    vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64))
base_dir = f"{W}/tiny_qwen35"
Qwen3_5ForConditionalGeneration(cfg).save_pretrained(base_dir)

# --- tiny tokenizer, built offline (no Hub access): byte-level BPE + a Qwen-style chat template
SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
bpe = Tokenizer(models.BPE())
bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
bpe.decoder = decoders.ByteLevel()
bpe.train_from_iterator([t["prompt"] for t in tasks] * 3, trainers.BpeTrainer(
    vocab_size=500, special_tokens=SPECIAL, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
CHAT = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n"
        "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}")
tk = PreTrainedTokenizerFast(tokenizer_object=bpe, eos_token="<|im_end|>", pad_token="<|endoftext|>")
tk.chat_template = CHAT
tk.save_pretrained(base_dir)
print("tokenizer vocab:", len(tk), "| model vocab: 512")
assert len(tk) <= 512


def gen(out, *extra, check=True):
    cmd = [sys.executable, GEN, "--model", base_dir, "--tasks", TASKS, "--out", out,
           "--max-new-tokens", "12", "--batch-size", "2", *extra]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if check and r.returncode:
        print(r.stdout[-2000:], r.stderr[-3000:]); sys.exit(f"generate.py failed: {cmd}")
    return r


def rows(path): return [json.loads(l) for l in open(path)]


# --- plain greedy run, and the same with generate.py from git HEAD (byte-for-byte unchanged when off)
gen(f"{W}/greedy.jsonl")
head = subprocess.run(["git", "-C", KOPS, "show", "HEAD:scripts/generate.py"], capture_output=True, text=True)
if head.returncode == 0:
    open(f"{W}/generate_head.py", "w").write(head.stdout)
    subprocess.run([sys.executable, f"{W}/generate_head.py", "--model", base_dir, "--tasks", TASKS, "--out",
                    f"{W}/greedy_head.jsonl", "--max-new-tokens", "12", "--batch-size", "2"],
                   capture_output=True, check=True)
    same = open(f"{W}/greedy.jsonl", "rb").read() == open(f"{W}/greedy_head.jsonl", "rb").read()
    print("plain mode byte-identical to git HEAD generate.py:", same); assert same
g = rows(f"{W}/greedy.jsonl")
assert [set(r) for r in g] == [{"task_id", "sample_id", "raw_output", "model", "adapter", "temperature"}] * 2

# --- two verified@3 runs
rA = gen(f"{W}/v3_a.jsonl", "--verified-k", "3")
print("\n".join(l for l in rA.stdout.splitlines() if l.startswith(("verified@", "slot "))))
gen(f"{W}/v3_b.jsonl", "--verified-k", "3")
A, B = rows(f"{W}/v3_a.jsonl"), rows(f"{W}/v3_b.jsonl")
FIELDS = {"task_id", "sample_id", "raw_output", "model", "adapter", "temperature", "top_p", "top_k", "seed",
          "max_new_tokens", "batch_size", "oom_retry"}
print("rows:", len(A), "| (task, slot):", [(r["task_id"], r["sample_id"]) for r in A])
assert len(A) == 6 and all(set(r) == FIELDS for r in A)
ids = [t["task_id"] for t in tasks]
assert [(r["task_id"], r["sample_id"]) for r in A] == [(t, s) for s in range(3) for t in ids]
for r in A:
    s = r["sample_id"]
    want = (0.0, None, None) if s == 0 else (0.7, 0.95, s)
    assert (r["temperature"], r["top_p"], r["seed"]) == want, r
    assert (r["max_new_tokens"], r["batch_size"], r["oom_retry"], r["adapter"]) == (12, 2, False, None), r
slot = lambda R, s: [r["raw_output"] for r in R if r["sample_id"] == s]
print("slot 0 == plain greedy run:", slot(A, 0) == [r["raw_output"] for r in g])
assert slot(A, 0) == [r["raw_output"] for r in g]
print("run A == run B (all 6 rows):", A == B); assert A == B
print("slot 1 != slot 2:", slot(A, 1) != slot(A, 2)); assert slot(A, 1) != slot(A, 2)
for s in range(3): print(f"  slot {s} task 0: {slot(A, s)[0][:60]!r}")

# --- refused combinations
for bad in (["--temperature", "0.7"], ["--samples", "4"]):
    r = gen(f"{W}/bad.jsonl", "--verified-k", "3", *bad, check=False)
    print("refused", bad, "-> rc", r.returncode, "|", r.stderr.strip().splitlines()[-1][:110])
    assert r.returncode == 2 and not os.path.exists(f"{W}/bad.jsonl")

# --- adapter run: generate.py's adapter checks unchanged, verified mode on top
from peft import LoraConfig, get_peft_model
m = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.float32)
pm = get_peft_model(m, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj", "down_proj"]))
with torch.no_grad():
    for n_, p_ in pm.named_parameters():
        if "lora_B" in n_: p_.normal_(0, 0.02)
pm.save_pretrained(f"{W}/adapter")
r = gen(f"{W}/v3_adapter.jsonl", "--verified-k", "3", "--adapter", f"{W}/adapter")
print("\n".join(l for l in r.stdout.splitlines() if l.startswith("adapter")))
R = rows(f"{W}/v3_adapter.jsonl")
assert len(R) == 6 and all(x["adapter"] == f"{W}/adapter" for x in R)
print("adapter run: 6 rows, adapter recorded")

# --- OOM fallback: a simulated OOM on every batched call -> one prompt at a time, rows flagged
OOM = f"""
import runpy, sys, torch
from transformers.generation.utils import GenerationMixin
orig = GenerationMixin.generate
def gen(self, *a, **k):
    if k["input_ids"].shape[0] > 1: raise torch.cuda.OutOfMemoryError("simulated OOM")
    return orig(self, *a, **k)
GenerationMixin.generate = gen
sys.argv = {[GEN, "--model", base_dir, "--tasks", TASKS, "--out", f"{W}/v3_oom.jsonl",
             "--max-new-tokens", "12", "--batch-size", "2", "--verified-k", "3"]!r}
runpy.run_path(sys.argv[0], run_name="__main__")
"""
r = subprocess.run([sys.executable, "-c", OOM], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-3000:]
print("\n".join(l for l in r.stdout.splitlines() if l.startswith("OOM"))[:400])
R = rows(f"{W}/v3_oom.jsonl")
assert len(R) == 6 and all(x["oom_retry"] is True for x in R)
assert [(x["task_id"], x["sample_id"]) for x in R] == [(t, s) for s in range(3) for t in ids]
print("OOM fallback: 6 rows, all oom_retry=true, same (task, slot) order")
print("\nALL OK")
