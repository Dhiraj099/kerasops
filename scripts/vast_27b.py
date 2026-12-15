#!/usr/bin/env python3
"""Phase 2b (PHASE2B_SCALING_PROTOCOL.md): generate with Qwen/Qwen3.6-27B, base or + the 27B tier's adapter, on one
80 GB GPU (e.g. vast.ai). Generation only: grading happens elsewhere, exactly as for the 4B models.

  cd kops
  pip install -q -U transformers accelerate peft safetensors zstandard
  pip install -q flash-linear-attention        # optional: faster linear-attention layers (recorded in env_<tag>.json)
  python scripts/vast_27b.py check                                 # environment + a 2-task smoke test (base 27B)
  python scripts/vast_27b.py base                                  # base 27B -> runs_base27b.zip
  python scripts/vast_27b.py r27b --adapter-archive adapter_27b.tar   # 27B tier -> runs_r27b.zip

Each job writes, with the settings fixed by the protocol (greedy, thinking off, 1,536 new tokens, batch size 8):
  runs/completions_<tag>.jsonl      284 rows: data/tasks_r3_all.jsonl (53 Keras ops + held-out v1 + held-out v2)
  runs/completions_fresh_<tag>.jsonl  9 rows: data/tasks_fresh.jsonl (ops Keras merged after our Dec 7 pin)
  (Phase 2b is greedy only: verified@8 is not run for the 27B tier, to fit the time left.)
  runs/env_<tag>.json               GPU, library versions, adapter details
A finished file with the right row count is kept on a re-run, so an interrupted job can simply be started again.
"""
import argparse
import glob
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile

MODEL = "Qwen/Qwen3.6-27B"
BATCH_SIZE = 8                 # fixed by the protocol (the 4B runs used 4 on T4s)
MAX_NEW_TOKENS = 1536          # same budget as every earlier run
GREEDY_TASKS, GREEDY_N = "data/tasks_r3_all.jsonl", 284
V8_TASKS = "data/tasks_eval_v2.jsonl"         # smoke test only
FRESH_TASKS, FRESH_N = "data/tasks_fresh.jsonl", 9
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def sh(cmd):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode:
        sys.exit(f"command failed ({r.returncode}): {' '.join(cmd)}")


def rows(path):
    return sum(1 for l in open(path) if l.strip()) if os.path.exists(path) else 0


def environment(tag, extra=None):
    import torch
    import transformers
    try:
        import peft
        peft_v = peft.__version__
    except ImportError:
        peft_v = None
    if not torch.cuda.is_available():
        sys.exit("no CUDA GPU visible")
    props = torch.cuda.get_device_properties(0)
    env = {"tag": tag, "model": MODEL, "gpu": props.name, "gpu_count": torch.cuda.device_count(),
           "gpu_mem_gb": round(props.total_memory / 1e9, 1), "capability": list(torch.cuda.get_device_capability(0)),
           "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
           "peft": peft_v, "python": platform.python_version(), "batch_size": BATCH_SIZE,
           "max_new_tokens": MAX_NEW_TOKENS, "utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    import importlib.util  # fast linear-attention kernels change speed (and the last bits of numerics): record them
    env["kernels"] = {m: importlib.util.find_spec(m) is not None for m in ("fla", "causal_conv1d")}
    env.update(extra or {})
    print(json.dumps(env, indent=1))
    total = sum(torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count())) / 1e9
    if total < 75:
        sys.exit(f"need about 80 GB of GPU memory for bf16 27B; found {total:.0f} GB")
    if tuple(env["capability"]) < (8, 0):
        sys.exit("this GPU has no bf16; the protocol fixes bf16 (use an A100, H100, L40S or newer)")
    return env


def prepare_adapter(archive):
    """Unpack Adaption's adapter archive, check it is a 27B LoRA, fix its key names (same as the 4B notebooks)."""
    raw, fixed = os.path.join(ROOT, "adapter_raw_r27b"), os.path.join(ROOT, "fixed_adapter_r27b")
    shutil.rmtree(raw, ignore_errors=True)
    shutil.rmtree(fixed, ignore_errors=True)
    os.makedirs(raw)
    if os.path.isdir(archive):
        shutil.copytree(archive, raw, dirs_exist_ok=True)
    else:
        try:
            with tarfile.open(archive, "r:*") as tf:
                tf.extractall(raw)
        except tarfile.ReadError:  # zstd-compressed tar
            import zstandard
            with open(archive, "rb") as fh:
                data = zstandard.ZstdDecompressor().stream_reader(fh).read()
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tf:
                tf.extractall(raw)
    st = glob.glob(f"{raw}/**/adapter_model.safetensors", recursive=True)
    if len(st) != 1:
        sys.exit(f"need exactly one adapter_model.safetensors in {archive}; found {st}")
    src = os.path.dirname(st[0])
    cfg = json.load(open(os.path.join(src, "adapter_config.json")))
    base, rank = str(cfg.get("base_model_name_or_path", "")), cfg.get("r")
    print(f"adapter base model: {base or '(not recorded)'} | LoRA rank: {rank} | alpha: {cfg.get('lora_alpha')}")
    if base and "27B" not in base:
        sys.exit(f"adapter was trained on {base}, not on {MODEL}")
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM
    with init_empty_weights():
        m = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(MODEL))
    names = [n for n, _ in m.named_modules() if ".layers." in n]
    del m
    target = ("base_model.model.model.language_model." if any("language_model.layers" in n for n in names)
              else "base_model.model.model.")
    sh([sys.executable, "scripts/fix_adaption_qwen_adapter.py", "--input-dir", src, "--output-dir", fixed,
        "--target-prefix", target, "--base-model", MODEL])
    if not os.path.exists(os.path.join(fixed, "adapter_model.safetensors")):
        sys.exit("key fix failed (see the output above)")
    return fixed, {"adapter_archive": os.path.basename(archive), "adapter_base_model": base, "lora_rank": rank,
                   "lora_alpha": cfg.get("lora_alpha"), "target_prefix": target}


def generate(tasks, out, adapter, extra):
    cmd = [sys.executable, "scripts/generate.py", "--model", MODEL, "--tasks", tasks, "--out", out,
           "--batch-size", str(BATCH_SIZE), "--max-new-tokens", str(MAX_NEW_TOKENS)] + extra
    if adapter:
        cmd += ["--adapter", adapter]
    sh(cmd)


def job(tag, adapter=None, adapter_info=None):
    os.makedirs(os.path.join(ROOT, "runs"), exist_ok=True)
    env = environment(tag, adapter_info)
    json.dump(env, open(os.path.join(ROOT, f"runs/env_{tag}.json"), "w"), indent=1)
    plan = [(GREEDY_TASKS, f"runs/completions_{tag}.jsonl", GREEDY_N, []),
            (FRESH_TASKS, f"runs/completions_fresh_{tag}.jsonl", FRESH_N, [])]
    for tasks, out, n, extra in plan:
        path = os.path.join(ROOT, out)
        if rows(path) == n:
            print(f"{out}: already complete ({n} rows), kept")
            continue
        t0 = time.time()
        generate(tasks, out, adapter, extra)
        got = rows(path)
        print(f"{out}: {got}/{n} rows in {(time.time() - t0) / 60:.0f} min")
        if got != n:
            sys.exit(f"{out}: expected {n} rows, got {got}")
    z = os.path.join(ROOT, f"runs_{tag}.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for _, out, _, _ in plan:
            zf.write(os.path.join(ROOT, out), out)
        zf.write(os.path.join(ROOT, f"runs/env_{tag}.json"), f"runs/env_{tag}.json")
    print(f"\nDONE {tag}: {z} ({os.path.getsize(z) / 1e6:.1f} MB). Send this zip to Claude.")


def check():
    environment("check")
    out = "runs/smoke_base27b.jsonl"
    os.makedirs(os.path.join(ROOT, "runs"), exist_ok=True)
    generate(V8_TASKS, out, None, ["--limit", "2"])
    for r in map(json.loads, open(os.path.join(ROOT, out))):
        text = r["raw_output"]
        print("=" * 70, f"\n{r['task_id']}: {len(text)} chars, code block: {'```python' in text}, "
              f"thinking text: {'<think>' in text}\n" + text[:1200])
    print("\nCHECK OK if both answers above contain a ```python block and no <think> text. Then run: "
          "python scripts/vast_27b.py base")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["check", "base", "r27b"])
    p.add_argument("--adapter-archive", help="the 27B tier's adapter archive from Adaption (adapter_27b.tar), or its folder")
    a = p.parse_args()
    os.chdir(ROOT)
    if a.step == "check":
        check()
    elif a.step == "base":
        job("base27b")
    else:
        if not a.adapter_archive:
            p.error("r27b needs --adapter-archive")
        adapter, info = prepare_adapter(os.path.abspath(a.adapter_archive))
        job("r27b", adapter, info)


if __name__ == "__main__":
    main()
