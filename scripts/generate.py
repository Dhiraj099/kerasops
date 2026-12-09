"""Generate completions for eval tasks with Qwen3.5 (base or + LoRA adapter).

Runs on a Kaggle GPU (T4 / P100 / L4). Greedy decoding, thinking OFF, same
chat template for base and adapted models so the comparison is fair.

  python generate.py --tasks tasks_eval.jsonl --out completions_base.jsonl
  python generate.py --tasks tasks_eval.jsonl --out completions_r1.jsonl \
      --adapter /kaggle/working/fixed_adapter      # after fix_adaption_qwen_adapter.py

Options: --samples N --temperature T for pass@k; --limit for a smoke test.

verified@k candidates (SELECTION_PROTOCOL_ADDENDUM_2.md section 5): slot 0 greedy, then slots
1..K-1 sampled (T 0.7, top_p 0.95, top_k off) with torch seed = slot number, every task in the same order:

  python generate.py --tasks data/tasks_eval_v2.jsonl --out completions_v8_r3.jsonl \
      --adapter /kaggle/working/fixed_adapter_r3 --verified-k 8 --max-new-tokens 1536
"""
import argparse
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter", default=None)
    p.add_argument("--max-new-tokens", type=int, default=1536)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--verified-k", type=int, default=0,
                   help="K candidates per task for verified@K: slot 0 greedy, slots 1..K-1 sampled "
                        "with torch seed = slot (0 = off, the plain mode above)")
    p.add_argument("--v-temperature", type=float, default=0.7, help="sampling temperature, --verified-k slots 1..K-1")
    p.add_argument("--v-top-p", type=float, default=0.95, help="top_p, --verified-k slots 1..K-1")
    a = p.parse_args()
    if a.verified_k < 0:
        p.error("--verified-k must be >= 0")
    if a.verified_k and (a.samples != 1 or a.temperature != 0.0):
        p.error("--verified-k sets its own slots and sampling settings; "
                "do not combine it with --samples or --temperature")

    tasks = [json.loads(l) for l in open(a.tasks)]
    if a.limit:
        tasks = tasks[: a.limit]
    cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    dtype = torch.bfloat16 if cap >= (8, 0) else torch.float16
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype, device_map="auto")
    if a.adapter:
        from peft import PeftModel
        n_before = sum(p.numel() for p in model.parameters())
        model = PeftModel.from_pretrained(model, a.adapter)
        n_lora = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
        nonzero_B = sum(int(p.abs().sum() > 0) for n, p in model.named_parameters() if "lora_B" in n)
        print(f"adapter loaded: {n_lora:,} LoRA params, {nonzero_B} non-zero lora_B tensors "
              f"(0 means the keys did NOT load -> run fix_adaption_qwen_adapter.py)")
        assert nonzero_B > 0, "LoRA weights did not load (all lora_B are zero)"
        # A partial load (some keys renamed wrongly) would still pass the check above, so compare
        # with the adapter file: every non-zero text-model lora_B tensor in the file must be live.
        import os
        from safetensors import safe_open
        sf = os.path.join(a.adapter, "adapter_model.safetensors")
        if os.path.exists(sf):
            with safe_open(sf, "pt") as fh:
                file_B = [k for k in fh.keys() if "lora_B" in k and not any(v in k for v in ("visual", "vision"))]
                file_nonzero = sum(int(fh.get_tensor(k).abs().sum() > 0) for k in file_B)
            print(f"adapter file: {len(file_B)} text lora_B tensors, {file_nonzero} non-zero; "
                  f"loaded into model: {nonzero_B} non-zero")
            assert nonzero_B >= file_nonzero, (
                f"only {nonzero_B}/{file_nonzero} lora_B tensors loaded: key names do not match the model")
        del n_before
    model.eval()

    def render(prompt):
        msgs = [{"role": "user", "content": prompt}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    if a.verified_k:
        return generate_verified(a, tasks, tok, model, render)

    jobs = [(t, s) for t in tasks for s in range(a.samples)]
    t0 = time.time()
    with open(a.out, "w") as f:
        for i in range(0, len(jobs), a.batch_size):
            batch = jobs[i: i + a.batch_size]
            enc = tok([render(t["prompt"]) for t, _ in batch], return_tensors="pt",
                      padding=True).to(model.device)
            gen_kw = dict(max_new_tokens=a.max_new_tokens, pad_token_id=tok.pad_token_id or tok.eos_token_id)
            if a.temperature > 0:
                gen_kw.update(do_sample=True, temperature=a.temperature, top_p=0.95)
            else:
                gen_kw.update(do_sample=False)
            outs = []
            try:
                with torch.no_grad():
                    outs = [(batch, enc, model.generate(**enc, **gen_kw))]
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print("OOM: retrying this batch one prompt at a time (use a smaller --batch-size)")
                for job in batch:
                    e1 = tok([render(job[0]["prompt"])], return_tensors="pt").to(model.device)
                    with torch.no_grad():
                        outs.append(([job], e1, model.generate(**e1, **gen_kw)))
            for sub, e, out in outs:
              for (t, s), seq in zip(sub, out):
                text = tok.decode(seq[e["input_ids"].shape[1]:], skip_special_tokens=True)
                f.write(json.dumps({"task_id": t["task_id"], "sample_id": s, "raw_output": text,
                                    "model": a.model, "adapter": a.adapter,
                                    "temperature": a.temperature}) + "\n")
            f.flush()
            print(f"{min(i + a.batch_size, len(jobs))}/{len(jobs)} done, {time.time() - t0:.0f}s")


def generate_verified(a, tasks, tok, model, render):
    """verified@K candidates (SELECTION_PROTOCOL_ADDENDUM_2.md section 5).

    Slot 0 is greedy. For each slot s = 1..K-1, torch's CPU and CUDA generators are seeded with s
    once, then every task is sampled in the fixed task order and batch size, so a slot can be
    regenerated from (model, adapter, tasks file, batch size, seed) on the same hardware and
    library versions. Rows are written slot by slot: all of slot 0, then all of slot 1, ...
    """
    K, n = a.verified_k, len(tasks)
    pad_id = tok.pad_token_id or tok.eos_token_id
    gc = model.generation_config
    print(f"verified@{K}: {n} tasks x {K} slots = {n * K} rows | slot 0 greedy | slots 1..{K - 1}: "
          f"T={a.v_temperature} top_p={a.v_top_p} top_k=0 (off) seed=slot | batch size {a.batch_size} | "
          f"model generation_config (overridden for sampling): top_k={getattr(gc, 'top_k', None)} "
          f"min_p={getattr(gc, 'min_p', None)} repetition_penalty={getattr(gc, 'repetition_penalty', None)}")
    t0 = time.time()
    with open(a.out, "w") as f:
        for s in range(K):
            gen_kw = dict(max_new_tokens=a.max_new_tokens, pad_token_id=pad_id)
            if s == 0:
                gen_kw.update(do_sample=False)
                meta = dict(temperature=0.0, top_p=None, top_k=None, seed=None)
            else:
                torch.manual_seed(s)              # once per slot pass, before its first batch
                torch.cuda.manual_seed_all(s)
                # top_k=0 and no min_p / repetition penalty: the sampler is exactly the registered
                # T + top_p, not whatever extra filters the model's generation_config carries.
                gen_kw.update(do_sample=True, temperature=a.v_temperature, top_p=a.v_top_p, top_k=0,
                              min_p=None, repetition_penalty=1.0)
                meta = dict(temperature=a.v_temperature, top_p=a.v_top_p, top_k=0, seed=s)
            for i in range(0, n, a.batch_size):
                batch = tasks[i: i + a.batch_size]
                enc = tok([render(t["prompt"]) for t in batch], return_tensors="pt",
                          padding=True).to(model.device)
                outs = []
                try:
                    with torch.no_grad():
                        outs = [(batch, enc, model.generate(**enc, **gen_kw), False)]
                except torch.cuda.OutOfMemoryError:
                    # NOTE: this retry changes the RNG stream of a sampled slot. The failed batched
                    # call had already drawn random numbers, and one prompt at a time draws them in
                    # a different shape, so these rows AND every later batch of this slot are not
                    # what seed s alone reproduces. (Slot 0 uses no RNG, but batch-of-1 padding can
                    # still change a greedy answer slightly.) Rows made here get "oom_retry": true.
                    torch.cuda.empty_cache()
                    print(f"OOM in slot {s}: retrying this batch one prompt at a time "
                          f"(use a smaller --batch-size); the RNG stream of this slot changes from here")
                    outs = []
                    for t in batch:
                        e1 = tok([render(t["prompt"])], return_tensors="pt").to(model.device)
                        with torch.no_grad():
                            outs.append(([t], e1, model.generate(**e1, **gen_kw), True))
                for sub, e, out, oom in outs:
                    for t, seq in zip(sub, out):
                        text = tok.decode(seq[e["input_ids"].shape[1]:], skip_special_tokens=True)
                        f.write(json.dumps({"task_id": t["task_id"], "sample_id": s, "raw_output": text,
                                            "model": a.model, "adapter": a.adapter, **meta,
                                            "max_new_tokens": a.max_new_tokens,
                                            "batch_size": a.batch_size, "oom_retry": oom}) + "\n")
                f.flush()
                print(f"slot {s}: {min(i + a.batch_size, n)}/{n} done, "
                      f"{s * n + min(i + a.batch_size, n)}/{K * n} rows, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
