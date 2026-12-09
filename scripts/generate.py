"""Generate completions for eval tasks with Qwen3.5 (base or + LoRA adapter).

Runs on a Kaggle GPU (T4 / P100 / L4). Greedy decoding, thinking OFF, same
chat template for base and adapted models so the comparison is fair.

  python generate.py --tasks tasks_eval.jsonl --out completions_base.jsonl
  python generate.py --tasks tasks_eval.jsonl --out completions_r1.jsonl \
      --adapter /kaggle/working/fixed_adapter      # after fix_adaption_qwen_adapter.py

Options: --samples N --temperature T for pass@k; --limit for a smoke test.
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
    a = p.parse_args()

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


if __name__ == "__main__":
    main()
