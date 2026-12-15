"""Build the README for the merged-weights model repo from MODEL_CARD.md.

The merged repo holds run 3's LoRA adapter merged into Qwen/Qwen3.5-4B. Every result in the card was measured
with the adapter; the merged weights are checked against run 3's recorded greedy answers by
kaggle_release_adapter.ipynb, which writes merged_check.json next to the weights.

    python release/make_merged_card.py --out README.md [--check merged_check.json]
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADAPTER_REPO = "Bond789/kerasops-qwen3.5-4b-lora"
MERGED_REPO = "Bond789/kerasops-qwen3.5-4b"


def merged_card(card: str, check: dict | None) -> str:
    m = re.match(r"^---\n(.*?)\n---\n", card, re.S)
    assert m, "MODEL_CARD.md must start with YAML front matter"
    yaml, body = m.group(1), card[m.end():]
    yaml = yaml.replace("library_name: peft", "library_name: transformers")
    yaml = yaml.replace("base_model: Qwen/Qwen3.5-4B", "base_model: Qwen/Qwen3.5-4B\nbase_model_relation: merge")
    yaml = yaml.replace("- lora\n", "- merged\n")
    yaml = yaml.replace("- name: kerasops-qwen3.5-4b-lora", "- name: kerasops-qwen3.5-4b")
    yaml = re.sub(r"(\n      value: [^\n]*\n      name: [^\n]*)", r"\1 (measured with the LoRA adapter)", yaml)
    if check:
        ge = check.get("greedy_example") or {}
        agree = (f"Check against run 3's recorded greedy answers ({check['n_tasks']} tasks, {check['n_tokens']:,} answer "
                 f"tokens, fed back one sequence at a time): the merged model's top prediction matches the adapter's at "
                 f"{check['merged_vs_adapter_pct']}% of positions, and on {check['tasks_all_tokens_match_merged_vs_adapter']} "
                 f"of the {check['n_tasks']} answers at every position. The recorded token is the top prediction at "
                 f"{check['merged_vs_recorded_pct']}% of positions with the merged weights and "
                 f"{check['adapter_vs_recorded_pct']}% with the adapter (the answers were recorded in batches of 4 with "
                 f"padding, so a few near-ties differ)."
                 + (f" A fresh greedy answer from the merged weights for `{ge['task_id']}` is "
                    f"{'identical to' if ge.get('identical_to_recorded') else 'not identical to'} the recorded one."
                    if ge else "")
                 + " Details: `merged_check.json`.")
    else:
        agree = "`merged_check.json` records how closely the merged weights reproduce run 3's recorded greedy answers."
    how = (f"merged in {check['merge_dtype']}, saved in bfloat16" if check and check.get("merge_dtype")
           else "saved in bfloat16")
    note = f"""
> **Merged weights.** This repo holds run 3's LoRA adapter merged into `Qwen/Qwen3.5-4B` ({how}), so it loads
> without PEFT. The adapter itself is at
> [{ADAPTER_REPO}](https://huggingface.co/{ADAPTER_REPO}). Every result below was measured with the adapter.
> {agree}
>
> ```python
> from transformers import AutoModelForCausalLM, AutoTokenizer
> tok = AutoTokenizer.from_pretrained("{MERGED_REPO}")
> model = AutoModelForCausalLM.from_pretrained("{MERGED_REPO}", torch_dtype="auto", device_map="auto")
> ```
> Prompt it as in *Use* below: chat template, `enable_thinking=False`, greedy, `max_new_tokens=1536`.
"""
    lines = body.split("\n")
    h1 = next(i for i, l in enumerate(lines) if l.startswith("# "))
    lines[h1] = lines[h1].replace("(Qwen3.5-4B LoRA)", "(Qwen3.5-4B, merged weights)")
    lines.insert(h1 + 1, note)
    out = "\n".join(lines)
    for old, new in SWAPS:
        assert out.count(old) == 1, f"MODEL_CARD.md changed; update make_merged_card.py: {old[:60]!r}"
        out = out.replace(old, new)
    return f"---\n{yaml}\n---\n" + out


SWAPS = [
    ("- **Repository:** `Bond789/kerasops-qwen3.5-4b-lora` (AutoScientist run",
     f"- **Repository:** `{MERGED_REPO}`, merged from `{ADAPTER_REPO}` (AutoScientist run"),
    ("**Merged full weights** (no PEFT needed): [Bond789/kerasops-qwen3.5-4b](https://huggingface.co/Bond789/kerasops-qwen3.5-4b). "
     "Checked against this adapter on run 3's 284 recorded answers: the same top prediction at 99.96% of 74,794 positions, "
     "and a fresh greedy answer identical to the recorded one (`runs/merged_check.json`).\n\n",
     ""),
    ("A LoRA adapter for `Qwen/Qwen3.5-4B`, trained with",
     "Run 3's LoRA adapter for `Qwen/Qwen3.5-4B`, merged into the base weights. The adapter was trained with"),
    ('from peft import PeftModel\n'
     'base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-4B", torch_dtype="auto", device_map="auto")\n'
     'model = PeftModel.from_pretrained(base, "Bond789/kerasops-qwen3.5-4b-lora")   '
     '# run 3 adapter, keys already remapped for PEFT\n'
     'tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")',
     f'model = AutoModelForCausalLM.from_pretrained("{MERGED_REPO}", torch_dtype="auto", device_map="auto")\n'
     f'tok = AutoTokenizer.from_pretrained("{MERGED_REPO}")\n'
     f'# the adapter instead: PeftModel.from_pretrained(<Qwen/Qwen3.5-4B model>, "{ADAPTER_REPO}")'),
    ("For the merged weights, load `Bond789/kerasops-qwen3.5-4b` with `AutoModelForCausalLM.from_pretrained` instead of\n"
     "the two `from_pretrained` lines above.\n", ""),
]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--check", default=None)
    a = p.parse_args()
    chk = json.load(open(a.check)) if a.check and Path(a.check).exists() else None
    Path(a.out).write_text(merged_card((ROOT / "MODEL_CARD.md").read_text(), chk))
    print("wrote", a.out, "| check:", "yes" if chk else "no")
