"""Merge verified row files into the Adaption SFT upload.

  python assemble_dataset.py --max-repairs-per-task 2 --max-template-share 0.5

Inputs (whatever exists): data/sft_rows_gold.jsonl, data/synth_rows_seed.jsonl,
data/synth_rows_templates.jsonl, data/synth_rows_gemini_*.jsonl, data/synth_rows_*.jsonl
Outputs:
  data/adaption_sft.csv      prompt, completion only (upload with processing_mode="raw")
  data/sft_full.jsonl        same rows + metadata (source, kind, op_name, ...) for Visualize/analysis
  data/dataset_report.json   counts and leakage-check result
Checks: no eval op is the target of any row (by name and by `def _<op>(` in completions),
every completion has exactly one <spec> block and one python block, no duplicate prompts.
"""
import argparse
import csv
import glob
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
REPAIR_PRIORITY = {"naive_single_where": 0, "public_api": 1, "drop_guard": 2, "drop_dtype_promotion": 3}


def load(path, source):
    rows = []
    for l in open(path):
        r = json.loads(l)
        r.setdefault("source", source)
        rows.append(r)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-repairs-per-task", type=int, default=2)
    p.add_argument("--max-template-share", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="", help="output suffix, e.g. v3 -> adaption_sft_v3.csv")
    a = p.parse_args()
    rng = random.Random(a.seed)

    eval_ops = set()
    for f in ["tasks_eval.jsonl", "tasks_eval_v2.jsonl", "tasks_heldout.jsonl"]:
        if (DATA / f).exists():
            eval_ops |= {json.loads(l)["op"] for l in open(DATA / f)}
    files = {"gold": [DATA / "sft_rows_gold.jsonl"], "seed": [DATA / "synth_rows_seed.jsonl"],
             "template": [DATA / "synth_rows_templates.jsonl"]}
    known = {str(f) for fs in files.values() for f in fs}
    # held-out eval rows must never enter training
    files["catalog"] = [Path(f) for f in sorted(glob.glob(str(DATA / "synth_rows_*.jsonl")))
                        if f not in known and "heldout" not in Path(f).name]
    rows = []
    for source, paths in files.items():
        for f in paths:
            if f.exists():
                rows += load(f, source if source != "catalog" else f.stem.replace("synth_rows_", ""))

    # cap repair rows per task (keep the most informative mutations first)
    by_task = defaultdict(list)
    for r in rows:
        by_task[(r["source"], r["op_name"])].append(r)
    kept = []
    for key, rs in by_task.items():
        rep = sorted([r for r in rs if "repair" in r["kind"]], key=lambda r: REPAIR_PRIORITY.get(r.get("mutation"), 9))
        kept += [r for r in rs if "repair" not in r["kind"]] + rep[: a.max_repairs_per_task]

    # cap template share
    tmpl = [r for r in kept if r["source"] == "template"]
    other = [r for r in kept if r["source"] != "template"]
    max_tmpl = int(a.max_template_share / (1 - a.max_template_share) * len(other)) if a.max_template_share < 1 else len(tmpl)
    if len(tmpl) > max_tmpl:
        rng.shuffle(tmpl)
        tmpl = tmpl[:max_tmpl]
    final = other + tmpl
    rng.shuffle(final)

    # checks
    problems = []
    seen = set()
    for r in final:
        if r["op_name"] in eval_ops:
            problems.append(f"eval op as target: {r['op_name']}")
        for op in eval_ops:
            if re.search(rf"def _{re.escape(op)}\(", r["completion"]):
                problems.append(f"eval helper defined in completion of {r['op_name']}: _{op}")
        if r["completion"].count("<spec>") != 1 or r["completion"].count("```python") != 1:
            problems.append(f"bad completion format: {r['op_name']} ({r['kind']})")
        if r["prompt"] in seen:
            problems.append(f"duplicate prompt: {r['op_name']} ({r['kind']})")
        seen.add(r["prompt"])
    if problems:
        raise SystemExit("assembly failed:\n" + "\n".join(sorted(set(problems))[:30]))

    sfx = f"_{a.tag}" if a.tag else ""
    with open(DATA / f"adaption_sft{sfx}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["prompt", "completion"])
        w.writeheader()
        for r in final:
            w.writerow({"prompt": r["prompt"], "completion": r["completion"]})
    with open(DATA / f"sft_full{sfx}.jsonl", "w") as f:
        for r in final:
            f.write(json.dumps(r) + "\n")
    report = {"rows": len(final), "by_source": Counter(r["source"] for r in final),
              "by_kind": Counter(r["kind"] for r in final),
              "distinct_target_ops": len({(r["source"], r["op_name"]) for r in final}),
              "template_share": round(len(tmpl) / max(1, len(final)), 3),
              "leakage_check": "passed (no eval or held-out op targeted or defined)",
              "dropped_by_caps": len(rows) - len(final)}
    (DATA / f"dataset_report{sfx}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    if len(final) < 1000:
        print(f"NOTE: {len(final)} rows < 1,000 (Adaption minimum for Qwen3.5-4B SFT).")


if __name__ == "__main__":
    main()
