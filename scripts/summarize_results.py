"""Turn graded results into the results table (base vs trained), as markdown + JSON.

  python summarize_results.py \
      --model base:../runs/results_base_v2.jsonl,../runs/results_base_new.jsonl:../runs/completions_base.jsonl,../runs/completions_base_new.jsonl \
      --model r1:../runs/results_r1.jsonl:../runs/completions_r1.jsonl \
      --tasks ../data/tasks_eval_v2.jsonl --out ../runs/results_table

Each --model is NAME:RESULT_FILES:COMPLETION_FILES (comma-separated lists). Held-out
results (split eval_heldout) can be included in RESULT_FILES too.
pass@1 = mean over samples of each task, averaged over tasks; pass@k (k = samples per
task, when > 1) = share of tasks with at least one passing sample.
"""
import argparse
import collections
import json
import re
from pathlib import Path

EXPOSED = {"logaddexp", "logaddexp2", "arctanh", "tri"}
SPLITS = [
    ("eval_queue_clean (headline)", lambda r: r["split"] == "eval_queue" and r["op"] not in EXPOSED),
    ("eval_queue_exposed", lambda r: r["split"] == "eval_queue" and r["op"] in EXPOSED),
    ("eval_queue (all)", lambda r: r["split"] == "eval_queue"),
    ("eval_recent_gold", lambda r: r["split"] == "eval_recent_gold"),
    ("all Keras ops (53)", lambda r: r["split"] in ("eval_queue", "eval_recent_gold")),
    ("eval_heldout (synthetic)", lambda r: r["split"] == "eval_heldout"),
]


def cause(r, raw):
    if r["passed"]:
        return "passed"
    msgs = " ".join(m for b in r.get("backends", {}).values() for _, m in (b.get("failures") or []))
    if raw is not None and raw.count("```") < 2:
        return "cut off (rambling)"
    if "ImportError" in msgs or (raw and re.search(r"^\s*(from|import) ", raw.split("```python", 1)[-1], re.M)):
        return "forbidden import"
    if "has no attribute" in msgs or "floatx" in msgs:
        return "invented API path"
    if "NameError" in msgs:
        return "undefined name"
    if r.get("category") in ("missing_guard", "contract_violation_api", "symbolic_or_jit_violation", "contract_violation"):
        return "contract (Gate 1)"
    return "wrong logic"


def load_model(spec):
    name, res_files, comp_files = (spec.split(":") + [""])[:3]
    res = [json.loads(l) for f in res_files.split(",") if f for l in open(f)]
    raw = {}
    for f in comp_files.split(","):
        if f and Path(f).exists():
            for c in map(json.loads, open(f)):
                raw[(c["task_id"], str(c.get("sample_id", 0)))] = c["raw_output"]
    for r in res:
        r["_cause"] = cause(r, raw.get((r["task_id"], str(r.get("sample_id", 0)))))
    return name, res


def score(rows):
    by_task = collections.defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(bool(r["passed"]))
    if not by_task:
        return None
    p1 = sum(sum(v) / len(v) for v in by_task.values()) / len(by_task)
    k = max(len(v) for v in by_task.values())
    pk = sum(any(v) for v in by_task.values()) / len(by_task)
    return {"tasks": len(by_task), "pass@1": p1, "k": k, "pass@k": pk,
            "solved_tasks": sum(any(v) for v in by_task.values())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="append", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    models = [load_model(s) for s in a.model]
    table = {}
    lines = ["| Split | Tasks | " + " | ".join(f"{n} pass@1" for n, _ in models) + " |",
             "|---|---:|" + "---:|" * len(models)]
    for split, sel in SPLITS:
        cells, n = [], None
        for name, res in models:
            s = score([r for r in res if sel(r)])
            table.setdefault(split, {})[name] = s
            if s is None:
                cells.append("–")
            else:
                n = s["tasks"]
                extra = f" (pass@{s['k']} {s['pass@k']:.0%})" if s["k"] > 1 else ""
                cells.append(f"{round(s['pass@1'] * s['tasks'])}/{s['tasks']} = {s['pass@1']:.1%}{extra}")
        if n:
            lines.append(f"| {split} | {n} | " + " | ".join(cells) + " |")
    lines += ["", "| Failure cause (all Keras ops) | " + " | ".join(n for n, _ in models) + " |",
              "|---|" + "---:|" * len(models)]
    causes = {n: collections.Counter(r["_cause"] for r in res if r["split"] in ("eval_queue", "eval_recent_gold"))
              for n, res in models}
    for c in ["passed", "invented API path", "forbidden import", "cut off (rambling)", "undefined name",
              "contract (Gate 1)", "wrong logic"]:
        lines.append(f"| {c} | " + " | ".join(str(causes[n].get(c, 0)) for n, _ in models) + " |")
    per_op = {}
    for name, res in models:
        for r in res:
            per_op.setdefault(r["op"], {"split": r["split"]})[name] = per_op.get(r["op"], {}).get(name, False) or bool(r["passed"])
    flips = [op for op, v in per_op.items() if len(models) > 1 and not v.get(models[0][0]) and v.get(models[-1][0])]
    lines += ["", f"Tasks solved by {models[-1][0]} but not {models[0][0]}: {len(flips)}" + (f" ({', '.join(sorted(flips))})" if flips else "")]
    md = "\n".join(lines)
    Path(a.out + ".md").write_text(md + "\n")
    Path(a.out + ".json").write_text(json.dumps({"table": table, "causes": causes, "per_op": per_op}, indent=1, default=str))
    print(md)


if __name__ == "__main__":
    main()
