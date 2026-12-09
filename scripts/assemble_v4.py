#!/usr/bin/env python3
"""Assemble the v4 training set for run 3: v3 unchanged + new rows.

New rows:
  * Gemini batch 9 tasks (synth_catalog_v4_gemini9): decompose + decompose_ref rows, and at most one
    base-mutation repair row per task.
  * v4 mutation repair rows (mutations_v4.py) over all training catalogs, at most one per task, sampled to
    fixed per-family targets so semantic (forward) repairs dominate, as the held-out v1 error analysis asks.

Checks: no eval op, held-out v1 or held-out v2 name is a target or defined in a completion; completion
format; no duplicate prompts; the v3 rows are byte-identical to sft_full_v3.jsonl.

  python assemble_v4.py --forward 140 --boundary 46 --api 50 --hygiene 25 --dtype 50
"""
import argparse, csv, glob, json, random, re
from collections import Counter, defaultdict
from pathlib import Path

import mutations_v4

DATA = Path(__file__).resolve().parent.parent / "data"


def load(path):
    return [json.loads(l) for l in open(path)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--forward", type=int, default=140)
    p.add_argument("--boundary", type=int, default=46)
    p.add_argument("--api", type=int, default=50)
    p.add_argument("--hygiene", type=int, default=25)
    p.add_argument("--dtype", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = random.Random(a.seed)

    v3 = load(DATA / "sft_full_v3.jsonl")
    seen_prompts = {r["prompt"] for r in v3}

    # 1. Gemini batch 9: decompose rows + one base repair per task
    g9 = [dict(r, source="v4_gemini9") for r in load(DATA / "synth_rows_v4_gemini9.jsonl")]
    g9_rows, g9_rep = [], defaultdict(list)
    for r in g9:
        (g9_rep[r["op_name"]] if r["kind"] == "repair" else g9_rows).append(r)
    prio = {"naive_single_where": 0, "drop_guard": 1, "drop_dtype_promotion": 2, "public_api": 3}
    for op, rs in g9_rep.items():
        g9_rows.append(sorted(rs, key=lambda r: prio.get(r.get("mutation"), 9))[0])

    # 2. v4 mutation repairs: candidates by family, one per (catalog, task)
    cands = defaultdict(list)
    for f in sorted(glob.glob(str(DATA / "v4mut_rows_*.jsonl"))):
        src = Path(f).stem.replace("v4mut_rows_", "")
        by_task = defaultdict(list)
        for r in load(f):
            if r["kind"] == "repair" and r.get("mutation") in mutations_v4.FAMILY:
                by_task[r["op_name"]].append(dict(r, source=src))
        for op, rs in by_task.items():
            for r in rs:
                cands[mutations_v4.FAMILY[r["mutation"]]].append(r)
    targets = {"forward": a.forward, "boundary": a.boundary, "api": a.api, "hygiene": a.hygiene, "dtype": a.dtype}
    used_tasks, new_rep = set(), []
    for fam in ["boundary", "forward", "dtype", "api", "hygiene"]:      # scarcest family first
        pool = cands[fam][:]
        rng.shuffle(pool)
        # spread mutation types inside a family evenly
        by_mut = defaultdict(list)
        for r in pool:
            by_mut[r["mutation"]].append(r)
        order = []
        while any(by_mut.values()):
            for m in sorted(by_mut):
                if by_mut[m]:
                    order.append(by_mut[m].pop())
        took = 0
        for r in order:
            key = (r["source"], r["op_name"])
            if took >= targets[fam] or key in used_tasks or r["prompt"] in seen_prompts:
                continue
            used_tasks.add(key)
            seen_prompts.add(r["prompt"])
            new_rep.append(r)
            took += 1

    new_rows = g9_rows + new_rep
    final = [dict(r, source=r.get("source", "v3")) for r in v3] + new_rows
    rng.shuffle(final)

    # checks
    banned = set()
    for f in ["tasks_eval.jsonl", "tasks_eval_v2.jsonl", "tasks_heldout.jsonl", "tasks_heldout_v2.jsonl"]:
        banned |= {json.loads(l)["op"] for l in open(DATA / f)}
    ex = json.load(open(DATA / "heldout_v2_exclusions.json"))
    banned |= {n for v in ex.values() if isinstance(v, dict) for n in v}    # excluded held-out v2 concepts too
    problems, seen = [], set()
    for r in final:
        if r["op_name"] in banned:
            problems.append(f"banned op as target: {r['op_name']}")
        if r["completion"].count("<spec>") != 1 or r["completion"].count("```python") != 1:
            problems.append(f"bad completion format: {r['op_name']} ({r['kind']})")
        if r["prompt"] in seen:
            problems.append(f"duplicate prompt: {r['op_name']} ({r['kind']})")
        seen.add(r["prompt"])
    for r in new_rows:
        for op in banned:
            if re.search(rf"def _{re.escape(op)}\(", r["completion"]):
                problems.append(f"banned helper defined in completion of {r['op_name']}: _{op}")
    v3_again = [r for r in final if r["source"] not in ("v4_gemini9",) and r.get("mutation") not in mutations_v4.FAMILY]
    if sorted(json.dumps({k: v for k, v in r.items() if k != "source"}, sort_keys=True) for r in v3_again) != \
       sorted(json.dumps({k: v for k, v in r.items() if k != "source"}, sort_keys=True) for r in v3):
        problems.append("v3 rows changed")
    if problems:
        raise SystemExit("assembly failed:\n" + "\n".join(sorted(set(problems))[:30]))

    with open(DATA / "adaption_sft_v4.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["prompt", "completion"])
        w.writeheader()
        for r in final:
            w.writerow({"prompt": r["prompt"], "completion": r["completion"]})
    with open(DATA / "sft_full_v4.jsonl", "w") as f:
        for r in final:
            f.write(json.dumps(r) + "\n")
    rep_all = sum("repair" in r["kind"] for r in final)
    report = {
        "rows": len(final), "v3_rows": len(v3), "new_rows": len(new_rows),
        "new_by_kind": Counter(r["kind"] for r in new_rows),
        "new_repairs_by_family": Counter(mutations_v4.FAMILY[r["mutation"]] for r in new_rep),
        "new_repairs_by_mutation": Counter(r["mutation"] for r in new_rep),
        "new_repairs_by_failure_category": Counter(r["failure_category"] for r in new_rep),
        "gemini9_tasks": len({r["op_name"] for r in g9_rows}),
        "repair_share": round(rep_all / len(final), 3),
        "candidates_available": {k: len(v) for k, v in cands.items()},
        "checks": "passed (no eval / held-out v1 / held-out v2 op targeted or defined; v3 rows unchanged)",
    }
    json.dump(report, open(DATA / "dataset_report_v4.json", "w"), indent=1, default=dict)
    print(json.dumps(report, indent=1, default=dict))


if __name__ == "__main__":
    main()
