"""Verifier-guided repair (repair@4), pre-registered in SELECTION_PROTOCOL_ADDENDUM_4.md.

Attempt 0 is the model's greedy answer (slot 0 of its verified@8 run). Each round, every answer the frozen
verifier (op_verifier.py) rejected becomes a repair prompt in the exact training format (synth_build.py):
the task prompt up to its final instruction, then the failing code and the verifier report, then
"Write the corrected ...". At most 3 rounds. The first accepted attempt is graded once by Keras's tests.

  # round N prompts from the answers + verifier output of attempt N-1
  python repair_loop.py prompts --tag r3 --round 1 --answers runs/completions_v8_r3.jsonl --sample-id 0 \
      --verifier runs/verifier_v8_r3.jsonl --out data/repair/repair_r3_round1_prompts.jsonl
  # after each round: verify its answers with op_verifier.py verify (completions_repair_<tag>_round<N>.jsonl)
  # final: first accepted attempt per op -> completions for keras_test_grader.py
  python repair_loop.py select --tag r3 --attempt0 runs/completions_v8_r3.jsonl:runs/verifier_v8_r3.jsonl \
      --rounds runs/completions_repair_r3_round1.jsonl:runs/verifier_repair_r3_round1.jsonl,... \
      --out runs/completions_repair_r3_selected.jsonl
  python repair_loop.py report --selected runs/completions_repair_r3_selected.jsonl \
      --results runs/results_repair_r3_ops_strict.jsonl --out runs/repair_r3_report.json
"""
import argparse
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from op_gate_checks import extract_code_and_spec  # noqa: E402

GATE_CATEGORY = {"gate2_forward": "forward_mismatch", "gate4_dtype": "dtype_promotion_error",
                 "gate3_autodiff": "autodiff_nan_or_error", "gate5_jit": "jit_compile_error",
                 "splice_syntax_error": "syntax_error"}
BACKEND_ORDER = ("numpy", "jax", "mlx", "openvino")
EXPOSED = {"logaddexp", "logaddexp2", "arctanh", "tri"}
MAX_CODE_CHARS = 6000


def verifier_report(rec):
    """`<category>: <details>` for a rejected verifier record, in the training format."""
    g1 = rec["gate1"]
    if not g1["passed"]:
        cat, details = g1["category"], g1.get("details", [])
    else:
        bad = next((rec["backends"][b] for b in BACKEND_ORDER
                    if b in rec.get("backends", {}) and not rec["backends"][b]["passed"]), None)
        if bad is None:
            cat, details = rec.get("category", "missing_backend"), []
        else:
            cat, details = bad["failed_gates"][0], bad["details"]
    cat = GATE_CATEGORY.get(cat, cat)
    return f"{cat}: {' | '.join(details[:3])[:400]}"


def repair_prompt(task, code):
    base = task["prompt"].split("\n\nWrite the `<spec>` plan", 1)[0]
    assert base != task["prompt"], f"{task['task_id']}: prompt has no final instruction line"
    return base, code[:MAX_CODE_CHARS]


def load_pairs(answers, verifier, sample_id=None):
    ans = {}
    for c in map(json.loads, open(answers)):
        if sample_id is not None and int(c.get("sample_id", 0)) != sample_id:
            continue
        ans[c["task_id"]] = c
    ver = {}
    for r in map(json.loads, open(verifier)):
        if sample_id is not None and int(r.get("sample_id", 0)) != sample_id:
            continue
        ver[r["task_id"]] = r
    return ans, ver


def cmd_prompts(a):
    tasks = {t["task_id"]: t for t in map(json.loads, open(a.tasks))}
    ans, ver = load_pairs(a.answers, a.verifier, a.sample_id)
    missing = sorted(tid for tid in set(ans) - set(ver) if tid in tasks)
    if missing:
        sys.exit(f"answers without a verifier record: {missing[:5]}")
    rows = []
    for tid in sorted(ans):
        if tid not in tasks or ver[tid]["verified"]:
            continue
        t = tasks[tid]
        code, _ = extract_code_and_spec(ans[tid]["raw_output"])
        base, code = repair_prompt(t, code)
        prompt = (base + f"\n\nA previous attempt failed verification:\n```python\n{code}\n```\n"
                  f"Verifier report: {verifier_report(ver[tid])}\n\n"
                  f"Write the corrected `<spec>` plan and backend-agnostic `_{t['op']}` implementation.")
        rows.append({"task_id": tid, "op": t["op"], "module": t["module"], "split": t["split"],
                     "repair_round": a.round, "tag": a.tag, "prompt": prompt})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n_in = sum(tid in tasks for tid in ans)
    print(f"{a.tag} round {a.round}: {len(rows)} repair prompts ({n_in - len(rows)} of {n_in} already accepted) -> {a.out}")


def cmd_select(a):
    stages = [a.attempt0] + [s for s in a.rounds.split(",") if s]
    per = collections.defaultdict(dict)  # task_id -> attempt -> (answer, verified)
    for k, spec in enumerate(stages):
        answers, verifier = spec.split(":")
        ans, ver = load_pairs(answers, verifier, 0 if k == 0 else None)
        for tid, c in ans.items():
            if tid in ver:
                per[tid][k] = (c, bool(ver[tid]["verified"]))
    tasks = [json.loads(l) for l in open(a.tasks)]
    sel, summary = [], {"tag": a.tag, "tasks": len(tasks), "accepted_at_attempt": {}, "abstained": []}
    for t in tasks:
        att = per.get(t["task_id"], {})
        first = next((k for k in sorted(att) if att[k][1]), None)
        if first is None:
            summary["abstained"].append(t["task_id"])
            continue
        c = att[first][0]
        sel.append({"task_id": t["task_id"], "sample_id": 0, "raw_output": c["raw_output"], "attempt": first,
                    "model": c.get("model"), "adapter": c.get("adapter")})
        summary["accepted_at_attempt"][t["task_id"]] = first
    with open(a.out, "w") as f:
        for r in sel:
            f.write(json.dumps(r) + "\n")
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    hist = collections.Counter(summary["accepted_at_attempt"].values())
    print(f"{a.tag}: accepted {len(sel)}/{len(tasks)} (by attempt {dict(sorted(hist.items()))}), abstain {len(summary['abstained'])}")


def cmd_report(a):
    sel = {r["task_id"]: r for r in map(json.loads, open(a.selected))}
    res = {r["task_id"]: r for r in map(json.loads, open(a.results))}
    tasks = [json.loads(l) for l in open(a.tasks)]
    pt = set()
    if a.passthrough:
        from op_verifier import native_passthrough
        for tid, r in sel.items():
            t = next(x for x in tasks if x["task_id"] == tid)
            if native_passthrough(extract_code_and_spec(r["raw_output"])[0], t["op"]):
                pt.add(tid)
    splits = {"clean_queue": lambda t: t["split"] == "eval_queue" and t["op"] not in EXPOSED,
              "exposed_queue": lambda t: t["split"] == "eval_queue" and t["op"] in EXPOSED,
              "all_queue": lambda t: t["split"] == "eval_queue",
              "recent_gold": lambda t: t["split"] == "eval_recent_gold", "all_53": lambda t: True}
    out = {"repair_at_k": {}, "accepted": len(sel), "accepted_pass_keras": 0}
    for k in (1, 2, 3, 4):
        row = {}
        for name, f in splits.items():
            ids = [t["task_id"] for t in tasks if f(t)]
            strict = [i for i in ids if i in sel and sel[i]["attempt"] < k and res.get(i, {}).get("passed")]
            row[name] = {"tasks": len(ids), "strict": len(strict), "genuine": len([i for i in strict if i not in pt])}
        out["repair_at_k"][k] = row
    out["accepted_pass_keras"] = sum(1 for i in sel if res.get(i, {}).get("passed"))
    out["precision"] = f"{out['accepted_pass_keras']}/{len(sel)}"
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    tasks_default = str(HERE.parent / "data" / "tasks_eval_v2.jsonl")
    q = sub.add_parser("prompts")
    q.add_argument("--tag", required=True); q.add_argument("--round", type=int, required=True)
    q.add_argument("--answers", required=True); q.add_argument("--verifier", required=True)
    q.add_argument("--sample-id", type=int, default=None); q.add_argument("--tasks", default=tasks_default)
    q.add_argument("--out", required=True)
    s = sub.add_parser("select")
    s.add_argument("--tag", required=True); s.add_argument("--attempt0", required=True)
    s.add_argument("--rounds", default=""); s.add_argument("--tasks", default=tasks_default)
    s.add_argument("--out", required=True)
    r = sub.add_parser("report")
    r.add_argument("--selected", required=True); r.add_argument("--results", required=True)
    r.add_argument("--tasks", default=tasks_default); r.add_argument("--passthrough", action="store_true")
    r.add_argument("--out", required=True)
    a = p.parse_args()
    {"prompts": cmd_prompts, "select": cmd_select, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
