"""Held-out synthetic evaluation: build prompts, then grade model completions.

Tasks come from a verified catalog that was never trained on (synth_catalog_heldout.py).
Prompts use the same format as training `decompose_ref` rows and eval prompts
(shared build_prompt + a reference-function block). A completion passes if it
passes all 5 gates (op_gate_checks) on every backend, against the task's NumPy/SciPy
reference, exactly how training rows were verified.

  python heldout_eval.py build --catalog synth_catalog_heldout --out ../data/tasks_heldout.jsonl
  python heldout_eval.py grade --tasks ../data/tasks_heldout.jsonl --completions ../runs/completions_r1_heldout.jsonl \
      --backends numpy,jax,mlx,openvino --out ../runs/results_r1_heldout.jsonl
"""
import argparse
import collections
import importlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dataset_schema_and_dpo import OpExample, build_prompt  # noqa: E402
from op_gate_checks import extract_code_and_spec  # noqa: E402
from synth_build import BANNED, reference_function, run_backend  # noqa: E402

GRADE_FIELDS = ("name", "module", "signature", "ref", "arity", "domain", "differentiable", "float_output")


def build(a):
    tasks = importlib.import_module(a.catalog).TASKS
    verified = None
    if a.verified_rows and Path(a.verified_rows).exists():
        verified = {json.loads(l)["op_name"] for l in open(a.verified_rows)}
    train = set()
    if Path(a.train).exists():
        train = {json.loads(l)["op_name"] for l in open(a.train)}
    exclude = set()
    if getattr(a, "exclude", None):
        ex = json.load(open(a.exclude))
        exclude = {n for k, v in ex.items() if isinstance(v, dict) for n in v}
    out, skipped = [], []
    for t in tasks:
        if (t["name"] in BANNED or t["name"] in train or t["name"] in exclude
                or (verified is not None and t["name"] not in verified)):
            skipped.append(t["name"]); continue
        ex = OpExample(t["name"], t["module"], t["signature"], t["docstring"], t["spec"], t["code"],
                       "heldout", a.split, reference_impl=reference_function(t))
        row = {"task_id": f"{a.id_prefix}:{t['name']}", "op": t["name"], "split": a.split,
               "prompt": build_prompt(ex), "reference_completion_code": t["code"]}
        row.update({k: t[k] for k in GRADE_FIELDS})
        out.append(row)
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"held-out tasks: {len(out)} (skipped {len(skipped)}: not verified / banned / in training)")


def grade(a):
    tasks = {json.loads(l)["task_id"]: json.loads(l) for l in open(a.tasks)}
    comps = [json.loads(l) for l in open(a.completions) if json.loads(l)["task_id"] in tasks]
    jobs = []
    for c in comps:
        t = tasks[c["task_id"]]
        code, _ = extract_code_and_spec(c["raw_output"])
        job = {k: t[k] for k in GRADE_FIELDS}
        job.update(attempt=f"{c['task_id']}#{c.get('sample_id', 0)}", code=code, source=c["raw_output"],
                   native_code=t["reference_completion_code"])  # verified reference: Gate 3/4 compare against it
        jobs.append(job)
    per = collections.defaultdict(dict)
    for b in a.backends.split(","):
        for r in run_backend(b, jobs, a.python):
            per[r["attempt"]][b] = r
    out = open(a.out, "w")
    n_pass = 0
    cats = collections.Counter()
    for job in jobs:
        res = per[job["attempt"]]
        passed = len(res) == len(a.backends.split(",")) and all(r["passed"] for r in res.values())
        first_fail = next((r for r in res.values() if not r["passed"]), None)
        cat = "ok" if passed else (first_fail["failure_category"] if first_fail else "missing")
        cats[cat] += 1
        n_pass += passed
        tid, sid = job["attempt"].split("#")
        out.write(json.dumps({"task_id": tid, "op": job["name"], "split": tasks[tid].get("split", "eval_heldout"), "sample_id": sid,
                              "passed": passed, "category": cat,
                              "backends": {b: {"passed": r["passed"], "category": r["failure_category"],
                                               "details": r["details"][:2]} for b, r in res.items()}}) + "\n")
    out.close()
    print(f"held-out pass@1: {n_pass}/{len(jobs)} = {n_pass / max(1, len(jobs)):.1%} | {dict(cats)}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--catalog", default="synth_catalog_heldout")
    b.add_argument("--verified-rows", default=str(HERE.parent / "data" / "synth_rows_heldout.jsonl"))
    b.add_argument("--train", default=str(HERE.parent / "data" / "sft_full_v2.jsonl"))
    b.add_argument("--out", default=str(HERE.parent / "data" / "tasks_heldout.jsonl"))
    b.add_argument("--exclude", default=None, help="JSON file whose dict values name tasks to leave out")
    b.add_argument("--split", default="eval_heldout")
    b.add_argument("--id-prefix", default="heldout")
    g = sub.add_parser("grade")
    g.add_argument("--tasks", required=True)
    g.add_argument("--completions", required=True)
    g.add_argument("--backends", default="numpy,jax,mlx,openvino")
    g.add_argument("--out", required=True)
    g.add_argument("--python", default=os.environ.get("KOPS_PYTHON", sys.executable))
    a = p.parse_args()
    {"build": build, "grade": grade}[a.cmd](a)


if __name__ == "__main__":
    main()
