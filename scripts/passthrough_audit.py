"""Audit: Keras-op answers whose backend-agnostic fallback just calls the native op it replaces.

Keras's tests force the agnostic path on, but every test backend also has the native op, so a fallback
that calls `backend.ops.<module>.<op>(...)` itself passes them while implementing nothing. Such a helper
would fail on a backend without the native op, which is the case the fallback exists for. The check is
op_verifier.native_passthrough (AST: a call to the op's own native function outside the
`_use_backend_agnostic_ops` guard). Found by the verified@8 verifier's retrospective check.

  python passthrough_audit.py --model r2a:../runs/results_r2a_ops_strict.jsonl:../runs/completions_r2a.jsonl ... \
      --tasks ../data/tasks_eval_v2.jsonl --out ../runs/passthrough_audit
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from op_gate_checks import extract_code_and_spec  # noqa: E402
from op_verifier import native_passthrough  # noqa: E402

EXPOSED = {"logaddexp", "logaddexp2", "arctanh", "tri"}
SPLITS = [("Clean queue (32)", lambda t: t["split"] == "eval_queue" and t["op"] not in EXPOSED),
          ("Exposed queue (4)", lambda t: t["split"] == "eval_queue" and t["op"] in EXPOSED),
          ("All queue (36)", lambda t: t["split"] == "eval_queue"),
          ("Recent gold (17)", lambda t: t["split"] == "eval_recent_gold"),
          ("All Keras ops (53)", lambda t: True)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="append", required=True, help="NAME:RESULTS[,RESULTS]:COMPLETIONS[,COMPLETIONS]")
    p.add_argument("--tasks", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    tasks = {t["task_id"]: t for t in map(json.loads, open(a.tasks))}
    report, lines = {}, []
    for spec in a.model:
        name, res_files, comp_files = spec.split(":")
        passed = {}
        for f in res_files.split(","):
            for r in map(json.loads, open(f)):
                if r["task_id"] in tasks:
                    passed[r["task_id"]] = bool(r["passed"])
        flagged = {}
        for f in comp_files.split(","):
            for c in map(json.loads, open(f)):
                if c["task_id"] in tasks:
                    code, _ = extract_code_and_spec(c["raw_output"])
                    hits = native_passthrough(code, tasks[c["task_id"]]["op"])
                    if hits:
                        flagged[c["task_id"]] = sorted(set(hits))
        rows = {}
        for label, sel in SPLITS:
            ids = [t for t in tasks if sel(tasks[t])]
            n_pass = sum(passed.get(t, False) for t in ids)
            n_gen = sum(passed.get(t, False) and t not in flagged for t in ids)
            rows[label] = {"tasks": len(ids), "keras_tests": n_pass, "genuine": n_gen}
        report[name] = {"splits": rows,
                        "passing_but_passthrough": sorted(t for t in flagged if passed.get(t)),
                        "all_passthrough": flagged}
    names = list(report)
    lines.append("| Split | " + " | ".join(names) + " |")
    lines.append("|---|" + "---:|" * len(names))
    for label, _ in SPLITS:
        cells = []
        for n in names:
            r = report[n]["splits"][label]
            cells.append(f"{r['genuine']}/{r['tasks']}" + (f" ({r['keras_tests']})" if r["genuine"] != r["keras_tests"] else ""))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Cells: passes Keras's tests (strict) AND the fallback does its own computation; in brackets, the Keras-test count when it differs.")
    for n in names:
        if report[n]["passing_but_passthrough"]:
            lines.append(f"- {n}: passes Keras's tests but the fallback calls the native op: "
                         + ", ".join(f"`{t.split(':', 1)[1]}`" for t in report[n]["passing_but_passthrough"]))
    md = "\n".join(lines)
    Path(a.out + ".md").write_text(md + "\n")
    Path(a.out + ".json").write_text(json.dumps(report, indent=1))
    print(md)


if __name__ == "__main__":
    main()
