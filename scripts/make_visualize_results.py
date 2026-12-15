"""Two CSVs for Adaption Visualize, built from the released result files (nothing is re-graded):

  python scripts/make_visualize_results.py
    -> visualize/results_failure_causes.csv   53 Keras ops x {base Qwen3.5-4B, run 3}: split, outcome, cause
    -> visualize/adaptive_data_yield.csv      the 300 Adaptive Data pilot rows: kind, check as written, after the
                                              post-hoc path fix (POSTHOC_PLAN_2.md), calls rewritten

Failure causes use the same classifier as RUN_COMPARISON.md and MODEL_CARD.md (scripts/summarize_results.cause),
and the script asserts that its counts match those tables.
"""
import collections
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from summarize_results import EXPOSED, cause  # noqa: E402

R = ROOT / "runs"
jl = lambda p: [json.loads(l) for l in open(p)]
tasks = {t["task_id"]: t for t in jl(ROOT / "data/tasks_eval_v2.jsonl")}


def split_label(t):
    if t["split"] == "eval_recent_gold":
        return "recent gold (17)"
    return "exposed (4)" if t["op"] in EXPOSED else "clean queue (32)"


def model_rows(name, res_files, comp_files):
    raw = {}
    for f in comp_files:
        for c in jl(R / f):
            raw.setdefault((c["task_id"], str(c.get("sample_id", 0))), c["raw_output"])
    out = {}
    for f in res_files:
        for r in jl(R / f):
            if r["task_id"] in tasks and str(r.get("sample_id", 0)) == "0" and r["task_id"] not in out:
                out[r["task_id"]] = cause(r, raw.get((r["task_id"], "0")))
    assert len(out) == 53, (name, len(out))
    return out


def main():
    base = model_rows("base", ["results_base_v2.jsonl", "results_base_new.jsonl"],
                      ["completions_base.jsonl", "completions_base_new.jsonl"])
    r3 = model_rows("run 3", ["results_r3_ops.jsonl"], ["completions_r3.jsonl"])
    want = {"base": {"passed": 1, "invented API path": 16, "forbidden import": 13, "cut off (rambling)": 21, "wrong logic": 2},
            "run 3": {"passed": 10, "invented API path": 3, "cut off (rambling)": 1, "undefined name": 3,
                      "contract (Gate 1)": 1, "wrong logic": 35}}
    for name, d in (("base", base), ("run 3", r3)):
        got = dict(collections.Counter(d.values()))
        assert got == want[name], (name, got)
    (ROOT / "visualize").mkdir(exist_ok=True)
    with open(ROOT / "visualize/results_failure_causes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["op", "split", "model", "outcome", "cause"])
        for tid in sorted(tasks, key=lambda t: (split_label(tasks[t]), tasks[t]["op"])):
            for name, d in (("base Qwen3.5-4B", base), ("KerasOps run 3", r3)):
                c = d[tid]
                w.writerow([tasks[tid]["op"], split_label(tasks[tid]), name, "pass" if c == "passed" else "fail",
                            c.replace(" (rambling)", " (ran out of tokens)")])
    print("visualize/results_failure_causes.csv: 106 rows; counts match the cards")

    before = {r["i"]: r for r in jl(R / "adaptive_pilot_check.jsonl")}
    after = {r["i"]: r for r in jl(R / "adaptive_pilot_check_pathfix.jsonl")}
    fixed = jl(R / "adaptive_pilot_pathfix.jsonl")
    st = lambda r: "code unchanged" if not r["code_changed"] else {"verified": "verified", "rejected": "rejected",
                                                                     "changed_no_reference": "no reference (real Keras row)"}[r["code_check"]]
    with open(ROOT / "visualize/adaptive_data_yield.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "op", "kind", "as_written", "after_path_fix", "function_paths_fixed"])
        for i in sorted(before):
            w.writerow([i, before[i]["op"], before[i]["kind"], st(before[i]), st(after[i]), fixed[i]["path_fixed_calls"]])
    c = collections.Counter((st(before[i]), st(after[i])) for i in before)
    assert c[("verified", "verified")] == 107 and c[("rejected", "verified")] == 124, c
    print("visualize/adaptive_data_yield.csv: 300 rows; 107 -> 231 verified")

    # pilot (Addendum 3) vs run 4-AD (Addendum 6), as written, by row kind: changed-code rewrites that verify
    def tally(path):
        c = collections.Counter((r["kind"], st(r)) for r in jl(path))
        return {k: (c[(k, "verified")], c[(k, "verified")] + c[(k, "rejected")]) for k in ("repair", "decompose", "decompose_ref")}
    rows = []
    for stage, path in (("pilot, old blueprint (300 rows)", R / "adaptive_pilot_check.jsonl"),
                        ("run 4-AD, Keras's layout in the blueprint (2,298 rows)", R / "adaptive_4ad_check.jsonl")):
        for kind, (v, n) in tally(path).items():
            rows.append([stage, kind, v, n - v, n, round(100 * v / n, 1)])
    with open(ROOT / "visualize/adaptive_data_yield_by_stage.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "kind", "verified", "rejected", "checkable", "verified_pct"])
        w.writerows(rows)
    tot = {s: sum(r[2] for r in rows if r[0] == s) for s in {r[0] for r in rows}}
    assert sorted(tot.values()) == [107, 1778], tot
    print("visualize/adaptive_data_yield_by_stage.csv:", tot)


if __name__ == "__main__":
    main()
