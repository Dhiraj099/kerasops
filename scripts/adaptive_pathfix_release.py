"""POSTHOC_PLAN_2.md part 2: release the Adaptive Data rewrites that pass 4-backend verification only after the
function-path fix, and print the before/after yield used in ADAPTIVE_DATA_STUDY.md.

Inputs (all already in the repo):
  runs/adaptive_pilot_check.jsonl            per-row checks of Adaptive Data's output as written
  runs/adaptive_pilot_check_pathfix.jsonl    the same checks after scripts/reference_path_fix.py (enhanced_completion only)
  runs/adaptive_pilot_pathfix.jsonl          the path-fixed rows (same order as data/adaptive_pilot_831aaf21.jsonl)
Output:
  data/adaptive_pilot_verified_pathfix.jsonl one row per rewrite rejected as written and verified after the fix
"""
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
jl = lambda p: [json.loads(l) for l in open(ROOT / p)]


def state(r):
    return "unchanged" if not r["code_changed"] else r["code_check"]


def main():
    before = {r["i"]: r for r in jl("runs/adaptive_pilot_check.jsonl")}
    after = {r["i"]: r for r in jl("runs/adaptive_pilot_check_pathfix.jsonl")}
    fixed = jl("runs/adaptive_pilot_pathfix.jsonl")
    assert len(before) == len(after) == len(fixed) == 300
    moves = collections.Counter((state(before[i]), state(after[i])) for i in before)
    for k, v in sorted(moves.items()):
        print(f"{k[0]:>22} -> {k[1]:<22} {v}")
    checkable_before = sum(state(r) in ("verified", "rejected") for r in before.values())
    verified_after = sum(state(r) == "verified" for r in after.values())
    print(f"verified: {sum(state(r) == 'verified' for r in before.values())} of {checkable_before} as written; "
          f"{verified_after} after the path fix")
    print("rows passing every check:", sum(r["passes"] for r in before.values()), "->", sum(r["passes"] for r in after.values()))
    for label, rows_ in (("as written", before), ("after", after)):
        by_kind = collections.Counter((rows_[i]["kind"], state(rows_[i])) for i in rows_)
        for kind in ("repair", "decompose", "decompose_ref"):
            v, rj = by_kind[(kind, "verified")], by_kind[(kind, "rejected")]
            print(f"{label}, {kind}: {v} of {v + rj} checkable rewrites verified")
    rows = []
    for i in sorted(after):
        if state(before[i]) == "rejected" and state(after[i]) == "verified":
            f = fixed[i]
            rows.append({"op_name": after[i]["op"], "kind": after[i]["kind"], "source": after[i]["source"],
                         "prompt_integrity_strict_pass": not after[i]["prompt_fails"],
                         "original_prompt": f["prompt"], "original_completion": f["completion"],
                         "adapted_prompt": f["enhanced_prompt"],
                         "adapted_completion_pathfixed": f["enhanced_completion"],
                         "path_fixed_calls": f["path_fixed_calls"]})
    with open(ROOT / "data/adaptive_pilot_verified_pathfix.jsonl", "w") as out:
        for r in rows:
            out.write(json.dumps(r) + "\n")
    print(f"wrote data/adaptive_pilot_verified_pathfix.jsonl: {len(rows)} rows "
          f"({sum(r['prompt_integrity_strict_pass'] for r in rows)} also pass the strict prompt check)")


if __name__ == "__main__":
    main()
