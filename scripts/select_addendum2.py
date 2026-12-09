"""Addendum 2, section 3: choose between run 2a and run 3 on held-out v2 (greedy pass@1, 5 gates x 4 backends).

Tie-break: the Adaption win rate (caveat: each run's win rate is on its own data split). Must run before
any run 3 Keras-op result exists; it refuses if one does. Writes SELECTION_RESULT_2.md.

  python select_addendum2.py --r2a ../runs/results_r2a_hv2.jsonl --r3 ../runs/results_r3_hv2.jsonl
"""
import argparse
import datetime
import glob
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WIN = {"r2a": 0.6791, "r3": 0.6602}


def score(path):
    rows = [json.loads(l) for l in open(path)]
    assert all(r["split"] == "eval_heldout_v2" for r in rows), f"{path}: not held-out v2 results"
    ids = {r["task_id"] for r in rows}
    assert len(ids) == len(rows) == 103, f"{path}: expected 103 held-out v2 tasks, got {len(rows)}"
    return sum(r["passed"] for r in rows), len(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--r2a", required=True)
    p.add_argument("--r3", required=True)
    p.add_argument("--out", default=str(ROOT / "SELECTION_RESULT_2.md"))
    a = p.parse_args()
    leaked = [f for f in glob.glob(str(ROOT / "runs" / "results_r3_ops*")) + glob.glob(str(ROOT / "runs" / "tf_reference_check_r3*"))]
    if leaked:
        raise SystemExit(f"run 3 Keras-op results already exist ({leaked}); addendum 2 requires selecting before them")
    s2a, n = score(a.r2a)
    s3, _ = score(a.r3)
    if s3 != s2a:
        winner, why = ("r3" if s3 > s2a else "r2a"), "held-out v2 greedy pass@1"
    else:
        winner, why = ("r3" if WIN["r3"] > WIN["r2a"] else "r2a"), "tie on held-out v2; Adaption win rate (different data splits)"
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    now = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    name = {"r2a": "run 2a (40f3b0b4, v3)", "r3": "run 3 (ac601297, v4)"}
    md = f"""# Selection result 2 (addendum 2, section 3): run 2a vs run 3

Decided {now}, at commit `{head}`, from held-out v2 only, **before any run 3 Keras-op result existed**
(this script refuses to run if one does).

| Model | Held-out v2 greedy pass@1 (5 gates x 4 backends) | Adaption win rate (tie-break only) |
|---|---:|---:|
| Run 2a (4B, v3) | {s2a}/{n} = {s2a / n:.1%} | {WIN['r2a']} |
| Run 3 (4B, v4) | {s3}/{n} = {s3 / n:.1%} | {WIN['r3']} |

**Selected: {name[winner]}** ({why}).

- If run 3 is not selected, run 2a stays the released model even if run 3 scores higher on the Keras ops
  (rule 4 of the original protocol: reported, not acted on).
- Run 3's Keras-op results, its held-out v1 (diagnostic) results and verified@8 are graded after this file
  is committed.
"""
    Path(a.out).write_text(md)
    print(md)


if __name__ == "__main__":
    main()
