"""Run 4-AD, step 2 (SELECTION_PROTOCOL_ADDENDUM_6.md, section 3): check Adaptive Data's rows and build the
training set. Nothing here edits Adaptive Data's completions.

  python scripts/build_4ad_data.py prep  --download adaptive_4ad/adapt_output_XXXXXXXX.jsonl --out runs/adaptive_4ad.jsonl
  python scripts/verify_adapted.py --adapted runs/adaptive_4ad.jsonl --out runs/adaptive_4ad_check.jsonl
  python scripts/build_4ad_data.py build --adapted runs/adaptive_4ad.jsonl --check runs/adaptive_4ad_check.jsonl \
      --out data/adaption_sft_4ad.csv

prep: keeps prompt, completion, enhanced_prompt, enhanced_completion; with prompt rephrase off, a missing
      enhanced_prompt is the original prompt (check 1 is reported, not used: training keeps the original prompt).
build: all 2,298 v4 rows, plus (original prompt, Adaptive Data completion) for every row whose completion differs
       from the original and passes checks 2 and 3. Prints the yield and the go / no-go (at least 200 extra rows).
"""
import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_EXTRA = 200


def ws(s):
    return re.sub(r"\s+", " ", s or "").strip()


def prep(a):
    n = filled = 0
    with open(a.out, "w") as out:
        for line in open(a.download):
            r = json.loads(line)
            for k in ("prompt", "completion", "enhanced_completion"):
                if k not in r:
                    sys.exit(f"row {n}: no `{k}` field; fields are {sorted(r)}")
            if not r.get("enhanced_prompt"):
                r["enhanced_prompt"] = r["prompt"]; filled += 1
            out.write(json.dumps({k: r[k] for k in ("prompt", "completion", "enhanced_prompt", "enhanced_completion")}) + "\n")
            n += 1
    print(f"{n} rows -> {a.out} ({filled} had no enhanced_prompt and keep the original)")


def build(a):
    rows = [json.loads(l) for l in open(a.adapted)]
    recs = [json.loads(l) for l in open(a.check)]
    assert len(rows) == len(recs), (len(rows), len(recs))
    with open(ROOT / "data/adaption_sft_v4.csv", newline="") as f:
        v4 = list(csv.DictReader(f))
    assert len(v4) == 2298, len(v4)
    extra, by_kind = [], collections.Counter()
    changed = collections.Counter()
    for r, c in zip(rows, recs):
        if c.get("code_changed"):
            changed[(c.get("kind"), c.get("code_check"))] += 1
        ok = (c.get("matched", True) and not c.get("format_fails")
              and c.get("code_check") in ("verified", "unchanged")
              and ws(r["enhanced_completion"]) != ws(r["completion"]))
        if ok:
            extra.append({"prompt": r["prompt"], "completion": r["enhanced_completion"]})
            by_kind[(c.get("kind"), c.get("code_check"))] += 1
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["prompt", "completion"])
        w.writeheader()
        w.writerows({"prompt": r["prompt"], "completion": r["completion"]} for r in v4)
        w.writerows(extra)
    ver = sum(v for (k, s), v in changed.items() if s == "verified")
    chk = sum(v for (k, s), v in changed.items() if s in ("verified", "rejected"))
    print(f"adapted rows: {len(rows)}; changed code with a reference: {chk}; verified as written: {ver} "
          f"({100 * ver / max(chk, 1):.0f}%; pilot: 107 of 281 = 38%)")
    for kind in ("repair", "decompose", "decompose_ref"):
        v = changed[(kind, "verified")]; t = v + changed[(kind, "rejected")]
        print(f"  {kind}: {v} of {t} verified")
    print(f"prompt integrity (reported, not used): {sum(bool(c.get('prompt_fails')) for c in recs)} rows fail; "
          f"format: {sum(bool(c.get('format_fails')) for c in recs)} rows fail")
    print(f"extra rows: {len(extra)} ({dict(by_kind)}); training set: {len(v4) + len(extra)} rows -> {a.out}")
    print("GO: train run 4-AD" if len(extra) >= MIN_EXTRA else f"NO-GO: fewer than {MIN_EXTRA} extra rows; report the yield")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["prep", "build"])
    p.add_argument("--download"); p.add_argument("--adapted"); p.add_argument("--check"); p.add_argument("--out", required=True)
    a = p.parse_args()
    {"prep": prep, "build": build}[a.step](a)


if __name__ == "__main__":
    main()
