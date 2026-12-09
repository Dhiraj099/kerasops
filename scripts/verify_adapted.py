"""Check Adaptive Data's adapted rows against the original verified v4 rows (Addendum 3, section 2).

For each adapted row (columns prompt, completion = original; enhanced_prompt, enhanced_completion = adapted):
  1. prompt integrity: the enhanced prompt keeps the exact helper signature, the target module path, every
     backticked span of the original's hard rules and Behavior/Arguments/Returns text, the NumPy reference
     block (decompose_ref rows), the failing code and the verifier report (repair rows), and the output
     format instruction (<spec> + one python block);
  2. completion: code unchanged (whitespace-normalised) passes; changed code must pass Gate 1 + Gates 2-5 on
     numpy/jax/mlx/openvino against the original task's verified reference (synth_build.run_backend);
     rows without a catalog reference (real Keras gold rows) pass only if the code is unchanged;
  3. format: the enhanced completion is a <spec> block then exactly one python block, no top-level imports.
A row failing any check falls back to its original v4 row.

  python verify_adapted.py --adapted adapted.jsonl --out ../runs/adaptive_pilot_check.jsonl
"""
import argparse
import collections
import importlib
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from op_gate_checks import extract_code_and_spec  # noqa: E402

CATALOGS = (["synth_catalog_seed", "synth_templates"] + [f"synth_catalog_gemini_{i}" for i in range(1, 9)]
            + ["synth_catalog_v4_gemini9"])
CODE_RE = re.compile(r"```python\s*\n(.*?)```", re.S)
TICK_RE = re.compile(r"`([^`\n]+)`")


def norm(s):
    s = s.replace("**", "").replace("’", "'")
    s = re.sub(r"(?m)^\s*>\s?", "", s)
    return re.sub(r"\s+", " ", s).strip()


def code_norm(c):
    return "\n".join(l.rstrip() for l in c.strip().splitlines() if l.strip())


def section(prompt, start, ends):
    i = prompt.find(start)
    if i < 0:
        return ""
    j = min([k for k in (prompt.find(e, i + len(start)) for e in ends) if k > 0] or [len(prompt)])
    return prompt[i + len(start):j]


def prompt_checks(orig, enh, kind):
    fails = []
    E = norm(enh)
    m = re.search(r"Signature: `(def [^`]+)`", orig)
    if m and norm(m.group(1)) not in E:
        fails.append("signature")
    m = re.search(r"Target module: `([^`]+)`", orig)
    if m and m.group(1) not in enh:
        fails.append("module_path")
    rules = section(orig, "Hard rules:", ["Target module:"])
    miss = [t for t in TICK_RE.findall(rules) if norm(t) not in E]
    if miss:
        fails.append(f"hard_rules_spans_missing:{miss[:3]}")
    behav = section(orig, "Behavior:", ["Reference (", "A previous attempt", "Write the", "Examples:"])
    miss = [t for t in TICK_RE.findall(behav) if norm(t) not in E]
    if miss:
        fails.append(f"behavior_spans_missing:{miss[:3]}")
    ret = re.search(r"Returns:\s*\n(.*?)(?:\n\s*\n|$)", behav, re.S)
    if ret and norm(ret.group(1)).rstrip(".") not in E:
        fails.append("returns_text")
    if "Reference (" in orig:
        ref = CODE_RE.findall(section(orig, "Reference (", ["Write the", "A previous attempt"]))
        if ref and not any(code_norm(ref[0]) == code_norm(c) for c in CODE_RE.findall(enh)):
            fails.append("reference_block")
    if "A previous attempt" in orig:
        wrong = CODE_RE.findall(section(orig, "A previous attempt", ["Verifier report:"]))
        if wrong and not any(code_norm(wrong[0]) == code_norm(c) for c in CODE_RE.findall(enh)):
            fails.append("failing_code")
        rep = re.search(r"Verifier report: (.*)", orig)
        if rep and norm(rep.group(1).replace("`", "")) not in norm(enh.replace("`", "")):
            fails.append("verifier_report")
    if "<spec>" not in enh or "python" not in enh:
        fails.append("output_format_instruction")
    return fails


def completion_format(c):
    m = re.search(r"<spec>.*?</spec>", c, re.S)
    blocks = CODE_RE.findall(c)
    fails = []
    if not m:
        fails.append("no_spec_block")
    if len(blocks) != 1:
        fails.append(f"python_blocks={len(blocks)}")
    elif re.search(r"(?m)^(import |from \S+ import )", blocks[0]):
        fails.append("top_level_import")
    if m and blocks and c.find("```python") < m.end():
        fails.append("code_before_spec")
    return fails


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapted", required=True)
    p.add_argument("--v4", default=str(HERE.parent / "data" / "sft_full_v4.jsonl"))
    p.add_argument("--out", required=True)
    p.add_argument("--backends", default="numpy,jax,mlx,openvino")
    p.add_argument("--python", default=os.environ.get("KOPS_PYTHON", sys.executable))
    a = p.parse_args()
    v4 = {(r["prompt"], r["completion"]): r for r in map(json.loads, open(a.v4))}
    cat = {}
    for c in CATALOGS:
        for t in importlib.import_module(c).TASKS:
            cat.setdefault(t["name"], t)
    rows = [json.loads(l) for l in open(a.adapted)]
    recs, jobs = [], []
    for i, r in enumerate(rows):
        o = v4.get((r["prompt"], r["completion"]))
        rec = {"i": i, "op": o and o["op_name"], "kind": o and o["kind"], "source": o and o["source"]}
        if o is None:
            rec.update(matched=False, fails=["no_matching_v4_row"])
            recs.append(rec); continue
        pf = prompt_checks(r["prompt"], r["enhanced_prompt"], o["kind"])
        ff = completion_format(r["enhanced_completion"])
        oc, _ = extract_code_and_spec(r["completion"])
        ec, _ = extract_code_and_spec(r["enhanced_completion"])
        changed = code_norm(oc) != code_norm(ec)
        rec.update(prompt_fails=pf, format_fails=ff, code_changed=changed,
                   spec_changed=norm((re.search(r"<spec>(.*?)</spec>", r["completion"], re.S) or [None, ""])[1]
                                     if "<spec>" in r["completion"] else "")
                   != norm((re.search(r"<spec>(.*?)</spec>", r["enhanced_completion"], re.S) or [None, ""])[1]
                           if "<spec>" in r["enhanced_completion"] else ""))
        if changed:
            t = cat.get(o["op_name"])
            if t is None:
                rec["code_check"] = "changed_no_reference"
            else:
                job = {k: t[k] for k in ("name", "module", "signature", "ref", "arity", "domain",
                                         "differentiable", "float_output")}
                job.update(attempt=f"row{i}", code=ec, source=r["enhanced_completion"], native_code=t["code"])
                jobs.append(job)
                rec["code_check"] = "pending"
        else:
            rec["code_check"] = "unchanged"
        recs.append(rec)
    if jobs:
        from synth_build import run_backend
        per = collections.defaultdict(dict)
        for b in a.backends.split(","):
            for res in run_backend(b, jobs, a.python):
                per[res["attempt"]][b] = res
        for rec in recs:
            if rec.get("code_check") == "pending":
                res = per.get(f"row{rec['i']}", {})
                ok = len(res) == len(a.backends.split(",")) and all(x["passed"] for x in res.values())
                bad = next((x for x in res.values() if not x["passed"]), None)
                rec["code_check"] = "verified" if ok else "rejected"
                if bad:
                    rec["code_check_detail"] = f"{bad['failure_category']}: {bad['details'][:1]}"
    for rec in recs:
        code_ok = rec.get("code_check") in ("unchanged", "verified")
        rec["passes"] = bool(rec.get("matched", True) and not rec.get("prompt_fails") and not rec.get("format_fails") and code_ok)
    with open(a.out, "w") as f:
        for rec in recs:
            f.write(json.dumps(rec) + "\n")
    n = len(recs)
    pf = sum(bool(r.get("prompt_fails")) for r in recs)
    ff = sum(bool(r.get("format_fails")) for r in recs)
    chg = [r for r in recs if r.get("code_changed")]
    ver = sum(r["code_check"] == "verified" for r in chg)
    summary = {
        "rows": n,
        "prompt_integrity_fail": pf, "completion_format_fail": ff,
        "checks_1_or_3_fail": sum(bool(r.get("prompt_fails") or r.get("format_fails")) for r in recs),
        "code_changed": len(chg), "code_changed_verified": ver,
        "code_changed_rejected": sum(r["code_check"] == "rejected" for r in chg),
        "code_changed_no_reference": sum(r["code_check"] == "changed_no_reference" for r in chg),
        "spec_text_changed": sum(bool(r.get("spec_changed")) for r in recs),
        "rows_passing_all": sum(r["passes"] for r in recs),
        "prompt_fail_reasons": dict(collections.Counter(f.split(":")[0] for r in recs for f in r.get("prompt_fails", []))),
        "format_fail_reasons": dict(collections.Counter(f.split("=")[0] for r in recs for f in r.get("format_fails", []))),
        "rejected_categories": dict(collections.Counter(r.get("code_check_detail", "").split(":")[0] for r in chg if r["code_check"] == "rejected")),
    }
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
