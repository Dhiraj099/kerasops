#!/usr/bin/env python3
"""27B tier report (PHASE2B_SCALING_PROTOCOL.md §3 and PHASE2B_ADDENDUM_1.md), from the graded files in runs/.

Primary (pre-registered): the fine-tuned 27B against base Qwen3.6-27B, exact two-sided McNemar.
Control: base 27B with its function paths fixed post hoc (scripts/reference_path_fix.py).
Declared before any 27B answer existed (addendum 1):
  1. failure causes (summarize_results.cause) on the 53 ops for base, paths-fixed base, fine-tuned 27B and run 3;
  2. 2x2 overlap of the fine-tuned 27B with run 3 (strict, genuine, strict + verifier);
  3. AutoScientist's best win rate next to our metrics for every fine-tuned run.
Writes runs/phase2b_report.md and runs/phase2b_report.json.
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "runs"
sys.path.insert(0, str(ROOT / "scripts"))
from final_numbers import paired  # noqa: E402
from op_gate_checks import extract_code_and_spec  # noqa: E402
from op_verifier import native_passthrough  # noqa: E402
from summarize_results import cause  # noqa: E402

EXPOSED = {"logaddexp", "logaddexp2", "arctanh", "tri"}
NAME = {"base27b": "Base Qwen3.6-27B (as asked)", "base27b_pathfix": "Base 27B, paths fixed (post hoc)",
        "r27b": "27B tier (fine-tuned)", "r3": "Run 3 (selected 4B)"}
# AutoScientist best win rates as recorded (RUN_COMPARISON.md, runs/run4ad_adaption_result.json, PHASE2B_LOG.md)
WIN = {"Run 1": 0.6241, "Run 2a": 0.6791, "Run 2b": 0.6383, "Run 3": 0.6602, "Run 4-AD": 0.7343, "27B tier": 0.4268}


def jl(p):
    return [json.loads(line) for line in open(p) if line.strip()]


def main():
    tasks = {t["task_id"]: t for t in jl(ROOT / "data/tasks_eval_v2.jsonl")}
    cq = {k for k, t in tasks.items() if t["split"] == "eval_queue" and t["op"] not in EXPOSED}
    M = {}
    for tag in ("base27b", "base27b_pathfix", "r27b", "r3"):
        strict = {r["task_id"]: bool(r["passed"]) for r in jl(R / f"results_{tag}_ops_strict.jsonl") if r["task_id"] in tasks}
        ops_rows = {r["task_id"]: r for r in jl(R / f"results_{tag}_ops.jsonl") if r["task_id"] in tasks}
        comp = {c["task_id"]: c["raw_output"] for c in jl(R / f"completions_{tag}.jsonl") if c["task_id"] in tasks}
        ver = {r["task_id"]: (r.get("verdict") or r.get("category")) == "ok"
               for r in jl(R / f"verifier_retro_{tag}.jsonl") if r["task_id"] in tasks}
        pt = {k for k, v in strict.items() if v and native_passthrough(extract_code_and_spec(comp[k])[0], tasks[k]["op"])}
        causes = Counter(cause({**ops_rows[k], "passed": strict[k]}, comp[k]) for k in tasks)
        hv = {}
        for split, f in (("v2", f"results_{tag}_hv2.jsonl"), ("v1", f"results_{tag}_heldout.jsonl")):
            if (R / f).exists():
                hv[split] = {r["task_id"]: bool(r["passed"]) for r in jl(R / f) if str(r.get("sample_id", 0)) == "0"}
        M[tag] = {"strict": strict, "genuine": {k: v and k not in pt for k, v in strict.items()}, "verifier": ver,
                  "passthrough": sorted(tasks[k]["op"] for k in pt), "causes": dict(causes), "heldout": hv}
    out = {"models": {}, "primary": {}, "control": {}, "overlap_with_run3": {}, "win_rate_table": []}
    L = ["# 27B tier (Phase 2b): results", "",
         "Pre-registered in `PHASE2B_SCALING_PROTOCOL.md` (deviations in `PHASE2B_LOG.md`: batch 16, two A100s). "
         "Greedy, thinking off, 1,536 new tokens, bf16.", "",
         "| Model | Held-out v2 | Held-out v1 | 53 ops strict | genuine | clean queue (32) | recent gold (17) | verifier accepts | strict + verifier |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for tag, d in M.items():
        s, g, v = d["strict"], d["genuine"], d["verifier"]
        hv2 = f"{sum(d['heldout']['v2'].values())}/103" if "v2" in d["heldout"] else "91/103"
        hv1 = f"{sum(d['heldout']['v1'].values())}/128" if "v1" in d["heldout"] else "-"
        row = {"heldout_v2": hv2, "heldout_v1": hv1, "strict": sum(s.values()), "genuine": sum(g.values()),
               "clean_queue": sum(s[k] for k in cq), "clean_queue_genuine": sum(g[k] for k in cq),
               "recent_gold": sum(s[k] for k in tasks if tasks[k]["split"] == "eval_recent_gold"),
               "verifier": sum(v.values()), "strict_and_verifier": sum(s[k] and v.get(k, False) for k in tasks),
               "passthrough": d["passthrough"], "causes": d["causes"]}
        out["models"][tag] = row
        L.append(f"| {NAME[tag]} | {hv2} | {hv1} | {row['strict']} | {row['genuine']} | {row['clean_queue']} | "
                 f"{row['recent_gold']} | {row['verifier']} | {row['strict_and_verifier']} |")
    L += ["", "Run 3's held-out v2 is from `docs/NUMBERS.md` (91/103); its held-out v1 is from `runs/results_r3_heldout.jsonl`.",
          "", "## Primary (pre-registered): fine-tuned 27B against base 27B", "",
          "| Measure | Base -> fine-tuned | Gained / lost | Exact McNemar p |", "|---|---:|---:|---:|"]

    def cmp(a, b, label, key, sub=None):
        x = {k: v for k, v in M[a][key].items() if sub is None or k in sub}
        y = {k: v for k, v in M[b][key].items() if sub is None or k in sub}
        p = paired(x, y)
        L.append(f"| {label} | {p['a']} -> {p['b']} | +{p['b_only']} / -{p['a_only']} | {p['p_exact_mcnemar']:.2g} |")
        return p
    for lab, key, sub in (("53 ops, strict", "strict", None), ("53 ops, genuine", "genuine", None),
                          ("Clean queue (32), strict", "strict", cq)):
        out["primary"][lab] = cmp("base27b", "r27b", lab, key, sub)
    for split in ("v2", "v1"):
        p = paired(M["base27b"]["heldout"][split], M["r27b"]["heldout"][split])
        out["primary"][f"held-out {split}"] = p
        L.append(f"| Held-out {split} | {p['a']} -> {p['b']} | +{p['b_only']} / -{p['a_only']} | {p['p_exact_mcnemar']:.2g} |")
    L += ["", "## Control (post hoc): fine-tuned 27B against base 27B with paths fixed", "",
          "| Measure | Paths-fixed base -> fine-tuned | Gained / lost | Exact McNemar p |", "|---|---:|---:|---:|"]
    for lab, key, sub in (("53 ops, strict", "strict", None), ("53 ops, genuine", "genuine", None),
                          ("Clean queue (32), strict", "strict", cq)):
        out["control"][lab] = cmp("base27b_pathfix", "r27b", lab, key, sub)
    for split in ("v2", "v1"):
        p = paired(M["base27b_pathfix"]["heldout"][split], M["r27b"]["heldout"][split])
        out["control"][f"held-out {split}"] = p
        L.append(f"| Held-out {split} | {p['a']} -> {p['b']} | +{p['b_only']} / -{p['a_only']} | {p['p_exact_mcnemar']:.2g} |")
    # Declared analysis 1: failure causes
    allc = sorted({c for d in M.values() for c in d["causes"]}, key=lambda c: (c != "passed", c))
    L += ["", "## Declared analysis 1: why the 53 answers fail (`summarize_results.cause`)", "",
          "| Cause | " + " | ".join(NAME[t] for t in M) + " |", "|---|" + "---:|" * len(M)]
    L += [f"| {c} | " + " | ".join(str(M[t]["causes"].get(c, 0)) for t in M) + " |" for c in allc]
    # Declared analysis 2: overlap with run 3
    L += ["", "## Declared analysis 2: fine-tuned 27B against run 3 on the 53 ops (descriptive; different base models)", "",
          "| Measure | Both pass | Only 27B | Only run 3 | Neither | Exact McNemar p |", "|---|---:|---:|---:|---:|---:|"]
    for lab, key in (("strict", "strict"), ("genuine", "genuine"), ("strict + verifier", None)):
        if key:
            a, b = M["r3"][key], M["r27b"][key]
        else:
            a = {k: M["r3"]["strict"][k] and M["r3"]["verifier"].get(k, False) for k in tasks}
            b = {k: M["r27b"]["strict"][k] and M["r27b"]["verifier"].get(k, False) for k in tasks}
        both = sum(a[k] and b[k] for k in tasks); neither = sum(not a[k] and not b[k] for k in tasks)
        p = paired(a, b)
        out["overlap_with_run3"][lab] = {"both": both, "only_27b": p["b_only"], "only_run3": p["a_only"],
                                         "neither": neither, "p": p["p_exact_mcnemar"]}
        L.append(f"| {lab} | {both} | {p['b_only']} | {p['a_only']} | {neither} | {p['p_exact_mcnemar']:.2g} |")
    # Declared analysis 3: win rate next to our metrics
    nums = json.loads((ROOT / "docs/NUMBERS.json").read_text())["models"]
    rows = [(n, WIN[n], f"{nums[n]['heldout_v2'][0]}/103", nums[n]["ops"]["all 53"]["strict"], nums[n]["ops"]["all 53"]["genuine"])
            for n in ("Run 1", "Run 2a", "Run 2b", "Run 3")]
    rows.append(("Run 4-AD", WIN["Run 4-AD"], "92/103", 9, 8))
    rows.append(("27B tier", WIN["27B tier"], out["models"]["r27b"]["heldout_v2"], out["models"]["r27b"]["strict"],
                 out["models"]["r27b"]["genuine"]))
    out["win_rate_table"] = [dict(zip(("run", "win_rate", "heldout_v2", "strict53", "genuine53"), r)) for r in rows]
    L += ["", "## Declared analysis 3: AutoScientist's win rate next to our metrics (6 runs; no correlation claimed)", "",
          "| Run | Best win rate | Held-out v2 | 53 ops strict | genuine |", "|---|---:|---:|---:|---:|"]
    L += [f"| {r[0]} | {r[1]:.4f} | {r[2]} | {r[3]} | {r[4]} |" for r in rows]
    L += ["", "The 27B tier's win rate was measured on rows that include 5,784 general-diversity rows; the others' were not."]
    (R / "phase2b_report.md").write_text("\n".join(L) + "\n")
    (R / "phase2b_report.json").write_text(json.dumps(out, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
