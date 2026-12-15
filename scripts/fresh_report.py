#!/usr/bin/env python3
"""Report for the fresh real-world test (SELECTION_PROTOCOL_ADDENDUM_7.md), from runs/results_fresh_<tag>.jsonl.

Strict = the grader's pass (Gate 1 + every pinned test on numpy, jax, mlx and openvino; no TF-referenced tests
apply). Genuine = strict and not a native passthrough (op_verifier.native_passthrough on the graded code).
Every model whose results exist is reported. Paired tests are exact two-sided McNemar.
Writes runs/fresh_report.md and runs/fresh_report.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "runs"
sys.path.insert(0, str(ROOT / "scripts"))
from final_numbers import MODELS, paired  # noqa: E402
from op_gate_checks import extract_code_and_spec  # noqa: E402
from op_verifier import native_passthrough  # noqa: E402

NAMES = {"base4b": "Base 4B", "r3": "Run 3 (selected)", "r4ad": "Run 4-AD", "r1": "Run 1", "r2a": "Run 2a",
         "base9b": "Base 9B", "r2b": "Run 2b", "ref397b": "397B as asked", "ref397b_pathfix": "397B, paths fixed (post hoc)",
         "base27b": "Base 27B", "base27b_pathfix": "Base 27B, paths fixed (post hoc)", "r27b": "27B tier"}
ORDER = list(NAMES)
# (model, its base); the first row is the pre-registered primary comparison
PAIRS = [("r3", "base4b"), ("r4ad", "base4b"), ("r1", "base4b"), ("r2a", "base4b"), ("r2b", "base9b"),
         ("r27b", "base27b")]
UNNAMED6 = {"isin", "isreal", "kron", "rot90", "searchsorted", "select"}   # never named in run 3's training data


def jl(p):
    return [json.loads(line) for line in open(p) if line.strip()]


def main():
    tasks = {t["task_id"]: t for t in jl(ROOT / "data/tasks_fresh.jsonl")}
    res = {}
    for tag in ORDER:
        f = R / f"results_fresh_{tag}.jsonl"
        if not f.exists():
            continue
        rows = {r["task_id"]: r for r in jl(f) if int(r.get("sample_id", 0)) == 0}
        assert set(rows) == set(tasks), (tag, len(rows))
        comp = {c["task_id"]: c["raw_output"] for c in jl(R / f"completions_fresh_{tag}.jsonl")
                if int(c.get("sample_id", 0)) == 0}
        strict = {t: bool(rows[t]["passed"]) for t in tasks}
        pt = {t for t, ok in strict.items() if ok and native_passthrough(extract_code_and_spec(comp[t])[0], tasks[t]["op"])}
        res[tag] = {"strict": strict, "genuine": {t: ok and t not in pt for t, ok in strict.items()},
                    "passthrough": sorted(pt), "category": {t: rows[t].get("category") for t in tasks}}
    out = {"models": {}, "pairs": [], "pooled_62": None}
    ops = sorted(tasks, key=lambda t: tasks[t]["op"])
    L = ["# Fresh real-world test (addendum 7): 9 ops Keras merged after our Dec 7 pin", "",
         "Graded at Keras master `a228dc2` with each op's pinned tests on numpy, jax, mlx and openvino. "
         "✓ = strict pass, (p) = passes only by calling the native op (not genuine). "
         "select has only 2 tests, so a pass on it is weak evidence.", "",
         "| Op | " + " | ".join(NAMES[t] for t in res) + " |", "|---|" + "---|" * len(res)]
    for t in ops:
        cells = ["✓ (p)" if t in res[m]["passthrough"] else ("✓" if res[m]["strict"][t] else "·") for m in res]
        L.append(f"| {tasks[t]['op']}{'' if tasks[t]['op'] in UNNAMED6 else ' †'} | " + " | ".join(cells) + " |")
    L += ["", "† named (never implemented) in run 3's training data: isneginf and isposinf as native calls, "
          "percentile in docstring text.", "",
          "| Model | Strict (9) | Genuine (9) | Strict (6 never named) | Genuine (6 never named) |", "|---|---:|---:|---:|---:|"]
    for m, d in res.items():
        s6 = sum(d["strict"][t] for t in tasks if tasks[t]["op"] in UNNAMED6)
        g6 = sum(d["genuine"][t] for t in tasks if tasks[t]["op"] in UNNAMED6)
        out["models"][m] = {"name": NAMES[m], "strict": sum(d["strict"].values()), "genuine": sum(d["genuine"].values()),
                            "strict_6": s6, "genuine_6": g6, "passthrough": d["passthrough"],
                            "per_op": {tasks[t]["op"]: d["strict"][t] for t in tasks}}
        L.append(f"| {NAMES[m]} | {sum(d['strict'].values())} | {sum(d['genuine'].values())} | {s6} | {g6} |")
    L += ["", "| Comparison | Strict: base -> model | p | Genuine: base -> model | p |", "|---|---:|---:|---:|---:|"]
    for a, b in PAIRS:
        if a in res and b in res:
            ps, pg = paired(res[b]["strict"], res[a]["strict"]), paired(res[b]["genuine"], res[a]["genuine"])
            out["pairs"].append({"model": a, "base": b, "strict": ps, "genuine": pg})
            L.append(f"| {NAMES[a]} vs {NAMES[b]}{' (primary)' if a == 'r3' else ''} | {ps['a']} -> {ps['b']} "
                     f"(+{ps['b_only']}/-{ps['a_only']}) | {ps['p_exact_mcnemar']:.2g} | {pg['a']} -> {pg['b']} | "
                     f"{pg['p_exact_mcnemar']:.2g} |")
    if "r3" in res and "base4b" in res:   # pre-registered secondary: 53 + 9 = 62 real ops, strict
        t53 = {t["task_id"] for t in jl(ROOT / "data/tasks_eval_v2.jsonl")}
        def strict53(name):
            tf_files, strict_file = MODELS[name][0], MODELS[name][1]
            src = [strict_file] if strict_file else tf_files
            return {r["task_id"]: bool(r["passed"]) for f in src for r in jl(R / f) if r["task_id"] in t53}
        b62 = {**strict53("Base 4B"), **res["base4b"]["strict"]}
        r62 = {**strict53("Run 3"), **res["r3"]["strict"]}
        p62 = paired(b62, r62)
        out["pooled_62"] = p62
        L += ["", f"Pooled, 53 + 9 = 62 real Keras ops (pre-registered secondary): base 4B {p62['a']} -> run 3 "
              f"{p62['b']} (+{p62['b_only']}/-{p62['a_only']}), exact McNemar p = {p62['p_exact_mcnemar']:.2g}."]
    L += ["", "Power, stated before any answer existed: with 9 ops, p < 0.05 needs at least 6 discordant pairs all "
          "one way; a smaller gain is not called significant."]
    (R / "fresh_report.md").write_text("\n".join(L) + "\n")
    (R / "fresh_report.json").write_text(json.dumps(out, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
