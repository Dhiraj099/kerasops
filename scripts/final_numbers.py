#!/usr/bin/env python3
"""Recompute every number the cards quote, from the raw graded files, into docs/NUMBERS.md (+ .json).

  python3 scripts/final_numbers.py

Sources (all in runs/ unless noted):
  Keras ops, TF-free:  results_<tag>_ops.jsonl      (base 4B: results_base_v2.jsonl + results_base_new.jsonl)
  Keras ops, strict:   results_<tag>_ops_strict.jsonl (TF-referenced image tests merged in; base 4B has no
                       image-op pass, so its strict count equals its TF-free count)
  genuine:             strict pass and the answer's fallback does not call the native op
                       (scripts/op_verifier.native_passthrough on the graded completion)
  held-out v1 / v2:    results_<tag>_heldout.jsonl / results_<tag>_hv2.jsonl
  verified@k:          verified8_report.json      repair@k: repair_report_<tag>.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from op_gate_checks import extract_code_and_spec  # noqa: E402
from op_verifier import native_passthrough  # noqa: E402

EXPOSED = {"logaddexp", "logaddexp2", "arctanh", "tri"}
R = ROOT / "runs"
MODELS = {  # name: (tf-free ops files, strict ops file, completions for the ops, held-out v1, held-out v2)
    "Base 4B": (["results_base_v2.jsonl", "results_base_new.jsonl"], None,
                ["completions_base.jsonl", "completions_base_new.jsonl"], "results_base_heldout.jsonl",
                "results_base4b_hv2.jsonl"),
    "Run 1": (["results_r1_ops.jsonl"], "results_r1_ops_strict.jsonl", ["completions_r1.jsonl"],
              "results_r1_heldout.jsonl", "results_r1_hv2.jsonl"),
    "Run 2a": (["results_r2a_ops.jsonl"], "results_r2a_ops_strict.jsonl", ["completions_r2a.jsonl"],
               "results_r2a_heldout.jsonl", "results_r2a_hv2.jsonl"),
    "Run 3": (["results_r3_ops.jsonl"], "results_r3_ops_strict.jsonl", ["completions_r3.jsonl"],
              "results_r3_heldout.jsonl", "results_r3_hv2.jsonl"),
    "Base 9B": (["results_base9b_ops.jsonl"], "results_base9b_ops_strict.jsonl", ["completions_base9b.jsonl"],
                "results_base9b_heldout.jsonl", "results_base9b_hv2.jsonl"),
    "Run 2b": (["results_r2b_ops.jsonl"], "results_r2b_ops_strict.jsonl", ["completions_r2b.jsonl"],
               "results_r2b_heldout.jsonl", "results_r2b_hv2.jsonl"),
}


def jl(name):
    return [json.loads(line) for line in open(R / name) if line.strip()]


def main():
    tasks = {t["task_id"]: t for t in map(json.loads, open(ROOT / "data/tasks_eval_v2.jsonl"))}
    splits = {
        "clean queue (32)": lambda t: t["split"] == "eval_queue" and t["op"] not in EXPOSED,
        "exposed queue (4)": lambda t: t["split"] == "eval_queue" and t["op"] in EXPOSED,
        "all queue (36)": lambda t: t["split"] == "eval_queue",
        "recent gold (17)": lambda t: t["split"] == "eval_recent_gold",
        "all 53": lambda t: True,
    }
    out = {"models": {}}
    for name, (tf_files, strict_file, comp_files, h1, h2) in MODELS.items():
        tf = {r["task_id"]: r["passed"] for f in tf_files for r in jl(f) if r["task_id"] in tasks}
        strict = ({r["task_id"]: r["passed"] for r in jl(strict_file) if r["task_id"] in tasks}
                  if strict_file else dict(tf))
        assert set(tf) == set(tasks) == set(strict), (name, len(tf), len(strict))
        comp = {}
        for f in comp_files:
            for c in jl(f):
                if c["task_id"] in tasks and int(c.get("sample_id", 0)) == 0:
                    comp[c["task_id"]] = c["raw_output"]
        passthrough = sorted(tid for tid, ok in strict.items() if ok and native_passthrough(
            extract_code_and_spec(comp[tid])[0], tasks[tid]["op"]))
        m = {"ops": {}, "passthrough_passes": passthrough,
             "strict_passes": sorted(t for t, ok in strict.items() if ok)}
        for sname, f in splits.items():
            ids = [tid for tid, t in tasks.items() if f(t)]
            m["ops"][sname] = {"tasks": len(ids), "tf_free": sum(tf[i] for i in ids),
                               "strict": sum(strict[i] for i in ids),
                               "genuine": sum(strict[i] and i not in passthrough for i in ids)}
        shares = []  # descriptive: per op, share of the NumPy Keras tests that ran and passed (0 if none ran)
        for f in tf_files:
            for r in jl(f):
                if r["task_id"] in tasks:
                    b = (r.get("backends") or {}).get("numpy") or {}
                    ran = b.get("passed", 0) + b.get("failed", 0)
                    shares.append(b.get("passed", 0) / ran if ran else 0.0)
        m["mean_numpy_test_share"] = round(100 * sum(shares) / len(shares), 1)
        hv1, hv2 = jl(h1), jl(h2)
        m["heldout_v1"] = [sum(r["passed"] for r in hv1), len(hv1)]
        m["heldout_v2"] = [sum(r["passed"] for r in hv2), len(hv2)]
        out["models"][name] = m
    out["verified_at_k"] = json.load(open(R / "verified8_report.json"))
    out["repair_at_k"] = {t: json.load(open(R / f"repair_report_{t}.json")) for t in ("r3", "base4b")}
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs/NUMBERS.json").write_text(json.dumps(out, indent=1))

    L = ["# Numbers sheet (generated by `scripts/final_numbers.py` from the raw graded files; do not edit)", "",
         "## Greedy pass@1", "",
         "| Model | Held-out v2 | Held-out v1 | " + " | ".join(
             f"{s}: strict / genuine (TF-free)" for s in splits) + " |",
         "|---|---:|---:|" + "---:|" * len(splits)]
    for name, m in out["models"].items():
        cells = [f"{c['strict']} / {c['genuine']} ({c['tf_free']})" for c in m["ops"].values()]
        L.append(f"| {name} | {m['heldout_v2'][0]}/{m['heldout_v2'][1]} | {m['heldout_v1'][0]}/{m['heldout_v1'][1]} | "
                 + " | ".join(cells) + " |")
    L += ["", "Mean share of each Keras op's NumPy tests passed, of those that ran (descriptive, all 53 ops): "
          + "; ".join(f"{n} {m['mean_numpy_test_share']}%" for n, m in out["models"].items())]
    L += ["", "Strict and genuine counts are test-based (Keras's own tests), as pre-registered. Two of run 3's passes",
          "are not right even so: `arccosh` (log2 instead of the natural log; Keras's only arccosh value test uses inputs",
          "<= 1) and `rgb_to_grayscale` (float32 for integer images; Keras's dtype test is float-only). Our verifier",
          "rejects both (`patches/INDEX.md`).", "", "Strict passes and native passthroughs:", ""]
    for name, m in out["models"].items():
        L.append(f"- **{name}:** {', '.join(x.split(':')[1] for x in m['strict_passes']) or 'none'}"
                 + (f" (passthrough: {', '.join(x.split(':')[1] for x in m['passthrough_passes'])})"
                    if m["passthrough_passes"] else ""))
    for title, key, data in (("verified@k (system result)", "verified_at_k", out["verified_at_k"]),
                             ("repair@k (system result)", "repair_at_k", out["repair_at_k"])):
        L += ["", f"## {title}", "", "| Model | k | clean queue | exposed | all queue | recent gold | all 53 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
        for tag, rep in data.items():
            rows = rep["verified_at_k" if key == "verified_at_k" else "repair_at_k"]
            for k, row in rows.items():
                L.append(f"| {tag} | {k} | " + " | ".join(
                    f"{row[s]['strict']}/{row[s]['tasks']} (gen {row[s]['genuine']})"
                    for s in ("clean_queue", "exposed_queue", "all_queue", "recent_gold", "all_53")) + " |")
            acc = rep.get("accepted")
            passed = rep.get("accepted_pass_keras")
            L.append(f"| {tag} | precision | {passed}/{acc} accepted answers pass Keras's tests | | | | |")
    (ROOT / "docs/NUMBERS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
