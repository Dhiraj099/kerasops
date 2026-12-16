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
import math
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


def wilson(k, n, z=1.96):
    """Wilson score 95% interval, in percent."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def paired(a, b):
    """a, b: {task_id: passed}. Returns counts and the exact McNemar p for b vs a."""
    assert set(a) == set(b)
    only_b = sum(1 for t in a if b[t] and not a[t])
    only_a = sum(1 for t in a if a[t] and not b[t])
    return {"n": len(a), "a": sum(a.values()), "b": sum(b.values()), "b_only": only_b, "a_only": only_a,
            "p_exact_mcnemar": float(f"{mcnemar_exact(only_b, only_a):.3g}")}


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
    per_task = {}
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
        per_task[name] = {"strict": strict, "hv2": {r["task_id"]: r["passed"] for r in hv2}}
        m["heldout_v1"] = [sum(r["passed"] for r in hv1), len(hv1)]
        m["heldout_v2"] = [sum(r["passed"] for r in hv2), len(hv2)]
        out["models"][name] = m
    out["verified_at_k"] = json.load(open(R / "verified8_report.json"))
    # Uncertainty for the headline comparison (base 4B vs run 3): Wilson 95% intervals and exact paired McNemar tests
    b4, r3 = per_task["Base 4B"], per_task["Run 3"]
    clean = [tid for tid, t in tasks.items() if splits["clean queue (32)"](t)]
    v8 = out["verified_at_k"]["r3"]["verified_at_k"]["8"]
    st = {"heldout_v2": {"base4b": [b4_k := sum(b4["hv2"].values()), len(b4["hv2"]), wilson(b4_k, len(b4["hv2"]))],
                         "r3": [r3_k := sum(r3["hv2"].values()), len(r3["hv2"]), wilson(r3_k, len(r3["hv2"]))],
                         "paired": paired(b4["hv2"], r3["hv2"])},
          "all53_strict": {"base4b": [k1 := sum(b4["strict"].values()), 53, wilson(k1, 53)],
                           "r3": [k2 := sum(r3["strict"].values()), 53, wilson(k2, 53)],
                           "paired": paired(b4["strict"], r3["strict"])},
          "clean32_strict_r3": [k3 := sum(r3["strict"][t] for t in clean), 32, wilson(k3, 32)],
          "clean32_strict_paired": paired({t: b4["strict"][t] for t in clean}, {t: r3["strict"][t] for t in clean}),
          "clean32_strict_base4b": [k0 := sum(b4["strict"][t] for t in clean), 32, wilson(k0, 32)],
          "clean32_verified8_r3": [k4 := v8["clean_queue"]["strict"] if "clean_queue" in v8 else None, 32,
                                   wilson(k4, 32) if k4 is not None else None],
          "verified8_all53_r3": [v8["all_53"]["strict"], 53, wilson(v8["all_53"]["strict"], 53)],
          "verified8_precision_r3": [out["verified_at_k"]["r3"]["accepted_pass_keras"],
                                     out["verified_at_k"]["r3"]["accepted"],
                                     wilson(out["verified_at_k"]["r3"]["accepted_pass_keras"],
                                            out["verified_at_k"]["r3"]["accepted"])]}
    # the same 53-op comparison, counting only genuine passes, and only passes the frozen verifier also accepts
    gen = {n: {t: ok and t not in out["models"][n]["passthrough_passes"] for t, ok in per_task[n]["strict"].items()}
           for n in ("Base 4B", "Run 3")}
    st["all53_genuine_paired"] = paired(gen["Base 4B"], gen["Run 3"])
    vb, vr = verifier_ok("base4b"), verifier_ok("r3")
    st["all53_strict_and_verifier_paired"] = paired({t: ok and vb[t] for t, ok in b4["strict"].items()},
                                                    {t: ok and vr[t] for t, ok in r3["strict"].items()})
    v8p = {t: set(out["verified_at_k"][t]["passing_ops"]) for t in ("base4b", "r3")}
    st["verified8_all53_paired"] = paired({t: t in v8p["base4b"] for t in tasks}, {t: t in v8p["r3"] for t in tasks})
    st["clean32_verified8_paired"] = paired({t: t in v8p["base4b"] for t in clean}, {t: t in v8p["r3"] for t in clean})
    # every pair of trained runs on both held-out sets (exact McNemar)
    runs = ["Run 1", "Run 2a", "Run 2b", "Run 3"]
    pairs = []
    for i, a in enumerate(runs):
        for b in runs[i + 1:]:
            h1a = {r["task_id"]: r["passed"] for r in jl(MODELS[a][3])}
            h1b = {r["task_id"]: r["passed"] for r in jl(MODELS[b][3])}
            pairs.append({"a": a, "b": b, "heldout_v1": paired(h1a, h1b),
                          "heldout_v2": paired(per_task[a]["hv2"], per_task[b]["hv2"])})
    st["trained_run_pairs"] = pairs
    st["trained_run_pairs_min_p"] = min(min(x["heldout_v1"]["p_exact_mcnemar"], x["heldout_v2"]["p_exact_mcnemar"])
                                        for x in pairs)
    out["uncertainty"] = st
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
    L += ["", "## Uncertainty: base 4B vs run 3 (Wilson 95% intervals; exact paired McNemar tests)", ""]
    for key, label in (("heldout_v2", "Held-out v2"), ("all53_strict", "All 53 Keras ops, strict")):
        u = st[key]; pr = u["paired"]
        L.append(f"- **{label}:** base {u['base4b'][0]}/{u['base4b'][1]} ({u['base4b'][2][0]}-{u['base4b'][2][1]}%) -> "
                 f"run 3 {u['r3'][0]}/{u['r3'][1]} ({u['r3'][2][0]}-{u['r3'][2][1]}%); "
                 f"{pr['b_only']} tasks pass only with run 3, {pr['a_only']} only with base; p = {pr['p_exact_mcnemar']:.2g}")
    for key, label in (("all53_genuine_paired", "All 53 Keras ops, genuine passes only"),
                       ("all53_strict_and_verifier_paired", "All 53 Keras ops, passes the verifier also accepts"),
                       ("clean32_strict_paired", "Clean queue (32), strict"),
                       ("verified8_all53_paired", "All 53 Keras ops, verified@8 system (base 4B with the same system)"),
                       ("clean32_verified8_paired", "Clean queue (32), verified@8 system (a separate system result, not the headline)")):
        pr = st[key]
        L.append(f"- **{label}:** base {pr['a']} -> run 3 {pr['b']}; {pr['b_only']} only with run 3, {pr['a_only']} only "
                 f"with base; p = {pr['p_exact_mcnemar']:.2g}")
    L.append(f"- **Trained runs against each other** (runs 1, 2a, 2b, 3; all 6 pairs on held-out v1 and v2): smallest "
             f"p = {st['trained_run_pairs_min_p']:.2g}, so no pair differs significantly.")
    for key, label in (("clean32_strict_r3", "Run 3, clean queue, strict"), ("verified8_all53_r3", "Run 3 + verified@8, all 53"),
                       ("verified8_precision_r3", "Run 3 + verified@8, accepted answers that pass Keras's tests")):
        k, n, ci = st[key]
        L.append(f"- **{label}:** {k}/{n} ({ci[0]}-{ci[1]}%)")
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
    # Replication: every fine-tuned run against its own base model on all 53 Keras ops (exact McNemar), strict and
    # genuine (strict minus native passthroughs). Descriptive; no selection uses it. Run 4-AD (addendum 6) is
    # included when its results exist; its passthroughs are computed here the same way as for the other models.
    runs = [(n, "Base 9B" if "2b" in n else "Base 4B", per_task[n]["strict"], set(out["models"][n]["passthrough_passes"]))
            for n in ("Run 1", "Run 2a", "Run 3", "Run 2b")]
    if (R / "results_r4ad_ops_strict.jsonl").exists():
        st4 = {r["task_id"]: r["passed"] for r in jl("results_r4ad_ops_strict.jsonl") if r["task_id"] in tasks}
        c4 = {c["task_id"]: c["raw_output"] for c in jl("completions_r4ad.jsonl") if c["task_id"] in tasks}
        pt4 = {t for t, ok in st4.items() if ok and native_passthrough(extract_code_and_spec(c4[t])[0], tasks[t]["op"])}
        runs.append(("Run 4-AD", "Base 4B", st4, pt4))
    # 27B tier (PHASE2B_SCALING_PROTOCOL.md) against base Qwen3.6-27B, both graded like run 4-AD.
    BASE_EXTRA = {}
    if (R / "results_r27b_ops_strict.jsonl").exists() and (R / "results_base27b_ops_strict.jsonl").exists():
        def _st_pt(tag):
            st_ = {r["task_id"]: r["passed"] for r in jl(f"results_{tag}_ops_strict.jsonl") if r["task_id"] in tasks}
            cc = {c["task_id"]: c["raw_output"] for c in jl(f"completions_{tag}.jsonl") if c["task_id"] in tasks}
            return st_, {t for t, ok in st_.items() if ok and native_passthrough(extract_code_and_spec(cc[t])[0], tasks[t]["op"])}
        BASE_EXTRA["Base 27B"] = _st_pt("base27b")
        runs.append(("27B tier", "Base 27B") + _st_pt("r27b"))
    DATA_VERSION = {"Run 1": "v2", "Run 2a": "v3", "Run 2b": "v3", "Run 3": "v4", "Run 4-AD": "v4 + Adaptive Data",
                    "27B tier": "v4 + Adaptive Data + 5,784 general rows"}
    rep_rows = []
    for name, base, st_, pt in runs:
        if base in BASE_EXTRA:
            bst, bpt = BASE_EXTRA[base][0], set(BASE_EXTRA[base][1])
        else:
            bst, bpt = per_task[base]["strict"], set(out["models"][base]["passthrough_passes"])
        pr = paired(bst, st_)
        g_run = {t: ok and t not in pt for t, ok in st_.items()}
        g_base = {t: ok and t not in bpt for t, ok in bst.items()}
        prg = paired(g_base, g_run)
        lost = sum(bst[t] and not st_[t] for t in tasks)
        rep_rows.append({"run": name, "data": DATA_VERSION[name], "base": base,
                         "base_strict": sum(bst.values()), "run_strict": sum(st_.values()),
                         "gained": pr["b_only"], "lost": lost, "p_exact_mcnemar": pr["p_exact_mcnemar"],
                         "base_genuine": sum(g_base.values()), "run_genuine": sum(g_run.values()),
                         "p_exact_mcnemar_genuine": prg["p_exact_mcnemar"], "passthrough_passes": sorted(pt)})
    out["uncertainty"]["every_run_vs_base_all53"] = rep_rows
    L += ["", "## Every fine-tuned run against its own base model (all 53 Keras ops; descriptive)", "",
          "| Run | Data | Base | Strict: base -> run | Lost | p (strict) | Genuine: base -> run | p (genuine) |",
          "|---|---|---|---:|---:|---:|---:|---:|"]
    L += [f"| {r['run']} | {r['data']} | {r['base']} | {r['base_strict']} -> {r['run_strict']} | {r['lost']} | "
          f"{r['p_exact_mcnemar']:.2g} | {r['base_genuine']} -> {r['run_genuine']} | {r['p_exact_mcnemar_genuine']:.2g} |"
          for r in rep_rows]
    bonf = 0.05 / len(rep_rows)
    n_bonf = sum(r["p_exact_mcnemar"] < bonf for r in rep_rows)
    L += ["", f"Exact two-sided McNemar. Largest strict p over the {len(rep_rows)} runs: "
          f"{max(r['p_exact_mcnemar'] for r in rep_rows):.2g}; {n_bonf} of {len(rep_rows)} are below the Bonferroni "
          f"threshold for {len(rep_rows)} runs (0.05/{len(rep_rows)} = {bonf:.2g}). "
          "The runs share the same 53 ops, overlapping training data and, for 4 of them, the same "
          "base model, so they show consistency across training runs; they are not independent replications."]
    # Fresh test (SELECTION_PROTOCOL_ADDENDUM_7.md), recomputed by scripts/fresh_report.py from runs/results_fresh_*.
    if (R / "fresh_report.json").exists():
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "scripts/fresh_report.py")], check=True, capture_output=True)
        fr = json.loads((R / "fresh_report.json").read_text())
        out["fresh_test"] = fr
        L += ["", "## Fresh test: 9 ops Keras merged after our Dec 7 pin (addendum 7; pre-registered)", "",
              "| Model | Strict (9) | Genuine (9) | Native passthroughs |", "|---|---:|---:|---|"]
        L += [f"| {m['name']} | {m['strict']} | {m['genuine']} | {', '.join(p.split(':')[1] for p in m['passthrough']) or '-'} |"
              for m in fr["models"].values()]
        L += [""] + [f"- {p['model']} vs {p['base']}: strict {p['strict']['a']} -> {p['strict']['b']} "
                     f"(p = {p['strict']['p_exact_mcnemar']:.2g}); genuine {p['genuine']['a']} -> {p['genuine']['b']} "
                     f"(p = {p['genuine']['p_exact_mcnemar']:.2g})" for p in fr["pairs"]]
        if fr.get("pooled_62"):
            q = fr["pooled_62"]
            L += [f"- Pooled 53 + 9 = 62 ops, run 3 vs base 4B (pre-registered secondary): {q['a']} -> {q['b']} "
                  f"(p = {q['p_exact_mcnemar']:.2g})"]
    (ROOT / "docs/NUMBERS.md").write_text("\n".join(L) + "\n")
    (ROOT / "docs/NUMBERS.json").write_text(json.dumps(out, indent=1))
    print("\n".join(L))
    write_bench(out, tasks, per_task)


TAGS = {"Base 4B": "base4b", "Run 1": "r1", "Run 2a": "r2a", "Run 3": "r3", "Base 9B": "base9b", "Run 2b": "r2b"}
NOTES = {"Base 4B": "base model", "Base 9B": "base model", "Run 1": "data v2", "Run 2a": "data v3",
         "Run 2b": "data v3", "Run 3": "data v4; **selected** by the pre-registered rule (held-out v2, against run 2a)"}


def verifier_ok(tag):
    """{task_id: the frozen verifier accepts the greedy answer} from runs/verifier_retro_<tag>.jsonl."""
    f = R / f"verifier_retro_{tag}.jsonl"
    if not f.exists():
        return None
    return {r["task_id"]: bool(r["gate1"]["passed"] and r["backends"] and all(v["passed"] for v in r["backends"].values()))
            for r in jl(f.name)}


def write_bench(out, tasks, per_task):
    """docs/KERASOPS_BENCH.md: the benchmark page and its leaderboard, from the same raw files as NUMBERS.md."""
    rows = []
    for name, m in out["models"].items():
        v = verifier_ok(TAGS[name])
        strict = per_task[name]["strict"]
        both = sum(strict[t] and v.get(t, False) for t in strict) if v else None
        a = m["ops"]["all 53"]
        rows.append((name, NOTES[name], m["heldout_v2"], m["heldout_v1"], a["strict"], a["genuine"], both))
    def ref_row(label, note, tag, strict_file, hv2_file, comp_file, hv1_file=None):
        """Large-model reference rows (addendum 5): as asked, and with function paths fixed (post hoc)."""
        if not ((R / strict_file).exists() and (R / hv2_file).exists() and (R / comp_file).exists()):
            return None
        strict = {r["task_id"]: r["passed"] for r in jl(strict_file) if r["task_id"] in tasks}
        answers = {c["task_id"]: c["raw_output"] for c in jl(comp_file)}
        pt = {t for t, ok in strict.items() if ok and native_passthrough(extract_code_and_spec(answers[t])[0], tasks[t]["op"])}
        gen = {t: ok and t not in pt for t, ok in strict.items()}
        v = verifier_ok(tag)
        both = {t: ok and v.get(t, False) for t, ok in strict.items()} if v else None
        hv2 = {r["task_id"]: r["passed"] for r in jl(hv2_file)}
        r3 = per_task["Run 3"]
        r3_gen = {t: ok and t not in out["models"]["Run 3"]["passthrough_passes"] for t, ok in r3["strict"].items()}
        vr3 = verifier_ok("r3")
        clean = [t for t, x in tasks.items() if x["split"] == "eval_queue" and x["op"] not in EXPOSED]
        rec = {"label": label, "heldout_v2": [sum(hv2.values()), len(hv2)], "all53_strict": sum(strict.values()),
               "all53_genuine": sum(gen.values()), "all53_strict_and_verifier": sum(both.values()) if both else None,
               "clean32_strict": sum(strict[t] for t in clean),
               "strict_passes": sorted(t.split(":")[1] for t, ok in strict.items() if ok),
               "vs_run3_heldout_v2": paired(r3["hv2"], hv2),
               "vs_run3_all53_strict": paired(r3["strict"], strict),
               "vs_run3_all53_genuine": paired(r3_gen, gen)}
        if both:
            rec["vs_run3_all53_strict_and_verifier"] = paired({t: ok and vr3[t] for t, ok in r3["strict"].items()}, both)
        rec["clean32_genuine"] = sum(gen[t] for t in clean)
        rec["vs_run3_clean32_strict"] = paired({t: r3["strict"][t] for t in clean}, {t: strict[t] for t in clean})
        if hv1_file and (R / hv1_file).exists():
            hv1 = {r["task_id"]: r["passed"] for r in jl(hv1_file)}
            r3hv1 = {r["task_id"]: r["passed"] for r in jl(MODELS["Run 3"][3])}
            rec["heldout_v1"] = [sum(hv1.values()), len(hv1)]
            rec["vs_run3_heldout_v1"] = paired(r3hv1, hv1)
        return rec, (label, note, rec["heldout_v2"], rec.get("heldout_v1"), rec["all53_strict"], rec["all53_genuine"],
                     rec["all53_strict_and_verifier"])

    comp = sorted(p.name for p in R.glob("completions_ref_*.jsonl") if "pathfix" not in p.name)
    refs = []
    if comp:
        model = json.loads(open(R / comp[0]).readline())["model"]
        for args in ((f"Reference: {model}, as asked", "untuned 397B-parameter mixture of experts; pre-registered, descriptive (addendum 5)", "ref",
                      "results_ref_ops_strict.jsonl", "results_ref_hv2.jsonl", comp[0]),
                     (f"Reference: {model}, function paths fixed afterwards (post hoc, not pre-registered)", "descriptive (`REFERENCE_RESULT.md`)",
                      "ref_pathfix", "results_ref_pathfix_ops_strict.jsonl", "results_ref_pathfix_hv2.jsonl",
                      "completions_ref_pathfix.jsonl")):
            got = ref_row(*args)
            if got:
                refs.append(got[0]); rows.append(got[1])
    # SELECTION_PROTOCOL_ADDENDUM_6.md: run 4-AD, the Adaptive Data ablation (pre-registered; never a selection candidate)
    got = ref_row("Run 4-AD: run 3's data + 1,918 checked Adaptive Data rewrites (Addendum 6; ablation)",
                  "pre-registered ablation (`SELECTION_PROTOCOL_ADDENDUM_6.md`): Adaptive Data in training; run 3 stays the released model",
                  "r4ad", "results_r4ad_ops_strict.jsonl", "results_r4ad_hv2.jsonl", "completions_r4ad.jsonl",
                  "results_r4ad_heldout.jsonl")
    if got:
        refs.append(got[0]); rows.append(got[1])
    # POSTHOC_PLAN_2.md: the base 4B with the same function-path fix (post hoc, descriptive)
    got = ref_row("Base Qwen3.5-4B, function paths fixed afterwards (post hoc, not pre-registered)",
                  "descriptive (`POSTHOC_PLAN_2.md`): how much of run 3's gain is only knowing where functions live",
                  "base4b_pathfix", "results_base4b_pathfix_ops_strict.jsonl", "results_base4b_pathfix_hv2.jsonl",
                  "completions_base4b_pathfix.jsonl")
    if got:
        refs.append(got[0]); rows.append(got[1])
    if refs:
        out["reference"] = refs
        (ROOT / "docs/NUMBERS.json").write_text(json.dumps(out, indent=1))
        N = ["", "## Large-model reference (addendum 5), run 4-AD (addendum 6) and base 4B with paths fixed (post-hoc plan 2); descriptive", "",
             "Paired comparisons are run 3 against each row (exact McNemar; 'r3 only' / 'ref only' = that row only).", ""]
        for rec in refs:
            pp = lambda k: (f"{rec[k]['a_only']} r3 only / {rec[k]['b_only']} ref only, p = {rec[k]['p_exact_mcnemar']:.2g}"
                            if k in rec else "–")
            N.append(f"- **{rec['label']}:** held-out v2 {rec['heldout_v2'][0]}/{rec['heldout_v2'][1]} ({pp('vs_run3_heldout_v2')}); "
                     f"53 ops strict {rec['all53_strict']} ({pp('vs_run3_all53_strict')}), genuine {rec['all53_genuine']} "
                     f"({pp('vs_run3_all53_genuine')}), strict + verifier {rec['all53_strict_and_verifier']} "
                     f"({pp('vs_run3_all53_strict_and_verifier')}); clean queue strict {rec['clean32_strict']}/32 "
                     f"({rec['clean32_genuine']} genuine; {pp('vs_run3_clean32_strict')})"
                     + (f"; held-out v1 {rec['heldout_v1'][0]}/{rec['heldout_v1'][1]} ({pp('vs_run3_heldout_v1')})" if "heldout_v1" in rec else "")
                     + f". Passes: {', '.join(rec['strict_passes'])}.")
        with open(ROOT / "docs/NUMBERS.md", "a") as f:
            f.write("\n".join(N) + "\n")
    fmt = lambda x: "–" if x is None else (f"{x[0]}/{x[1]}" if isinstance(x, list) else str(x))
    B = ["# KerasOps-Bench", "",
         "*Generated by `scripts/final_numbers.py` from the raw graded files; do not edit.*", "",
         "A benchmark for one narrow, real job: writing the backend-agnostic fallback a Keras 3 op needs",
         "([keras-team/keras#24167](https://github.com/keras-team/keras/issues/24167)). Pinned: keras@5c5480d,",
         "keras-mlx@ccf75b0, keras-openvino@89acd6a.", "",
         "**Splits:**",
         "- **53 real Keras ops** (`data/tasks_eval_v2.jsonl`): 32 clean-queue ops with no merged fallback at the pin, 4",
         "  \"exposed\" ops close to training functions, and 17 \"recent gold\" ops merged after our training cut-off.",
         "  Each answer is spliced into Keras, and **Keras's own tests** run with the fallback path forced on, on numpy,",
         "  jax, mlx and openvino. *Strict:* every test passes, including 3 TensorFlow-referenced image tests that",
         "  TF-free CI skips. *Genuine:* strict, and the fallback does not just call the native op. *Verifier:* strict,",
         "  and our frozen, test-blind verifier (`scripts/op_verifier.py`) also accepts the answer.",
         "- **Held-out v2** (`data/tasks_heldout_v2.jsonl`, 103 synthetic ops) and **held-out v1** (128): no Keras tests",
         "  exist, so 5 checks grade them (contract, values and dtypes on all 4 backends; gradients and JIT on jax).", "",
         "**Evaluate a model:** `scripts/generate.py --tasks <split> --out runs/completions_<tag>.jsonl --model <hf id>",
         "[--adapter <dir>]` (greedy, chat template, thinking off, 1,536 new tokens), then",
         "`scripts/keras_test_grader.py grade` and `scripts/heldout_eval.py grade` (see `scripts/grade_run.sh`,",
         "`scripts/grade_r3_phase_b.sh`), `scripts/strict_merge.py`, `scripts/op_verifier.py verify`, and this script.", "",
         "## Leaderboard (one greedy answer per task)", "",
         "| Model | Notes | Held-out v2 | Held-out v1 | 53 ops: strict | genuine | strict + verifier |",
         "|---|---|---:|---:|---:|---:|---:|"]
    for name, note, h2, h1, st_, gen, both in rows:
        bold = "**" if name == "Run 3" else ""
        B.append(f"| {bold}{name}{bold} | {note} | {fmt(h2)} | {fmt(h1)} | {st_} | {gen} | {fmt(both)} |")
    B += ["", "- Rows are not ranked: the trained runs do not differ significantly from each other on either held-out set",
          f"  (exact McNemar for all 6 run pairs on both held-out sets, smallest p = {out['uncertainty']['trained_run_pairs_min_p']:.2g};",
          "  `docs/NUMBERS.md`). Run 3 was selected on held-out v2 before",
          "  any of its Keras-op results existed; runs 2a and 2b score slightly higher on the real ops, which is reported",
          "  and not acted on (protocol rule 4).",
          "- Run 3 with verified@8 (8 samples, the first one the verifier accepts) reaches 13/53 strict, all genuine;",
          "  the base 4B model with the same system reaches 1/53 (`docs/NUMBERS.md`)."]
    if refs:
        B += ["- **Reference rows** (`SELECTION_PROTOCOL_ADDENDUM_5.md`, `REFERENCE_RESULT.md`): one large untuned model served",
              "  by Adaption, same prompts, temperature 0, up to 4,096 new tokens, reasoning off. Most of its answers call",
              "  `backend.ops.<fn>` paths that do not exist; the second row rewrites only those paths (e.g. `backend.ops.sqrt`",
              "  -> `backend.ops.numpy.sqrt`) and is post hoc. It may have seen Keras source in pre-training. Paired tests",
              "  against run 3 are in `docs/NUMBERS.md`.",
              "- **Base 4B, paths fixed** (`POSTHOC_PLAN_2.md`, post hoc): the same path rewrite applied to the base model's",
              "  recorded greedy answers. It asks how much of run 3's gain is only knowing where functions live; the rest",
              "  is the gap to run 3. Paired tests against run 3 are in `docs/NUMBERS.md`."]
    (ROOT / "docs/KERASOPS_BENCH.md").write_text("\n".join(B) + "\n")


if __name__ == "__main__":
    main()
