"""Build data/visualize_v4.csv: the v4 training rows (run 3's data, a superset of v3 = run 2a's data) with
facet columns for Adaption's Visualize.

Columns: prompt, completion, source, kind, function, family, data_version (v2 / v3 / v4: the dataset
version that added the row), repair_bug, repair_family, completion_lines, uses_double_where,
has_dtype_arg, has_axis_arg, has_data_format_arg, float_promotion.

  python make_visualize_v4.py
"""
import collections
import csv
import importlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
sys.path.insert(0, str(HERE))
import mutations_v4  # noqa: E402

csv.field_size_limit(10 ** 9)
CODE = re.compile(r"```python\s*\n(.*?)```", re.S)
NEW_FAMILY = {"gemini_7": "array creation", "gemini_8": "axis / reduction / layout",
              "v4_gemini9": "boundary guards (v4)"}
CATALOG_OF = {"gemini_7": "synth_catalog_gemini_7", "gemini_8": "synth_catalog_gemini_8",
              "v4_gemini9": "synth_catalog_v4_gemini9"}


def code_of(text):
    m = CODE.findall(text)
    return m[-1] if m else text


def features(completion, op):
    code = code_of(completion)
    head = next((l for l in code.splitlines() if l.lstrip().startswith(f"def _{op}(")), "")
    return {"completion_lines": len(code.split("\n")),  # same definition as visualize_v2.csv
            "uses_double_where": code.count("where(") >= 2,
            "has_dtype_arg": "dtype" in head, "has_axis_arg": "axis" in head,
            "has_data_format_arg": "data_format" in head,
            "float_promotion": "promote_to_float_dtype" in code}


def main():
    v2 = list(csv.DictReader(open(DATA / "visualize_v2.csv")))
    fam = {r["function"]: r["family"] for r in v2}
    bug_v2 = {(r["prompt"], r["completion"]): r["repair_bug"] for r in v2}
    rows2 = {(r["prompt"], r["completion"]) for r in map(json.loads, open(DATA / "sft_full_v2.jsonl"))}
    rows3 = {(r["prompt"], r["completion"]): r for r in map(json.loads, open(DATA / "sft_full_v3.jsonl"))}
    rows4 = [json.loads(l) for l in open(DATA / "sft_full_v4.jsonl")]

    # v4 mutation repairs: recover which mutation each wrong program came from
    catalogs = {}
    for src in {r["source"] for r in rows4 if r["source"].startswith("synth_")}:
        mod = src if src != "synth_templates" else "synth_templates"
        try:
            tasks = importlib.import_module(mod).TASKS
        except Exception:
            tasks = []
        for t in tasks:
            catalogs[t["name"]] = t
    out, unmatched = [], 0
    for r in rows4:
        key = (r["prompt"], r["completion"])
        op, src = r["op_name"], r["source"]
        version = "v2" if key in rows2 else ("v3" if key in rows3 else "v4")
        family = fam.get(op) or NEW_FAMILY.get(src)
        if family is None and src.startswith("synth_catalog_"):
            batch = src.replace("synth_catalog_", "")
            family = fam.get(op) or NEW_FAMILY.get(batch)
        bug, bfam = "", ""
        if r["kind"] in ("repair", "gold_repair"):
            bug = bug_v2.get(key) or (rows3.get(key) or {}).get("mutation") or r.get("mutation") or ""
            if not bug and version == "v4" and op in catalogs:
                for name, wrong in mutations_v4.mutations(catalogs[op]):
                    if wrong.strip() and wrong.strip() in r["prompt"]:
                        bug = name
                        break
            if not bug:
                unmatched += 1
            bfam = mutations_v4.FAMILY.get(bug, {"public_api": "api", "naive_single_where": "boundary",
                                                 "drop_guard": "contract", "drop_dtype_promotion": "dtype"}.get(bug, ""))
        row = {"prompt": r["prompt"], "completion": r["completion"], "source": src, "kind": r["kind"],
               "function": op, "family": family or "other", "data_version": version,
               "repair_bug": bug, "repair_family": bfam}
        row.update(features(r["completion"], op))
        out.append(row)
    with open(DATA / "visualize_v4.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)} rows -> data/visualize_v4.csv | repair rows without a recovered bug type: {unmatched}")
    for k in ("data_version", "family", "kind", "repair_family"):
        print(k, dict(collections.Counter(r[k] for r in out).most_common()))


if __name__ == "__main__":
    main()
