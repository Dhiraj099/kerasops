#!/usr/bin/env python3
"""Build a single self-contained HTML results explorer for KerasOps eval runs.

  python explorer/build_explorer.py \
      --model base:runs/results_base_v2.jsonl,runs/results_base_new.jsonl:runs/completions_base.jsonl,runs/completions_base_new.jsonl \
      --model r1:runs/results_r1.jsonl:runs/completions_r1.jsonl \
      --out explorer/index.html

Each --model is NAME:RESULT_FILES:COMPLETION_FILES (comma-separated lists), the same
format as scripts/summarize_results.py. Paths are tried relative to the current
directory, then to the project root. The completion entry `@reference` makes answers
from the tasks' merged reference code (recent-gold tasks only); it exists for the
oracle demo build:

  python explorer/build_explorer.py --model base:... \
      --model oracle:runs/oracle_results.jsonl:@reference \
      --banner "Demo: 'oracle' is the merged Keras code, not a model." \
      --out explorer/demo_two_models.html

Tasks from the splits eval_queue, eval_recent_gold and eval_heldout are shown. To include
the held-out split, pass a tasks file that has it and the held-out result/completion files:

  python explorer/build_explorer.py --tasks data/tasks_r1_all.jsonl \
      --model "base 4B:runs/results_base_v2.jsonl,runs/results_base_new.jsonl,runs/results_base_heldout.jsonl:runs/completions_base.jsonl,runs/completions_base_new.jsonl,runs/completions_base_heldout.jsonl" \
      --model "run 1:runs/results_r1_ops.jsonl,runs/results_r1_heldout.jsonl:runs/completions_r1.jsonl"

Failure causes of Keras-op rows come from summarize_results.cause(), so the page agrees
with runs/results_table_*.md. Held-out rows (graded by scripts/heldout_eval.py: per-backend
gate category and details, no Keras test counts) use the grader's own category.
Everything (data, CSS, JS) is inlined: no server, no network.
After writing, the page is checked: HTML parses, embedded JSON loads, and the script
passes `node --check` when node is installed (skip with --no-check).
"""
import argparse
import collections
import datetime
import html.parser
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from summarize_results import EXPOSED, cause  # noqa: E402  (stdlib only)

# Same patterns as scripts/op_gate_checks.py (extract_code_and_spec), which the grader uses.
CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
SPEC_BLOCK_RE = re.compile(r"<spec>(.*?)</spec>", re.DOTALL | re.IGNORECASE)

RAW_LIMIT = 6000          # characters of raw output / code kept per answer
MAX_FAILS = 6             # distinct failure messages kept per answer
BACKEND_ORDER = ["numpy", "jax", "mlx", "openvino"]
FAIL_CAUSES = ["invented API path", "forbidden import", "cut off (rambling)", "undefined name",
               "contract (Gate 1)", "wrong logic"]
# Held-out rows: the grader's category (scripts/heldout_eval.py, op_gate_checks.py), in this order;
# categories not listed here are appended as they appear.
HELDOUT_CAUSES = ["forward_mismatch", "autodiff_nan_or_error", "dtype_promotion_error", "jit_compile_error",
                  "exec_error", "missing_guard", "symbolic_or_jit_violation", "contract_violation_api",
                  "contract_violation", "syntax_error", "missing"]
HELDOUT = "eval_heldout"
SPLITS = {"eval_queue", "eval_recent_gold", HELDOUT}
GROUP_ORDER = {"clean": 0, "exposed": 1, "gold": 2, "heldout": 3}
BACKEND_MODULE_RE = re.compile(r"keras\.src\.backend\.\w+\.ops\b|keras_\w+\.src\.ops\b")
WT_PATH_RE = re.compile(r"/[^\s'\"]*?/keras_wt/")
HELDOUT_PATH_RE = re.compile(r"/[^\s'\"()]*/(?=keras/(?:src|api)/)")   # /tmp/.../keras/keras/src/x.py -> keras/src/x.py
BACKEND_TAG_RE = re.compile(r"^\[\w+\]\s*")                             # "[numpy] Runtime error ..." -> "Runtime error ..."
# Held-out prompts (heldout_eval.build -> build_prompt): description, then the NumPy reference block.
HELDOUT_PROMPT_RE = re.compile(r"\nBehavior:\n(.*?)\n\nReference \([^\n]*\):\n```python\n(.*?)```", re.DOTALL)


def resolve(p):
    path = Path(p)
    if path.exists():
        return path
    if (ROOT / p).exists():
        return ROOT / p
    sys.exit(f"build_explorer: file not found: {p}")


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return Path(path).name


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def clip(text, limit=RAW_LIMIT):
    return text[:limit], max(0, len(text) - limit)


def short_tid(t):
    if t == "__run__":
        return "(test session)"
    return t.replace("keras/src/ops/", "", 1)


def short_msg(m):
    m = WT_PATH_RE.sub("", m).replace(str(ROOT) + "/", "")
    m = BACKEND_MODULE_RE.sub("<backend>.ops", m)
    if len(m) > 700:
        m = m[:200].rstrip() + "\n  [...]\n" + m[-450:].lstrip()
    return m.rstrip()


def marks_for(msgs, why):
    """Names to flag in the answer's code, derived from the grader's error messages."""
    paths = []
    for mod, attr in re.findall(r"module '([\w.]+)' has no attribute '(\w+)'", msgs):
        if mod.endswith(".ops"):
            p = "backend.ops." + attr
        elif mod == "keras.src.backend":
            p = "backend." + attr
        else:
            p = mod.rsplit(".", 1)[-1] + "." + attr
        if p not in paths:
            paths.append(p)
    names = list(dict.fromkeys(re.findall(r"name '(\w+)' is not defined", msgs)))
    imports = why == "forbidden import" or "ImportError" in msgs or "Disallowed imports" in msgs
    out = {}
    if paths:
        out["paths"] = paths
    if names:
        out["names"] = names
    if imports:
        out["imports"] = True
    return out or None


def heldout_fields(r):
    """Held-out result row (heldout_eval.grade): per backend {passed, category, details[:2]}."""
    gates = r.get("backends") or {}
    order = [b for b in BACKEND_ORDER if b in gates] + [b for b in gates if b not in BACKEND_ORDER]
    fails = {}
    for b in order:
        for d in gates[b].get("details") or []:
            msg = short_msg(HELDOUT_PATH_RE.sub("", BACKEND_TAG_RE.sub("", d)))
            fails.setdefault((gates[b].get("category") or "", msg), []).append(b)
    all_msgs = " ".join(d for g in gates.values() for d in (g.get("details") or []))
    why = r.get("category") or ("ok" if r.get("passed") else "missing")
    return {
        "passed": bool(r.get("passed")),
        "cause": why,
        "category": r.get("category"),
        "gates": [[b, bool(gates[b].get("passed")), gates[b].get("category")] for b in order],
        "n_fail_unique": len(fails),
        "fails": [{"t": t, "m": m, "b": bs} for (t, m), bs in list(fails.items())[:MAX_FAILS]],
        "marks": marks_for(all_msgs, why),
    }


def make_record(r, text, sid, heldout=False):
    rec = {"s": sid, "graded": r is not None, "raw": None, "raw_more": 0, "cut": False}
    if text is not None:
        rec["cut"] = text.count("```") < 2          # same test as summarize_results.cause()
        m = SPEC_BLOCK_RE.search(text)
        rec["spec"] = m.group(1).strip() if m else None
        if not rec["cut"]:
            blocks = CODE_BLOCK_RE.findall(text)
            if blocks:
                rec["code"] = clip(blocks[-1].strip())[0]
            else:
                rec["code"] = clip(SPEC_BLOCK_RE.sub("", text).strip())[0]
                rec["code_note"] = "No fenced code block found; the grader used the whole answer text."
        rec["raw"], rec["raw_more"] = clip(text)
    if r is None:
        return rec
    if heldout:
        rec.update(heldout_fields(r))
        return rec
    backends = r.get("backends") or {}
    order = [b for b in BACKEND_ORDER if b in backends] + [b for b in backends if b not in BACKEND_ORDER]
    fails = {}
    for b in order:
        for t, msg in backends[b].get("failures") or []:
            fails.setdefault((short_tid(t), short_msg(msg)), []).append(b)
    all_msgs = " ".join(m for b in backends.values() for _, m in (b.get("failures") or []))
    why = cause(r, text)
    rec.update({
        "passed": bool(r.get("passed")),
        "cause": why,
        "category": r.get("category"),
        "gate1": r.get("gate1"),
        "n_tests": r.get("n_tests"),
        "error": r.get("error"),
        "notes": r.get("splice_notes") or [],
        "backends": [[b, backends[b].get("passed", 0), backends[b].get("failed", 0),
                      backends[b].get("skipped", 0), bool(backends[b].get("run_error"))] for b in order],
        "n_fail_unique": len(fails),
        "fails": [{"t": t, "m": m, "b": bs} for (t, m), bs in list(fails.items())[:MAX_FAILS]],
        "marks": marks_for(all_msgs, why),
    })
    return rec


def sample_key(rec):
    s = rec["s"]
    return (0, int(s), "") if str(s).isdigit() else (1, 0, str(s))


def load_model(spec, tasks):
    parts = spec.split(":", 2)
    if len(parts) < 2 or not parts[0]:
        sys.exit(f"build_explorer: --model must be NAME:RESULTS[:COMPLETIONS], got {spec!r}")
    name, res_spec, comp_spec = (parts + [""])[:3]
    res_files = [resolve(f) for f in res_spec.split(",") if f]
    comp_files = [f for f in comp_spec.split(",") if f]

    raw, comp_sources = {}, []
    for f in comp_files:
        if f == "@reference":
            comp_sources.append("@reference (merged Keras code from the tasks file)")
            for t in tasks.values():
                if t.get("reference_completion_code") and t["split"] == "eval_recent_gold":
                    raw[(t["task_id"], "*")] = "```python\n" + t["reference_completion_code"].rstrip() + "\n```\n"
            continue
        path = resolve(f)
        comp_sources.append(rel(path))
        for c in read_jsonl(path):
            raw[(c["task_id"], str(c.get("sample_id", 0)))] = c["raw_output"]

    results, unknown, dupes = {}, 0, 0
    for path in res_files:
        for r in read_jsonl(path):
            if r["task_id"] not in tasks:
                unknown += 1
                continue
            key = (r["task_id"], str(r.get("sample_id", 0)))
            dupes += key in results
            results[key] = r                     # a later file overrides an earlier one

    by_task = collections.defaultdict(list)
    for (tid, sid), r in results.items():
        text = raw.get((tid, sid), raw.get((tid, "*")))
        by_task[tid].append(make_record(r, text, sid, heldout=tasks[tid]["split"] == HELDOUT))
    for (tid, sid), text in raw.items():          # answers that were never graded
        if tid not in tasks or (tid, sid) in results:
            continue
        if sid == "*" and by_task.get(tid):
            continue
        by_task[tid].append(make_record(None, text, "0" if sid == "*" else sid))
    for recs in by_task.values():
        recs.sort(key=sample_key)

    if unknown:
        print(f"  {name}: skipped {unknown} result rows whose task_id is not in the tasks file")
    if dupes:
        print(f"  {name}: {dupes} duplicate (task_id, sample_id) result rows; the later file wins")
    graded = sum(1 for recs in by_task.values() if any(x["graded"] for x in recs))
    print(f"  {name}: {graded}/{len(tasks)} tasks graded, {len(raw)} answers")
    return {"name": name,
            "sources": {"results": [rel(p) for p in res_files], "completions": comp_sources},
            "results": dict(by_task)}


def load_tasks(path, exposed):
    rows = [t for t in read_jsonl(path) if t.get("split") in SPLITS]
    tasks = {t["task_id"]: t for t in rows}
    prompts = [t.get("prompt", "") for t in rows]
    head = os.path.commonprefix(prompts) if len(prompts) > 1 else ""
    head = head[: head.rfind("\n") + 1] if "\n" in head else ""
    out = []
    for t in rows:
        if t["split"] == HELDOUT:
            # No docstring / reference_impl fields: take both from the prompt. `gold` is the catalog's
            # verified solution (heldout_eval passes it to the gates as the native reference).
            m = HELDOUT_PROMPT_RE.search(t.get("prompt", ""))
            out.append({
                "id": t["task_id"], "op": t["op"], "module": t.get("module", ""), "split": t["split"],
                "group": "heldout", "signature": t.get("signature", ""),
                "docstring": m.group(1).strip() if m else "",
                "ref_impl": m.group(2).rstrip() if m else None,
                "prompt_tail": t.get("prompt", "")[len(head):],
                "gold": t.get("reference_completion_code") or None,
                "pr": None, "date": None, "domain": t.get("domain"),
            })
            continue
        group = "gold" if t["split"] == "eval_recent_gold" else ("exposed" if t["op"] in exposed else "clean")
        out.append({
            "id": t["task_id"], "op": t["op"], "module": t.get("module", ""), "split": t["split"],
            "group": group, "signature": t.get("signature", ""), "docstring": t.get("docstring", ""),
            "ref_impl": t.get("reference_impl") or None,
            "prompt_tail": t.get("prompt", "")[len(head):],
            "gold": t.get("reference_completion_code") or None,
            "pr": t.get("pr"), "date": t.get("date"),
        })
    out.sort(key=lambda t: (GROUP_ORDER[t["group"]], t["op"]))
    return tasks, out, head


def embed_json(obj):
    s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    # Safe inside <script type="application/json">: no "</script", "<!--" or stray "&".
    return (s.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
             .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def check(out_path):
    text = Path(out_path).read_text(encoding="utf-8")

    class P(html.parser.HTMLParser):
        def __init__(self):
            super().__init__()
            self.scripts, self._cur, self.stack = [], None, []

        def handle_starttag(self, tag, attrs):
            if tag == "script":
                self._cur = [dict(attrs), ""]

        def handle_endtag(self, tag):
            if tag == "script" and self._cur is not None:
                self.scripts.append(self._cur)
                self._cur = None

        def handle_data(self, data):
            if self._cur is not None:
                self._cur[1] += data

    p = P()
    p.feed(text)
    p.close()
    data_blocks = [s for a, s in p.scripts if a.get("id") == "kops-data"]
    code_blocks = [s for a, s in p.scripts if a.get("type") is None]
    assert len(data_blocks) == 1, "expected one embedded JSON block"
    data = json.loads(data_blocks[0])
    assert len(code_blocks) == 1, "expected one inline script"
    splits = collections.Counter(t["split"] for t in data["tasks"])
    msg = (f"check: HTML parsed; JSON loads ({len(data['tasks'])} tasks: "
           f"{', '.join(f'{n} {s}' for s, n in sorted(splits.items()))}; "
           f"models: {', '.join(m['name'] for m in data['models'])}); ")
    node = shutil.which("node")
    if node:
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
            f.write(code_blocks[0])
        try:
            res = subprocess.run([node, "--check", f.name], capture_output=True, text=True)
        finally:
            os.unlink(f.name)
        if res.returncode:
            sys.exit("check: node --check failed:\n" + res.stderr)
        msg += "node --check OK"
    else:
        msg += "node not found, JS syntax not checked"
    print(msg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="NAME:RESULT_FILES:COMPLETION_FILES")
    ap.add_argument("--tasks", default="data/tasks_eval_v2.jsonl")
    ap.add_argument("--out", default="explorer/index.html")
    ap.add_argument("--title", default="KerasOps results explorer")
    ap.add_argument("--banner", default="", help="optional notice shown under the title")
    ap.add_argument("--exposed", default=",".join(sorted(EXPOSED)),
                    help="queue ops excluded from the headline (default: summarize_results.EXPOSED)")
    ap.add_argument("--no-check", action="store_true")
    a = ap.parse_args()

    exposed = {x for x in a.exposed.split(",") if x}
    tasks_path = resolve(a.tasks)
    tasks, task_list, prompt_head = load_tasks(tasks_path, exposed)
    print(f"tasks: {len(task_list)} from {rel(tasks_path)}")
    models = [load_model(spec, tasks) for spec in a.model]
    names = [m["name"] for m in models]
    if len(set(names)) != len(names):
        sys.exit("build_explorer: model names must be unique")

    all_recs = [r for m in models for recs in m["results"].values() for r in recs]
    seen_backends = {b[0] for r in all_recs for b in r.get("backends", []) + r.get("gates", [])}
    backends = [b for b in BACKEND_ORDER if b in seen_backends] + sorted(seen_backends - set(BACKEND_ORDER))
    seen_h = {r["cause"] for r in all_recs if "gates" in r and not r["passed"]}
    heldout_causes = HELDOUT_CAUSES + sorted(seen_h - set(HELDOUT_CAUSES))
    data = {
        "meta": {
            "title": a.title, "banner": a.banner,
            "built": datetime.date.today().isoformat(),
            "tasks_file": rel(tasks_path), "exposed": sorted(exposed),
            "backends": backends or BACKEND_ORDER, "causes": FAIL_CAUSES, "heldout_causes": heldout_causes,
            "prompt_head": prompt_head, "raw_limit": RAW_LIMIT,
        },
        "tasks": task_list,
        "models": models,
    }
    page = (TEMPLATE.replace("__TITLE__", html_escape(a.title))
                    .replace("__DATA__", embed_json(data)))
    out = Path(a.out)
    if not out.is_absolute() and not out.parent.exists() and (ROOT / out.parent).exists():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    size = out.stat().st_size
    print(f"wrote {out} ({size / 1e6:.2f} MB)" + ("  WARNING: over 2.5 MB" if size > 2.5e6 else ""))
    if not a.no_check:
        check(out)


def html_escape(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


TEMPLATE = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>__TITLE__</title>
<style>
:root {
  color-scheme: light;
  --bg: #f6f6f4; --surface: #ffffff; --surface-2: #f0f0ec; --code-bg: #f8f8f6;
  --ink: #191919; --ink-2: #4f4f4f; --ink-3: #696969;
  --line: #e0e0db; --line-strong: #c4c4be;
  --accent: #1b64be; --on-accent: #ffffff; --accent-wash: #e6effa;
  --good: #006c10; --good-bg: #e2f3e4; --good-line: #a7d6ad;
  --bad: #b3261e; --bad-bg: #fbe8e6; --bad-line: #eeb3ac;
  --warn: #6f4700; --warn-bg: #fdf0d5; --warn-line: #ecd08f;
  --na: #555555; --na-bg: #ebebe8; --na-line: #d2d2cd;
  --s1: #257de0; --s2: #f47230; --s3: #00b894; --s4: #f2a600; --s5: #ee7fac; --s6: #008a17; --s7: #6a4ce2; --s8: #ec4647;
  --t-k: #7a2dab; --t-s: #0a6847; --t-c: #686868; --t-n: #9c4700; --t-b: #1a5cab;
  --mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, "Liberation Mono", monospace;
  --sans: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", sans-serif;
}
@media (prefers-color-scheme: dark) {
  :root {
    color-scheme: dark;
    --bg: #0e0e0e; --surface: #191919; --surface-2: #242424; --code-bg: #131313;
    --ink: #efefef; --ink-2: #b8b8b8; --ink-3: #9e9e9e;
    --line: #2f2f2f; --line-strong: #4a4a4a;
    --accent: #6aabf1; --on-accent: #0b0b0b; --accent-wash: #15263b;
    --good: #62d16b; --good-bg: #12301a; --good-line: #2b6535;
    --bad: #ff8f86; --bad-bg: #3a1716; --bad-line: #7a302b;
    --warn: #f3c262; --warn-bg: #30250b; --warn-line: #6b5420;
    --na: #b8b8b8; --na-bg: #282828; --na-line: #444444;
    --s1: #338ced; --s2: #e76624; --s3: #00a888; --s4: #d28e05; --s5: #e24d8b; --s6: #0aac23; --s7: #9887ef; --s8: #eb6263;
    --t-k: #d2a2f7; --t-s: #82d6ac; --t-c: #949494; --t-n: #f2a96b; --t-b: #8fc4ff;
  }
}
* { box-sizing: border-box; }
html, body { background: var(--bg); }
body { margin: 0; font: 14px/1.5 var(--sans); color: var(--ink); }
.wrap { max-width: 1640px; margin: 0 auto; padding: 0 24px 40px; }
a { color: var(--accent); }
code, pre, kbd { font-family: var(--mono); }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.muted { color: var(--ink-2); }
.small { font-size: 12.5px; }
button { font: inherit; color: inherit; }

/* header */
header.top { padding: 22px 0 10px; }
h1 { font-size: 22px; line-height: 1.25; margin: 0 0 4px; font-weight: 650; letter-spacing: -0.01em; }
.lede { margin: 0 0 14px; color: var(--ink-2); max-width: 1000px; }
.lede code { font-size: 0.92em; }
.banner { margin: 0 0 14px; padding: 8px 12px; border-radius: 8px; background: var(--warn-bg); color: var(--warn); border: 1px solid var(--warn-line); font-weight: 600; max-width: 1000px; }
.summary { display: flex; flex-wrap: wrap; gap: 16px; align-items: flex-start; }
.card { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 12px 16px; }
.card h2 { font-size: 13px; font-weight: 650; margin: 0 0 6px; color: var(--ink-2); }
table { border-collapse: collapse; }
.kpi th, .kpi td { padding: 6px 14px 6px 0; text-align: left; vertical-align: bottom; border-bottom: 1px solid var(--line); }
.kpi tr:last-child th, .kpi tr:last-child td { border-bottom: 0; }
.kpi thead th { font-size: 12.5px; font-weight: 650; color: var(--ink); vertical-align: top; }
.kpi thead th small { display: block; font-weight: 400; color: var(--ink-3); font-size: 11.5px; }
.kpi tbody th { font-weight: 650; white-space: nowrap; }
.kpi td.hl .big { font-size: 26px; }
.big { font-size: 20px; font-weight: 650; font-variant-numeric: tabular-nums; }
.pct { color: var(--ink-2); margin-left: 6px; font-variant-numeric: tabular-nums; }
.cov { display: block; color: var(--ink-3); font-size: 11.5px; }
.kpi-foot { margin: 8px 0 0; font-size: 12px; color: var(--ink-3); max-width: 760px; }
.sw { width: 10px; height: 10px; border-radius: 3px; display: inline-block; flex: none; margin-right: 6px; vertical-align: 0; }
.causes th, .causes td { padding: 3px 10px 3px 0; text-align: left; border-bottom: 1px solid var(--line); font-size: 13px; }
.causes tr:last-child th, .causes tr:last-child td { border-bottom: 0; }
.causes thead th { font-size: 12px; color: var(--ink-2); font-weight: 650; }
.causes td { text-align: right; padding-left: 10px; }
.causes tbody th { font-weight: 400; }
.causes tbody th code { font-size: 12px; }
.causes tr.sub-h th { font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--ink-3); font-weight: 650; padding-top: 8px; }
.cnt-btn { background: none; border: 1px solid transparent; border-radius: 6px; padding: 1px 7px; min-width: 2.6em; text-align: right; cursor: pointer; font-variant-numeric: tabular-nums; font-weight: 600; }
.cnt-btn:hover:not(:disabled) { border-color: var(--line-strong); background: var(--surface-2); }
.cnt-btn:disabled { color: var(--ink-3); cursor: default; font-weight: 400; }
.cnt-btn[aria-pressed="true"] { background: var(--accent); color: var(--on-accent); }
.flips { margin: 12px 0 0; font-size: 13px; }
.flips p { margin: 2px 0; }
.flips .fam { margin: 2px 0 2px 16px; }
.flips .fam details { margin: 0; }
.flips .fam summary { font-weight: 400; }
.linkish { background: none; border: 0; padding: 0 2px; color: var(--accent); text-decoration: underline; cursor: pointer; font-family: var(--mono); font-size: 12.5px; }

/* filters */
.filters { display: flex; flex-wrap: wrap; gap: 10px 18px; align-items: center; padding: 14px 0; margin-top: 8px; border-top: 1px solid var(--line); }
.filters fieldset { border: 0; margin: 0; padding: 0; display: flex; align-items: center; gap: 8px; }
.filters legend, .flabel { font-size: 12px; color: var(--ink-2); font-weight: 600; float: left; margin-right: 8px; padding: 0; }
.seg { display: inline-flex; border: 1px solid var(--line-strong); border-radius: 8px; overflow: hidden; background: var(--surface); }
.seg label { position: relative; display: block; }
.seg input { position: absolute; inset: 0; opacity: 0; margin: 0; cursor: pointer; }
.seg span { display: block; padding: 4px 10px; font-size: 13px; border-right: 1px solid var(--line); white-space: nowrap; }
.seg label:last-child span { border-right: 0; }
.seg span small { color: var(--ink-3); font-variant-numeric: tabular-nums; margin-left: 3px; }
.seg input:checked + span { background: var(--accent); color: var(--on-accent); }
.seg input:checked + span small { color: inherit; }
.seg input:focus-visible + span { outline: 2px solid var(--ink); outline-offset: -3px; }
.fld { display: inline-flex; align-items: center; gap: 6px; }
select, input[type="search"], .btn { font: inherit; font-size: 13px; color: var(--ink); background: var(--surface); border: 1px solid var(--line-strong); border-radius: 7px; padding: 4px 8px; }
input[type="search"] { width: 170px; }
.btn { cursor: pointer; }
.btn:hover { background: var(--surface-2); }
.count { font-size: 13px; color: var(--ink-2); margin-left: auto; }
kbd { font-size: 11px; border: 1px solid var(--line-strong); border-bottom-width: 2px; border-radius: 4px; padding: 0 4px; background: var(--surface); }

/* tabs */
.tabs { display: flex; gap: 4px; border-bottom: 1px solid var(--line); margin-bottom: 16px; }
.tabs [role="tab"] { background: none; border: 0; border-bottom: 2px solid transparent; padding: 6px 12px; font-weight: 600; color: var(--ink-2); cursor: pointer; margin-bottom: -1px; }
.tabs [role="tab"][aria-selected="true"] { color: var(--ink); border-bottom-color: var(--accent); }
.tabs .hint { margin-left: auto; align-self: center; font-size: 12px; color: var(--ink-3); }

/* tasks view */
.tasks-view { display: grid; grid-template-columns: minmax(250px, 310px) minmax(0, 1fr); gap: 20px; align-items: start; }
.list { position: sticky; top: 12px; max-height: calc(100vh - 24px); overflow: auto; background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 4px 6px 8px; }
.list:focus { outline: none; }
.list:focus-visible { box-shadow: 0 0 0 2px var(--accent); }
.grp-h { font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--ink-3); padding: 10px 8px 4px; font-weight: 650; }
.opt { display: flex; align-items: center; gap: 6px; padding: 4px 8px; border-radius: 6px; cursor: pointer; }
.opt:hover { background: var(--surface-2); }
.opt.sel { background: var(--accent-wash); box-shadow: inset 3px 0 0 var(--accent); }
.list:focus-visible .opt.sel { outline: 2px solid var(--accent); outline-offset: -2px; }
.opt-name { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-family: var(--mono); font-weight: 600; font-size: 13px; }
.opt-name small { font-family: var(--sans); font-weight: 400; color: var(--ink-3); margin-left: 6px; font-size: 11.5px; }
.empty { padding: 16px 8px; color: var(--ink-2); }
.pill { font-size: 11.5px; padding: 1px 7px; border-radius: 999px; white-space: nowrap; font-weight: 650; border: 1px solid transparent; }
.pass { color: var(--good); background: var(--good-bg); border-color: var(--good-line); }
.fail { color: var(--bad); background: var(--bad-bg); border-color: var(--bad-line); }
.na { color: var(--na); background: var(--na-bg); border-color: var(--na-line); }
.mixed { color: var(--warn); background: var(--warn-bg); border-color: var(--warn-line); }
@media (max-width: 880px) {
  .tasks-view { grid-template-columns: minmax(0, 1fr); }
  .list { position: static; max-height: 40vh; }
}

/* detail */
.detail { min-width: 0; }
.task-h h2 { font-size: 20px; margin: 0; line-height: 1.3; word-break: break-word; }
.task-h h2:focus { outline: none; }
.task-h h2:focus-visible { outline: 2px solid var(--accent); }
.meta { display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0; align-items: center; }
.tag { font-size: 12px; padding: 1px 8px; border-radius: 999px; background: var(--surface); color: var(--ink-2); border: 1px solid var(--line); }
.note { font-size: 12.5px; padding: 6px 10px; border-radius: 8px; margin: 6px 0; }
.note.warn { background: var(--warn-bg); color: var(--warn); border: 1px solid var(--warn-line); }
.note.info { background: var(--surface-2); color: var(--ink-2); }
pre.doc { white-space: pre-wrap; word-break: break-word; font-size: 12.5px; background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; margin: 8px 0; max-height: 320px; overflow: auto; }
details { margin: 6px 0; }
details > summary { cursor: pointer; font-size: 13px; font-weight: 600; color: var(--ink-2); padding: 2px 0; }
details > summary:hover { color: var(--ink); }
.answers { display: grid; grid-template-columns: repeat(var(--n, 1), minmax(0, 1fr)); gap: 16px; margin-top: 14px; }
@media (max-width: 1150px) { .answers { grid-template-columns: minmax(0, 1fr); } }
.ans, .ref { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px; min-width: 0; }
.ref { margin-top: 16px; }
.ans-h { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 10px; }
.ans-h h3, .ref h3 { margin: 0; font-size: 15px; font-weight: 650; }
.verdict { margin-left: auto; font-weight: 650; font-size: 12.5px; padding: 2px 10px; border-radius: 999px; border: 1px solid; }
.samples { display: flex; gap: 4px; flex-wrap: wrap; margin: -4px 0 8px; }
.samples button { font-size: 12px; padding: 1px 8px; border: 1px solid var(--line-strong); border-radius: 6px; background: var(--surface); cursor: pointer; }
.samples button[aria-pressed="true"] { background: var(--accent); color: var(--on-accent); border-color: var(--accent); }
h4 { font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--ink-3); margin: 12px 0 4px; font-weight: 650; }
.strip { list-style: none; padding: 0; margin: 0; display: grid; grid-template-columns: repeat(var(--nb, 4), minmax(0, 1fr)); gap: 4px; }
.strip li { border-radius: 6px; padding: 4px 8px; font-size: 12px; border: 1px solid; min-width: 0; }
.strip .be { display: block; font-weight: 650; color: var(--ink); overflow: hidden; text-overflow: ellipsis; }
.strip .num { font-family: var(--mono); font-variant-numeric: tabular-nums; font-weight: 650; }
.strip .gcat { display: block; overflow-wrap: anywhere; font-size: 11.5px; }
.strip-none { font-size: 12.5px; padding: 6px 10px; border-radius: 6px; border: 1px solid; }
.sub { font-size: 12px; color: var(--ink-3); margin: 3px 0 0; }
.g1 { font-size: 13px; }
.g1 ul, .fails ul { margin: 4px 0 0; padding-left: 18px; }
.g1 li { margin: 2px 0; color: var(--ink-2); }
.fails ul { list-style: none; padding: 0; }
.fails li { margin: 6px 0 0; }
.tid { font-size: 11.5px; color: var(--ink-2); word-break: break-all; }
.on { font-size: 11.5px; color: var(--ink-3); margin-left: 6px; white-space: nowrap; }
pre.msg { margin: 2px 0 0; white-space: pre-wrap; word-break: break-word; font-size: 11.5px; background: var(--bad-bg); color: var(--ink); border-left: 3px solid var(--bad); border-radius: 4px; padding: 5px 8px; max-height: 220px; overflow: auto; }
pre.code { background: var(--code-bg); border: 1px solid var(--line); border-radius: 8px; padding: 8px 0; margin: 4px 0; overflow: auto; max-height: 680px; font-size: 12.5px; line-height: 1.55; counter-reset: ln; tab-size: 4; }
pre.code code { display: inline-block; min-width: 100%; }
pre.code .line { display: block; min-height: 1.55em; padding-right: 14px; white-space: pre; }
pre.code .line::before { counter-increment: ln; content: counter(ln); display: inline-block; width: 4ch; padding-right: 1.5ch; text-align: right; color: var(--ink-3); }
pre.code .line.bad { background: var(--bad-bg); box-shadow: inset 3px 0 0 var(--bad); }
.ann { color: var(--bad); font-family: var(--sans); font-size: 11.5px; font-weight: 650; margin-left: 2ch; white-space: nowrap; }
pre.plain { white-space: pre-wrap; word-break: break-word; background: var(--code-bg); border: 1px solid var(--line); border-radius: 8px; padding: 8px 12px; margin: 4px 0; font-size: 12px; line-height: 1.5; max-height: 680px; overflow: auto; }
.trunc { font-family: var(--mono); font-size: 12px; color: var(--warn); background: var(--warn-bg); padding: 2px 8px; border-radius: 4px; display: inline-block; margin: 2px 0; }
.t-k { color: var(--t-k); font-weight: 600; }
.t-s { color: var(--t-s); }
.t-c { color: var(--t-c); font-style: italic; }
.t-n { color: var(--t-n); }
.t-b { color: var(--t-b); }

/* matrix */
.mx-legend { display: flex; flex-wrap: wrap; gap: 6px 16px; align-items: center; font-size: 12.5px; color: var(--ink-2); margin-bottom: 8px; }
.mx-sec { margin: 0 0 18px; }
.mx-sec h3 { font-size: 13px; font-weight: 650; margin: 0 0 6px; }
.mx-sec h3 small { color: var(--ink-3); font-weight: 400; margin-left: 6px; }
.mx-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(var(--mxw, 240px), 1fr)); gap: 3px 22px; }
.mx-row { display: grid; grid-template-columns: minmax(0, 1fr) repeat(var(--n, 1), 82px); gap: 3px; align-items: stretch; }
.mx-head { font-size: 11.5px; font-weight: 650; color: var(--ink-2); }
.mx-head span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; padding: 0 4px; }
.mx-op { text-align: left; font-family: var(--mono); font-size: 12.5px; background: none; border: 0; padding: 2px 4px; cursor: pointer; border-radius: 4px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.mx-op:hover { background: var(--surface-2); }
.mx-cell { font: 650 11.5px var(--sans); border: 1px solid; border-radius: 5px; padding: 2px 6px; cursor: pointer; text-align: left; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.mx-cell:hover { filter: brightness(0.96); }
footer { margin-top: 28px; padding-top: 12px; border-top: 1px solid var(--line); font-size: 12px; color: var(--ink-3); }
footer p { margin: 3px 0; }
@media (forced-colors: active) {
  .opt.sel, .line.bad { outline: 2px solid CanvasText; }
}
</style>
</head>
<body>
<div class="wrap">
  <header class="top">
    <h1 id="title"></h1>
    <p class="lede">Each task asks a model to write the backend-agnostic <code>_&lt;op&gt;()</code> fallback for one Keras op; an answer passes only if Keras&#8217;s own tests pass on <span id="lede-backends">numpy, jax, mlx and openvino</span> and the Gate-1 style/contract lint passes.</p>
    <p class="banner" id="banner" hidden></p>
    <div class="summary">
      <section class="card" aria-labelledby="kpi-h">
        <h2 id="kpi-h">pass@1 by split</h2>
        <table class="kpi" id="kpi"></table>
        <p class="kpi-foot" id="kpi-foot"></p>
      </section>
      <section class="card" aria-labelledby="causes-h">
        <h2 id="causes-h">Outcomes</h2>
        <table class="causes" id="causes"></table>
        <p class="sub">Click a count to filter the list.</p>
      </section>
    </div>
    <div class="flips" id="flips"></div>
  </header>

  <nav class="filters" id="filters" aria-label="Filters"></nav>

  <div class="tabs" role="tablist" aria-label="View">
    <button role="tab" id="tab-tasks" aria-controls="view-tasks" aria-selected="true">Tasks</button>
    <button role="tab" id="tab-matrix" aria-controls="view-matrix" aria-selected="false" tabindex="-1">Matrix</button>
    <span class="hint"><kbd>/</kbd> search &middot; <kbd>&uarr;</kbd><kbd>&darr;</kbd> move in the list &middot; <kbd>Enter</kbd> go to the answer</span>
  </div>

  <main>
    <section id="view-tasks" role="tabpanel" aria-labelledby="tab-tasks" class="tasks-view">
      <div class="list" id="task-list" role="listbox" tabindex="0" aria-label="Tasks"></div>
      <article class="detail" id="detail" aria-label="Task detail"></article>
    </section>
    <section id="view-matrix" role="tabpanel" aria-labelledby="tab-matrix" hidden>
      <div id="matrix"></div>
    </section>
  </main>
  <footer id="footer"></footer>
</div>
<noscript><p style="padding:24px">This page needs JavaScript to render the results.</p></noscript>
<script id="kops-data" type="application/json">__DATA__</script>
<script>
(() => {
"use strict";
const $ = (s, r = document) => r.querySelector(s);
const DATA = JSON.parse($("#kops-data").textContent);
const META = DATA.meta, MODELS = DATA.models, TASKS = DATA.tasks;
const BACKENDS = META.backends;
const BY_ID = new Map(TASKS.map(t => [t.id, t]));
const GROUPS = [["clean", "Clean queue"], ["exposed", "Exposed queue"], ["gold", "Recent gold"], ["heldout", "Held-out (synthetic)"]];
const GROUP_LABEL = Object.fromEntries(GROUPS);
const isHeldout = t => t.group === "heldout";
const HAS_HELDOUT = TASKS.some(isHeldout), HAS_KERAS = TASKS.some(t => !isHeldout(t));
const SPLITS = [
  {id: "all", label: "All", test: () => true},
  {id: "clean", label: "Clean queue", test: t => t.group === "clean"},
  {id: "exposed", label: "Exposed", test: t => t.group === "exposed"},
  {id: "queue", label: "All queue", test: t => t.group === "clean" || t.group === "exposed"},
  {id: "gold", label: "Recent gold", test: t => t.group === "gold"},
  {id: "keras", label: "Keras ops", test: t => !isHeldout(t)},
  {id: "heldout", label: "Held-out", test: isHeldout},
];
const SPLIT = Object.fromEntries(SPLITS.map(s => [s.id, s]));
// splits offered in the filter bar: "Keras ops" only when it differs from "All"; empty splits hidden
const SPLITS_SHOWN = SPLITS.filter(s => s.id === "all" || (s.id === "keras" ? HAS_HELDOUT && HAS_KERAS : TASKS.some(s.test)));
const CAUSES = META.causes, HCAUSES = META.heldout_causes || [];
const SHORT = {"invented API path": "API", "forbidden import": "import", "cut off (rambling)": "cut off",
  "wrong logic": "logic", "undefined name": "name", "contract (Gate 1)": "Gate 1"};
const HSHORT = {"forward_mismatch": "forward", "autodiff_nan_or_error": "autodiff", "dtype_promotion_error": "dtype",
  "jit_compile_error": "jit", "exec_error": "exec", "missing_guard": "guard", "symbolic_or_jit_violation": "symbolic",
  "contract_violation_api": "API/import", "contract_violation": "contract", "syntax_error": "syntax", "missing": "missing"};
const shortCause = c => SHORT[c] || HSHORT[c] || c;
const HELP = {
  "invented API path": "Calls a Keras internal that does not exist (e.g. backend.ops.mean for backend.ops.numpy.mean, backend.floatx() for config.floatx()).",
  "forbidden import": "Adds an import (keras, numpy, ...) inside keras/src/ops; Keras then fails to import (circular import).",
  "cut off (rambling)": "Never closed its code block before the token limit, so there is no complete answer.",
  "undefined name": "Uses a name that is not in scope in the target module.",
  "contract (Gate 1)": "Keras tests pass, but the Gate-1 style/contract lint fails.",
  "wrong logic": "Runs, but fails Keras's tests (values, shapes, dtypes).",
  "passed": HAS_HELDOUT ? (HAS_KERAS ? "Keras ops: all selected Keras tests pass on every backend and Gate 1 passes. Held-out: all 5 gates pass on every backend." : "All 5 gates pass on every backend.")
    : "All selected Keras tests pass on every backend and Gate 1 passes.",
  "not graded": "No graded result for this task in this model's files.",
  // held-out: categories from scripts/heldout_eval.py / op_gate_checks.py (first failing gate)
  "forward_mismatch": "Gate 2: outputs differ from the NumPy reference, or the code raises, on random, zero, constant or NaN/Inf inputs.",
  "autodiff_nan_or_error": "Gate 3 (JAX): non-finite or failing gradient where the reference's gradient is finite; usually a missing double-where guard.",
  "dtype_promotion_error": "Gate 4: output dtype differs from the reference's (ints -> floatx; float16/bfloat16/float64 kept).",
  "jit_compile_error": "Gate 5 (JAX): fails or diverges under jax.jit.",
  "exec_error": "The answer's code could not be loaded as a _<op> function (import error, syntax error, or no such function).",
  "missing_guard": "Gate 1: no config._use_backend_agnostic_ops() dispatch guard.",
  "symbolic_or_jit_violation": "Gate 1: uses .shape directly or a dynamic-shape op, which breaks symbolic tracing / jit.",
  "contract_violation_api": "Gate 1: imports a module or calls public keras.ops.",
  "contract_violation": "Gate 1: the contract lint fails.",
  "syntax_error": "Gate 1: the code does not parse as Python.",
  "missing": "The grader returned no per-backend result.",
};
const goldDates = TASKS.map(t => t.date).filter(Boolean).sort();
const MODEL_COLORS = ["--s1", "--s2", "--s3", "--s7", "--s5", "--s6", "--s4", "--s8"];

const state = {split: "all", module: "", q: "", outcome: MODELS.map(() => ""), view: "tasks", sel: null, sample: {}};
let visible = [];

/* ---------- helpers ---------- */
function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  if (attrs) for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "style") el.style.cssText = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of kids.flat(Infinity)) {
    if (c == null || c === false) continue;
    el.append(c instanceof Node ? c : String(c));
  }
  return el;
}
// Element.append()/replaceChildren() do not flatten arrays (they would print "[object HTMLElement],...") or skip null.
const kids = (...xs) => xs.flat(Infinity).filter(c => c != null && c !== false);
const swatch = mi => h("span", {class: "sw", "aria-hidden": "true", style: `background: var(${MODEL_COLORS[mi % MODEL_COLORS.length]})`});
const recs = (mi, tid) => MODELS[mi].results[tid] || [];
const graded = (mi, tid) => recs(mi, tid).filter(r => r.graded);
const optId = tid => "opt-" + tid.replace(/[^\w-]/g, "_");
const fmtNum = x => Number.isInteger(x) ? String(x) : x.toFixed(1);
const pct = (p, n) => n ? (100 * p / n).toFixed(1) + "%" : "";
function mostCommon(arr) {
  const c = new Map(); let best = null, bn = 0;
  for (const x of arr) { const n = (c.get(x) || 0) + 1; c.set(x, n); if (n > bn) { bn = n; best = x; } }
  return best;
}

function status(mi, tid) {
  const rs = graded(mi, tid);
  if (!rs.length) return {kind: "na", sym: "\u2013", short: "n/a", long: "not graded"};
  const np = rs.filter(r => r.passed).length;
  if (np === rs.length) return {kind: "pass", sym: "\u2713", short: rs.length > 1 ? `${np}/${rs.length}` : "pass", long: "passed"};
  const cause = mostCommon(rs.filter(r => !r.passed).map(r => r.cause));
  if (np === 0) return {kind: "fail", sym: "\u2717", short: shortCause(cause), long: "failed: " + cause, cause};
  return {kind: "mixed", sym: "\u00bd", short: `${np}/${rs.length}`, long: `${np} of ${rs.length} samples passed`, cause};
}

function score(mi, tasks) {
  let g = 0, p = 0;
  for (const t of tasks) {
    const rs = graded(mi, t.id);
    if (!rs.length) continue;
    g += 1; p += rs.filter(r => r.passed).length / rs.length;
  }
  return {n: tasks.length, graded: g, p};
}

function matchOutcome(mi, tid, v) {
  if (!v) return true;
  const rs = graded(mi, tid);
  if (v === "na") return rs.length === 0;
  if (v === "pass") return rs.some(r => r.passed);
  if (v === "fail") return rs.some(r => !r.passed);
  if (v.startsWith("cause:")) return rs.some(r => !r.passed && r.cause === v.slice(6));
  return true;
}

function baseTasks() {
  const s = SPLIT[state.split];
  return TASKS.filter(t => s.test(t) && (!state.module || t.module === state.module));
}
function computeVisible() {
  const q = state.q.trim().toLowerCase();
  return baseTasks().filter(t => (!q || t.op.toLowerCase().includes(q)) &&
    MODELS.every((m, i) => matchOutcome(i, t.id, state.outcome[i])));
}

/* ---------- python highlighting ---------- */
const KW = new Set("and as assert break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield None True False".split(" "));
const BI = new Set("len range isinstance int float tuple list dict str bool min max abs sum enumerate zip print super type any all sorted reversed map filter getattr hasattr ValueError TypeError NotImplementedError".split(" "));
const TOK = /(#[^\n]*)|([rRbBfFuU]{0,2}(?:"{3}[\s\S]*?(?:"{3}|$)|'{3}[\s\S]*?(?:'{3}|$)|"(?:[^"\\\n]|\\.)*"?|'(?:[^'\\\n]|\\.)*'?))|(\b\d+(?:\.\d*)?(?:[eE][+-]?\d+)?j?\b)|([A-Za-z_]\w*)/g;
function tokenize(src) {
  const out = []; let last = 0, m;
  TOK.lastIndex = 0;
  while ((m = TOK.exec(src))) {
    if (!m[0]) { TOK.lastIndex++; continue; }
    if (m.index > last) out.push([null, src.slice(last, m.index)]);
    let cls = null;
    if (m[1]) cls = "c"; else if (m[2]) cls = "s"; else if (m[3]) cls = "n";
    else if (m[4]) cls = KW.has(m[4]) ? "k" : BI.has(m[4]) ? "b" : null;
    out.push([cls, m[0]]);
    last = m.index + m[0].length;
  }
  if (last < src.length) out.push([null, src.slice(last)]);
  return out;
}
const esc = s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
function markRules(marks) {
  const rules = [];
  if (!marks) return rules;
  for (const p of marks.paths || []) rules.push([new RegExp("(^|[^\\w.])" + esc(p) + "\\b"), `no such API: ${p}`]);
  for (const n of marks.names || []) rules.push([new RegExp("(^|[^\\w.])" + esc(n) + "\\b"), `undefined name: ${n}`]);
  if (marks.imports) rules.push([/^\s*(from\s+\S+\s+import|import)\s/, "forbidden import"]);
  return rules;
}
function codeBlock(src, marks, label) {
  const code = h("code");
  let line = h("span", {class: "line"});
  const lines = [line];
  for (const [cls, s] of tokenize(src)) {
    s.split("\n").forEach((part, i) => {
      if (i > 0) { line = h("span", {class: "line"}); lines.push(line); }
      if (part) line.append(cls ? h("span", {class: "t-" + cls}, part) : part);
    });
  }
  const rules = markRules(marks);
  let flagged = 0;
  if (rules.length) for (const l of lines) {
    const txt = l.textContent;
    const hit = rules.find(([re]) => re.test(txt));
    if (hit) { l.classList.add("bad"); l.append(h("span", {class: "ann"}, "\u2190 " + hit[1])); flagged++; }
  }
  code.append(...lines);
  const pre = h("pre", {class: "code", tabindex: "0", "aria-label": label || "code"}, code);
  return flagged ? [h("p", {class: "sub"}, `${flagged} line${flagged > 1 ? "s" : ""} flagged from the grader's error messages.`), pre] : pre;
}

/* ---------- header ---------- */
function renderHeader() {
  document.title = META.title;
  $("#title").textContent = META.title;
  if (META.banner) { const b = $("#banner"); b.textContent = META.banner; b.hidden = false; }
  const beText = BACKENDS.length > 1 ? BACKENDS.slice(0, -1).join(", ") + " and " + BACKENDS[BACKENDS.length - 1] : BACKENDS[0];
  if (BACKENDS.length) $("#lede-backends").textContent = beText;
  if (HAS_HELDOUT) $(".lede").replaceChildren(...kids(
    HAS_KERAS ? ["Keras-op tasks ask a model to write the backend-agnostic ", h("code", null, "_<op>()"),
      ` fallback for one real Keras op; an answer passes only if Keras\u2019s own tests pass on ${beText} and the Gate-1 style/contract lint passes. `] : null,
    `Held-out tasks ask for the same kind of helper for a synthetic op (an applied-science formula never used in training); an answer passes only if all 5 gates pass on ${beText} against a verified reference. Held-out pass@1 is the pre-registered model-selection metric.`));
  const cols = [
    {id: "clean", label: "Clean queue", sub: "headline", hl: true},
    {id: "queue", label: "All queue", sub: "incl. exposed"},
    {id: "gold", label: "Recent gold", sub: goldDates.length ? `merged ${goldDates[0]} to ${goldDates[goldDates.length - 1]}` : ""},
    HAS_HELDOUT ? {id: "keras", label: "All Keras ops", sub: ""} : {id: "all", label: "All ops", sub: ""},
    {id: "heldout", label: "Held-out", sub: "synthetic; model selection", hl: true},
  ].filter(c => c.id === "all" || TASKS.some(SPLIT[c.id].test));
  const tbl = $("#kpi");
  tbl.replaceChildren(
    h("thead", null, h("tr", null, h("th", {scope: "col"}, "Model"),
      cols.map(c => h("th", {scope: "col"}, `${c.label} (${TASKS.filter(SPLIT[c.id].test).length})`, c.sub ? h("small", null, c.sub) : null)))),
    h("tbody", null, MODELS.map((m, mi) => h("tr", null,
      h("th", {scope: "row"}, swatch(mi), m.name),
      cols.map(c => {
        const s = score(mi, TASKS.filter(SPLIT[c.id].test));
        if (!s.graded) return h("td", {class: c.hl ? "hl" : null}, h("span", {class: "big muted"}, "\u2014"), h("span", {class: "cov"}, "not graded"));
        return h("td", {class: c.hl ? "hl" : null},
          h("span", {class: "big"}, `${fmtNum(s.p)}/${s.graded}`), h("span", {class: "pct"}, pct(s.p, s.graded)),
          s.graded < s.n ? h("span", {class: "cov"}, `only ${s.graded} of ${s.n} graded`) : null);
      })))));
  const ex = META.exposed.length ? ` The ${META.exposed.length} exposed queue ops (${META.exposed.join(", ")}) have the same core formula in the training data: graded and shown, but not in the headline.` : "";
  $("#kpi-foot").textContent = !HAS_HELDOUT
    ? "pass@1 = share of tasks whose answer passes all tests on every backend plus Gate 1 (mean over samples when a task has several). " +
      "Clean queue = ops with no helper in Keras yet, so no correct answer exists anywhere." + ex
    : "pass@1 = share of tasks whose answer passes (Keras ops: all Keras tests on every backend plus Gate 1; held-out: all 5 gates on every backend), mean over samples when a task has several. " +
      (HAS_KERAS ? "Clean queue = ops with no helper in Keras yet, so no correct answer exists anywhere." + ex + " " : "") +
      "Held-out = synthetic ops from a verified catalog never used in training, graded by the 5 gates (contract lint, forward parity, autodiff, dtype promotion, JAX jit); " +
      "the run with the best held-out pass@1 is selected (SELECTION_PROTOCOL.md). The Keras-op splits are never used for selection.";

  const fl = $("#flips");
  fl.replaceChildren();
  if (MODELS.length > 1) {
    const a = 0, b = MODELS.length - 1;
    const both = TASKS.filter(t => graded(a, t.id).length && graded(b, t.id).length);
    const passA = t => graded(a, t.id).some(r => r.passed), passB = t => graded(b, t.id).some(r => r.passed);
    const gained = both.filter(t => passB(t) && !passA(t)), lost = both.filter(t => passA(t) && !passB(t));
    const opBtns = list => list.map(t => h("button", {class: "linkish", onclick: () => openTask(t.id)}, t.op));
    const fams = [["Keras ops", t => !isHeldout(t)], ["held-out", isHeldout]].filter(([, f]) => TASKS.some(f));
    const line = (label, list) => {
      const head = h("p", null, h("strong", null, `${label}: ${list.length}`));
      if (fams.length < 2) { if (list.length) head.append(" \u2014 ", ...opBtns(list)); return head; }
      return [head, fams.map(([fam, f]) => {   // one line per family; long lists collapsed
        const l = list.filter(f);
        if (!l.length) return null;
        return h("div", {class: "fam"}, l.length > 20
          ? h("details", null, h("summary", null, `${fam}: ${l.length}`), opBtns(l))
          : [`${fam}: ${l.length} \u2014 `, opBtns(l)]);
      })];
    };
    fl.append(...kids(line(`Solved by ${MODELS[b].name}, not by ${MODELS[a].name}`, gained),
      line(`Solved by ${MODELS[a].name}, not by ${MODELS[b].name}`, lost),
      h("p", {class: "muted small"}, `Compared on the ${both.length} tasks graded for both.`)));
  }
}

function renderCauses() {
  const tasks = baseTasks();
  const rows = ["passed", ...CAUSES, ...HCAUSES, "not graded"];
  const counts = MODELS.map((m, mi) => {
    const c = Object.fromEntries(rows.map(r => [r, 0]));
    for (const t of tasks) {
      const rs = graded(mi, t.id);
      if (!rs.length) { c["not graded"]++; continue; }
      for (const r of rs) c[r.passed ? "passed" : r.cause] = (c[r.passed ? "passed" : r.cause] || 0) + 1 / rs.length;
    }
    return c;
  });
  const has = r => counts.some(c => c[r] > 0);
  const kShown = CAUSES.filter(has), hShown = HCAUSES.filter(has);
  const subH = label => h("tr", {class: "sub-h"}, h("th", {scope: "colgroup", colspan: MODELS.length + 1}, label));
  const both = kShown.length && hShown.length;   // label the two kinds of cause only when both appear
  const shown = ["passed", both ? subH("Keras ops: cause") : null, ...kShown,
    both ? subH("Held-out: grader category") : null, ...hShown, ...(has("not graded") ? ["not graded"] : [])].filter(Boolean);
  const isH = new Set(HCAUSES);
  const value = r => r === "passed" ? "pass" : r === "not graded" ? "na" : "cause:" + r;
  const scope = SPLIT[state.split].label + (state.module ? ` \u00b7 ${state.module}` : "");
  $("#causes-h").textContent = `Outcomes \u00b7 ${scope === "All" ? "all" : scope} (${tasks.length} tasks)`;
  $("#causes").replaceChildren(
    h("thead", null, h("tr", null, h("th", {scope: "col"}, "Outcome"), MODELS.map((m, mi) => h("th", {scope: "col"}, swatch(mi), m.name)))),
    h("tbody", null, shown.map(r => r instanceof Node ? r : h("tr", null,
      h("th", {scope: "row", title: HELP[r] || ""}, isH.has(r) ? h("code", null, r) : r),
      MODELS.map((m, mi) => {
        const n = counts[mi][r] || 0, v = value(r), on = state.outcome[mi] === v;
        return h("td", null, h("button", {class: "cnt-btn", disabled: n === 0 && !on, "aria-pressed": on ? "true" : "false",
          "aria-label": `${m.name}: ${fmtNum(n)} ${r}. Filter`, title: HELP[r] || "",
          onclick: () => { setOutcome(mi, on ? "" : v); }}, fmtNum(n)));
      })))));
}

/* ---------- filters ---------- */
const outcomeSelects = [];
function renderFilters() {
  const nav = $("#filters");
  const seg = h("div", {class: "seg"}, SPLITS_SHOWN.map(s => h("label", null,
    h("input", {type: "radio", name: "split", value: s.id, checked: s.id === state.split,
      onchange: e => { state.split = e.target.value; update(); }}),
    h("span", null, s.label, h("small", null, TASKS.filter(s.test).length)))));
  const modules = [...new Set(TASKS.map(t => t.module))].sort();
  const modSel = h("select", {id: "f-module", onchange: e => { state.module = e.target.value; update(); }},
    h("option", {value: ""}, "All modules"),
    modules.map(m => h("option", {value: m}, `${m} (${TASKS.filter(t => t.module === m).length})`)));
  const present = list => list.filter(c => MODELS.some((m, mi) => TASKS.some(t => graded(mi, t.id).some(r => !r.passed && r.cause === c))));
  const presentCauses = present(CAUSES), presentH = present(HCAUSES);
  const modelSels = MODELS.map((m, mi) => {
    const anyNa = TASKS.some(t => !graded(mi, t.id).length);
    const sel = h("select", {id: "f-model-" + mi, onchange: e => setOutcome(mi, e.target.value)},
      h("option", {value: ""}, "any result"),
      h("option", {value: "pass"}, "passed"),
      h("option", {value: "fail"}, "failed (any cause)"),
      HAS_KERAS ? h("optgroup", {label: HAS_HELDOUT ? "failure cause (Keras ops)" : "failure cause"},
        (presentCauses.length ? presentCauses : CAUSES).map(c => h("option", {value: "cause:" + c}, c))) : null,
      presentH.length ? h("optgroup", {label: "held-out grader category"}, presentH.map(c => h("option", {value: "cause:" + c}, c))) : null,
      anyNa ? h("option", {value: "na"}, "not graded") : null);
    outcomeSelects[mi] = sel;
    return h("label", {class: "fld"}, h("span", {class: "flabel"}, swatch(mi), m.name), sel);
  });
  const search = h("input", {type: "search", id: "f-q", placeholder: "Search op name", "aria-label": "Search op name",
    oninput: e => { state.q = e.target.value; update(); },
    onkeydown: e => { if (e.key === "Escape") { e.target.value = ""; state.q = ""; update(); } }});
  const reset = h("button", {class: "btn", type: "button", onclick: resetFilters}, "Reset");
  nav.replaceChildren(
    h("fieldset", null, h("legend", null, "Split"), seg),
    h("label", {class: "fld"}, h("span", {class: "flabel"}, "Module"), modSel),
    ...modelSels,
    search, reset,
    h("span", {class: "count", id: "count", "aria-live": "polite"}));
}
function setOutcome(mi, v) {
  state.outcome[mi] = v;
  if (outcomeSelects[mi]) outcomeSelects[mi].value = v;
  update();
}
function resetFilters() {
  state.split = "all"; state.module = ""; state.q = ""; state.outcome = MODELS.map(() => "");
  renderFilters(); update();
}

/* ---------- list ---------- */
const list = $("#task-list");
function renderList() {
  list.replaceChildren();
  for (const [g, label] of GROUPS) {
    const items = visible.filter(t => t.group === g);
    if (!items.length) continue;
    const hid = "grp-" + g;
    list.append(h("div", {role: "group", "aria-labelledby": hid},
      h("div", {class: "grp-h", id: hid}, `${label} \u00b7 ${items.length}`),
      items.map(t => {
        const sel = t.id === state.sel;
        const sts = MODELS.map((m, mi) => status(mi, t.id));
        return h("div", {role: "option", id: optId(t.id), class: "opt" + (sel ? " sel" : ""), "aria-selected": sel ? "true" : "false",
            "data-id": t.id, "aria-label": `${t.op}, ${t.module}. ` + MODELS.map((m, mi) => `${m.name}: ${sts[mi].long}`).join("; "),
            onclick: () => { select(t.id); list.focus({preventScroll: true}); }},
          h("span", {class: "opt-name"}, t.op, h("small", null, t.module)),
          sts.map((s, mi) => h("span", {class: "pill " + s.kind, title: `${MODELS[mi].name}: ${s.long}`, "aria-hidden": "true"},
            MODELS.length > 1 ? s.sym : `${s.sym} ${s.short}`)));
      })));
  }
  if (!visible.length) { list.append(h("div", {class: "empty"}, "No tasks match these filters.")); list.removeAttribute("aria-activedescendant"); }
  else if (state.sel) list.setAttribute("aria-activedescendant", optId(state.sel));
}
list.addEventListener("keydown", e => {
  if (!visible.length) return;
  const ids = visible.map(t => t.id);
  let i = ids.indexOf(state.sel);
  switch (e.key) {
    case "ArrowDown": i = Math.min(ids.length - 1, i + 1); break;
    case "ArrowUp": i = Math.max(0, i - 1); break;
    case "Home": i = 0; break;
    case "End": i = ids.length - 1; break;
    case "PageDown": i = Math.min(ids.length - 1, i + 10); break;
    case "PageUp": i = Math.max(0, i - 10); break;
    case "Enter": case " ": e.preventDefault(); { const t = $("#detail-title"); if (t) t.focus(); } return;
    default: return;
  }
  e.preventDefault();
  select(ids[i]);
});

function select(id) {
  state.sel = id;
  for (const el of list.querySelectorAll('[role="option"]')) {
    const on = el.getAttribute("data-id") === id;
    el.classList.toggle("sel", on);
    el.setAttribute("aria-selected", on ? "true" : "false");
    if (on) { list.setAttribute("aria-activedescendant", el.id); el.scrollIntoView({block: "nearest"}); }
  }
  renderDetail();
  setHash();
}
function openTask(id) {
  if (!visible.some(t => t.id === id)) { // make sure it is in the list
    state.split = "all"; state.module = ""; state.q = ""; state.outcome = MODELS.map(() => "");
    renderFilters(); state.sel = id; update();
  }
  setView("tasks");
  select(id);
  const d = $("#detail"); d.scrollIntoView({block: "start"});
  const t = $("#detail-title"); if (t) t.focus({preventScroll: true});
}

/* ---------- detail ---------- */
function renderDetail() {
  const d = $("#detail");
  const t = BY_ID.get(state.sel);
  if (!t) { d.replaceChildren(h("p", {class: "muted"}, visible.length ? "Select a task." : "No tasks match these filters.")); return; }
  const meta = h("div", {class: "meta"},
    h("span", {class: "tag"}, t.module), h("span", {class: "tag"}, GROUP_LABEL[t.group]),
    t.pr ? h("span", {class: "tag"}, "merged ", h("a", {href: `https://github.com/keras-team/keras/pull/${t.pr}`, target: "_blank", rel: "noopener noreferrer"}, `PR #${t.pr}`), t.date ? ` on ${t.date}` : "") : null,
    t.domain ? h("span", {class: "tag", title: "Input domain the gates test on"}, `inputs: ${t.domain}`) : null);
  const notes = [];
  if (t.group === "exposed") notes.push(h("p", {class: "note warn"}, "Exposed op: some training function implements the same core formula. Graded and shown, but excluded from the clean-queue headline."));
  if (t.group === "clean") notes.push(h("p", {class: "note info"}, "Queue op: Keras has no backend-agnostic helper for it yet, so there is no reference answer."));
  if (isHeldout(t)) notes.push(h("p", {class: "note info"}, "Held-out synthetic op: an applied-science formula from a verified catalog that was never used in training. Graded by the 5 gates on every backend; this split is the pre-registered model-selection metric."));
  const ans = h("div", {class: "answers", style: `--n: ${MODELS.length}`}, MODELS.map((m, mi) => renderAnswer(mi, t)));
  const refTitle = isHeldout(t) ? "Verified reference solution" : "Merged Keras reference";
  const ref = t.gold ? h("section", {class: "ref", "aria-label": refTitle},
    h("h3", null, refTitle),
    h("p", {class: "sub"}, isHeldout(t)
      ? "The catalog's verified helper (never in the training data). Gates 3 and 4 compare each answer's gradients and output dtype with it; Gate 2 compares outputs with the NumPy reference."
      : "The helper as merged into Keras" + (t.pr ? ` (PR #${t.pr}${t.date ? ", " + t.date : ""})` : "") + ". Models never saw it: it was merged after the training cut-off."),
    codeBlock(t.gold, null, refTitle + " code")) : null;
  d.replaceChildren(...kids(
    h("div", {class: "task-h"}, h("h2", {id: "detail-title", tabindex: "-1"}, h("code", null, `_${t.op}(${t.signature})`)), meta),
    notes,
    h("pre", {class: "doc", "aria-label": "Docstring"}, t.docstring || "(no docstring)"),
    t.ref_impl ? h("details", null, h("summary", null, "NumPy-backend implementation (given in the prompt)"), codeBlock(t.ref_impl, null, "NumPy-backend implementation")) : null,
    h("details", null, h("summary", null, "Full prompt"), h("pre", {class: "plain"}, (META.prompt_head || "") + (t.prompt_tail || ""))),
    ans, ref));
}

function verdict(r) {
  if (!r.graded) return h("span", {class: "verdict na"}, "Not graded");
  if (r.passed) return h("span", {class: "verdict pass", title: HELP.passed}, "\u2713 Passed");
  return h("span", {class: "verdict fail", title: HELP[r.cause] || ""}, `\u2717 Failed \u00b7 ${r.cause}`);
}

function renderAnswer(mi, t) {
  const m = MODELS[mi];
  const rs = recs(mi, t.id);
  const head = h("div", {class: "ans-h"}, swatch(mi), h("h3", null, m.name));
  const col = h("section", {class: "ans", "aria-label": `${m.name} answer`}, head);
  if (!rs.length) { head.append(verdict({graded: false})); col.append(h("p", {class: "muted small"}, "No answer and no grade for this task in this model's files.")); return col; }
  const key = mi + "|" + t.id;
  const si = Math.min(state.sample[key] || 0, rs.length - 1);
  const r = rs[si];
  head.append(verdict(r));
  if (rs.length > 1) col.append(h("div", {class: "samples", role: "group", "aria-label": "Samples"}, rs.map((x, i) =>
    h("button", {type: "button", "aria-pressed": i === si ? "true" : "false", onclick: () => { state.sample[key] = i; renderDetail(); }},
      `sample ${x.s} ${x.graded ? (x.passed ? "\u2713" : "\u2717") : "\u2013"}`))));
  if (r.graded) {
    if (r.cause && !r.passed && HELP[r.cause]) col.append(h("p", {class: "sub", style: "margin:-4px 0 8px"}, HELP[r.cause]));
    if (r.gates) col.append(...kids(h("h4", null, "Gates per backend"), gateStrip(r)));
    else col.append(...kids(h("h4", null, "Keras tests per backend"), backendStrip(r), gate1(r)));
    if (r.fails && r.fails.length) col.append(failures(r));
  } else col.append(h("p", {class: "muted small"}, "Answer present, but no graded result for it."));
  col.append(...kids(answerText(r)));
  return col;
}

function backendStrip(r) {
  if (!r.backends || !r.backends.length) {
    let why = r.category || "not run";
    if (r.category === "syntax_error") why = `the answer does not parse as Python (${r.error || "syntax error"}; line number is in the spliced module)`;
    else if (r.category === "missing_helper") why = "the answer defines no _<op> function";
    return h("div", {class: "strip-none fail"}, h("strong", null, "\u2717 Tests not run: "), why);
  }
  const ul = h("ul", {class: "strip", style: `--nb: ${r.backends.length}`});
  for (const [name, p, f, s, err] of r.backends) {
    let kind, text, aria;
    if (err) { kind = "fail"; text = "\u2717 import error"; aria = `${name}: the test session errored before running tests`; }
    else if (p + f === 0) { kind = "na"; text = "\u2013 no tests"; aria = `${name}: no tests ran`; }
    else if (f > 0) { kind = "fail"; text = `\u2717 ${p}/${p + f}`; aria = `${name}: ${p} of ${p + f} tests passed`; }
    else { kind = "pass"; text = `\u2713 ${p}/${p + f}`; aria = `${name}: all ${p} tests passed`; }
    if (s) aria += `, ${s} skipped`;
    ul.append(h("li", {class: kind, "aria-label": aria, title: aria}, h("span", {class: "be"}, name), h("span", {class: "num"}, text), s ? h("span", {class: "on"}, `+${s} skipped`) : null));
  }
  return [ul, r.n_tests != null ? h("p", {class: "sub"}, `${r.n_tests} Keras tests selected for this op on each backend (passed/run).`) : null];
}

function gateStrip(r) {   // held-out: per-backend result of the 5 gates
  if (!r.gates.length) return h("div", {class: "strip-none fail"}, h("strong", null, "✗ No gate results: "), r.category || "missing");
  const ul = h("ul", {class: "strip", style: `--nb: ${r.gates.length}`});
  for (const [name, ok, cat] of r.gates) {
    const aria = ok ? `${name}: all gates passed` : `${name}: failed, ${cat}`;
    ul.append(h("li", {class: ok ? "pass" : "fail", "aria-label": aria, title: ok || !HELP[cat] ? aria : `${aria}. ${HELP[cat]}`},
      h("span", {class: "be"}, name), h("span", {class: "num gcat"}, ok ? "✓ all gates" : `✗ ${cat}`)));
  }
  return [ul, h("p", {class: "sub"}, "Gates: 1 contract lint, 2 forward parity with the NumPy reference, 3 autodiff (JAX), 4 dtype promotion, 5 jax.jit (JAX). Shown: the first failing gate's category on each backend.")];
}

function gate1(r) {
  const g = r.gate1;
  if (!g) return null;
  const det = (g.details || []).filter(x => !/^All Gate-1 contract checks passed/.test(x));
  return [h("h4", null, "Gate 1 (style / contract lint)"),
    h("div", {class: "g1"},
      h("span", {class: "pill " + (g.passed ? "pass" : "fail")}, g.passed ? "\u2713 passed" : "\u2717 " + String(g.category || "failed").replace(/_/g, " ")),
      det.length ? h("ul", null, det.map(x => h("li", null, x))) : null),
    r.notes && r.notes.length ? h("details", null, h("summary", null, "Grader notes"), h("pre", {class: "plain"}, r.notes.join("\n"))) : null];
}

function failures(r) {
  const nb = (r.gates || r.backends || []).length;
  const item = f => h("li", null, h("code", {class: "tid"}, f.t),
    h("span", {class: "on"}, f.b.length === nb && nb > 1 ? `on all ${nb} backends` : "on " + f.b.join(", ")),
    h("pre", {class: "msg"}, f.m));
  const first = r.fails.slice(0, 2), rest = r.fails.slice(2);
  const more = r.n_fail_unique > r.fails.length ? ` (first ${r.fails.length} of ${r.n_fail_unique} distinct)` : "";
  return h("div", {class: "fails"}, h("h4", null, (r.gates ? "Gate messages" : "First failures") + more),
    h("ul", null, first.map(item)),
    rest.length ? h("details", null, h("summary", null, `${rest.length} more`), h("ul", null, rest.map(item))) : null);
}

function truncMark(n) { return n ? h("p", null, h("span", {class: "trunc"}, `[truncated: ${n.toLocaleString()} more characters not embedded]`)) : null; }

function answerText(r) {
  const out = [];
  if (r.raw == null) { out.push(h("h4", null, "Answer"), h("p", {class: "muted small"}, "No completion text in the files given.")); return out; }
  if (r.cut) {
    out.push(h("h4", null, "Cut-off output"),
      h("p", {class: "note warn"}, "No closing code fence: the answer hit the token limit before finishing. Raw output below" + (r.raw_more ? `, first ${META.raw_limit.toLocaleString()} characters.` : ".")),
      h("pre", {class: "plain", tabindex: "0", "aria-label": "Cut-off raw output"}, r.raw), truncMark(r.raw_more));
    return out;
  }
  out.push(h("h4", null, "Extracted code"));
  if (r.code_note) out.push(h("p", {class: "note warn"}, r.code_note));
  out.push(codeBlock(r.code || "", r.marks, "Extracted code"));
  if (r.spec) out.push(h("details", null, h("summary", null, "Model's <spec> plan"), h("pre", {class: "plain"}, r.spec)));
  out.push(h("details", null, h("summary", null, "Raw output"), h("pre", {class: "plain"}, r.raw), truncMark(r.raw_more)));
  return out;
}

/* ---------- matrix ---------- */
function renderMatrix() {
  const root = $("#matrix");
  const n = MODELS.length;
  const legend = h("div", {class: "mx-legend"},
    h("span", null, "Each row: op, then one cell per model:"),
    MODELS.map((m, mi) => h("span", null, swatch(mi), m.name)),
    h("span", {class: "pill pass"}, "\u2713 passed"), h("span", {class: "pill fail"}, "\u2717 failed (cause)"), h("span", {class: "pill na"}, "\u2013 not graded"),
    HAS_KERAS ? h("span", null, (HAS_HELDOUT ? "Keras-op causes: " : "Causes: ") + Object.entries(SHORT).map(([k, v]) => `${v} = ${k}`).join(", ")) : null,
    HAS_HELDOUT ? h("span", null, "Held-out categories: " + HCAUSES.filter(c => MODELS.some((m, mi) => TASKS.some(t => graded(mi, t.id).some(r => !r.passed && r.cause === c))))
      .map(c => `${shortCause(c)} = ${c}`).join(", ")) : null);
  const secs = GROUPS.map(([g, label]) => {
    const items = visible.filter(t => t.group === g);
    if (!items.length) return null;
    const head = h("div", {class: "mx-row mx-head", "aria-hidden": "true", style: `--n: ${n}`}, h("span", null, "op"), MODELS.map(m => h("span", null, m.name)));
    return h("section", {class: "mx-sec", "aria-label": label},
      h("h3", null, label, h("small", null, `${items.length} ops`)),
      h("div", {class: "mx-grid", style: `--mxw: ${150 + n * 86}px`}, head,
        items.map(t => h("div", {class: "mx-row", style: `--n: ${n}`},
          h("button", {class: "mx-op", type: "button", title: `${t.op} (${t.module})`, onclick: () => openTask(t.id)}, t.op),
          MODELS.map((m, mi) => {
            const s = status(mi, t.id);
            return h("button", {class: "mx-cell " + s.kind, type: "button", title: `${m.name}: ${s.long}`,
              "aria-label": `${t.op}, ${m.name}: ${s.long}`, onclick: () => openTask(t.id)}, `${s.sym} ${s.short}`);
          })))));
  });
  root.replaceChildren(...kids(legend, secs.filter(Boolean).length ? secs : h("p", {class: "muted"}, "No tasks match these filters.")));
}

/* ---------- views, hash, update ---------- */
function setView(v) {
  state.view = v;
  for (const [id, panel] of [["tasks", "view-tasks"], ["matrix", "view-matrix"]]) {
    const tab = $("#tab-" + id), on = id === v;
    tab.setAttribute("aria-selected", on ? "true" : "false");
    tab.tabIndex = on ? 0 : -1;
    $("#" + panel).hidden = !on;
  }
  if (v === "matrix") renderMatrix();
  setHash();
}
for (const id of ["tasks", "matrix"]) {
  const tab = $("#tab-" + id);
  tab.addEventListener("click", () => setView(id));
  tab.addEventListener("keydown", e => {
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      const next = id === "tasks" ? "matrix" : "tasks";
      setView(next); $("#tab-" + next).focus();
    }
  });
}
function setHash() {
  const hsh = state.view === "matrix" ? "#matrix" : state.sel ? "#task=" + encodeURIComponent(state.sel) : "";
  try { history.replaceState(null, "", hsh || location.pathname); } catch (e) { /* file:// in some browsers */ }
}

function update() {
  visible = computeVisible();
  if (!visible.some(t => t.id === state.sel)) state.sel = visible.length ? visible[0].id : null;
  renderList();
  renderDetail();
  renderCauses();
  if (state.view === "matrix") renderMatrix();
  $("#count").textContent = `Showing ${visible.length} of ${TASKS.length} tasks`;
  const sel = list.querySelector(".opt.sel");
  if (sel) sel.scrollIntoView({block: "nearest"});
  setHash();
}

document.addEventListener("keydown", e => {
  const tag = (e.target.tagName || "").toLowerCase();
  if (e.key === "/" && !["input", "select", "textarea"].includes(tag)) { e.preventDefault(); $("#f-q").focus(); }
});

function renderFooter() {
  const f = $("#footer");
  f.replaceChildren(...kids(
    h("p", null, `Built ${META.built} from ${META.tasks_file} (${TASKS.length} tasks). ` + (!HAS_HELDOUT ? "Failure causes use the same rules as scripts/summarize_results.py."
      : (HAS_KERAS ? "Failure causes of Keras-op tasks use the same rules as scripts/summarize_results.py; held-out" : "Held-out") + " tasks show the grader's own category (scripts/heldout_eval.py).")),
    MODELS.map((m, mi) => h("p", null, swatch(mi), h("strong", null, m.name), ": results ", m.sources.results.join(", ") || "none",
      "; answers ", m.sources.completions.join(", ") || "none")),
    h("p", null, `Raw outputs longer than ${META.raw_limit.toLocaleString()} characters are truncated in this page, with a marker. Self-contained: no network requests.`)));
}

/* ---------- init ---------- */
renderHeader();
renderFilters();
renderFooter();
const hash = decodeURIComponent(location.hash.slice(1));
if (hash.startsWith("task=") && BY_ID.has(hash.slice(5))) state.sel = hash.slice(5);
update();
if (hash === "matrix") setView("matrix");
})();
</script>
</body>
</html>
'''

if __name__ == "__main__":
    main()
