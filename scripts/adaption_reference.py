#!/usr/bin/env python3
"""Large-model reference (SELECTION_PROTOCOL_ADDENDUM_5.md): one greedy answer per task from the largest model
Adaption hosts, on the same prompts as our runs. Descriptive only: it changes no selection and no released model.

Run it on your own computer from the kops folder, with your key in the environment (never share it):

  pip install adaption                    # the SDK
  export ADAPTION_API_KEY=...
  python scripts/adaption_reference.py                 # lists the hosted models, picks one by the addendum's rule,
                                                       # answers the 53 Keras ops + 103 held-out v2 tasks
  python scripts/adaption_reference.py --list          # only list the hosted models
  python scripts/adaption_reference.py --model <id>    # override the pick (the addendum says when that is allowed)

Output: runs/completions_ref_<model>.jsonl (same format as our runs' completions; resumable: re-run to finish).
Send that file to Claude. It holds model answers only, no key.
"""
import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK_FILES = ["data/tasks_eval_v2.jsonl", "data/tasks_heldout_v2.jsonl"]   # 53 Keras ops + 103 held-out v2
MAX_TOKENS = 4096            # more than our runs' 1,536, so a cut-off answer is not why the reference fails
TEMPERATURE = 0.0


def params_b(model_id: str) -> float:
    """Total parameters in billions, read from the id (e.g. 'Qwen3.5-397B-A17B' -> 397); 0 if not stated."""
    m = re.findall(r"(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])", model_id.replace("_", "-"))
    return max((float(x) for x in m), default=0.0)


def pick(ids):
    """Addendum 5 rule: the largest Qwen3.5 model (same family as our base); if none, the largest model overall."""
    qwen35 = [i for i in ids if "qwen3.5" in i.lower() and params_b(i) > 0]
    pool = qwen35 or [i for i in ids if params_b(i) > 0]
    if not pool:
        sys.exit("No hosted model states its size in its id; run with --model <id> (see --list).")
    return max(pool, key=params_b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tasks", nargs="+", default=TASK_FILES, help="task files (default: the 53 Keras ops + held-out v2)")
    ap.add_argument("--tag", default="", help="suffix for the output file, e.g. fresh (SELECTION_PROTOCOL_ADDENDUM_7.md)")
    a = ap.parse_args()

    from adaption import Adaption
    client = Adaption()
    hosted = client.models.list(type="hosted").data
    ids = sorted(m.id for m in hosted)
    print("Hosted models:")
    for m in sorted(hosted, key=lambda m: -params_b(m.id)):
        print(f"  {m.id:55s} {params_b(m.id):>7.1f}B  {m.display_name or ''}")
    if a.list:
        return
    model = a.model or pick(ids)
    print(f"\nReference model: {model}" + ("  (picked by the addendum's rule)" if not a.model else "  (--model)"))

    tasks = [json.loads(l) for f in a.tasks for l in open(ROOT / f)]
    out = ROOT / "runs" / f"completions_ref_{re.sub(r'[^A-Za-z0-9.]+', '_', model)}{'_' + a.tag if a.tag else ''}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["task_id"] for l in open(out) if l.strip()}
    todo = [t for t in tasks if t["task_id"] not in done]
    print(f"{len(tasks)} tasks, {len(done)} already done, {len(todo)} to go -> {out}")
    lock = threading.Lock()
    effort = {"value": "none"}      # reasoning off, like our runs (enable_thinking=False), if the model allows it

    def ask(t):
        for attempt in range(5):
            kw = dict(model=model, messages=[{"role": "user", "content": t["prompt"]}],
                      temperature=TEMPERATURE, max_completion_tokens=MAX_TOKENS)
            if effort["value"]:
                kw["reasoning_effort"] = effort["value"]
            try:
                r = client.chat.completions.create(**kw)
                ch = r.choices[0]
                row = {"task_id": t["task_id"], "sample_id": 0, "raw_output": ch.message.content or "",
                       "model": model, "adapter": None, "temperature": TEMPERATURE,
                       "max_completion_tokens": MAX_TOKENS, "reasoning_effort": effort["value"],
                       "finish_reason": ch.finish_reason,
                       "usage": r.usage.model_dump() if hasattr(r.usage, "model_dump") else None}
                with lock:
                    with open(out, "a") as f:
                        f.write(json.dumps(row) + "\n")
                return ch.finish_reason
            except Exception as e:
                msg = getattr(e, "message", None) or str(e)
                if effort["value"] and "reasoning" in msg.lower():
                    print(f"  model rejects reasoning_effort={effort['value']!r}; using its default from now on")
                    effort["value"] = None
                    continue
                wait = 5 * (attempt + 1)
                print(f"  {t['task_id']}: {type(e).__name__}: {msg[:200]} (retry in {wait}s)")
                time.sleep(wait)
        return "error"

    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for i, fr in enumerate(ex.map(ask, todo), 1):
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} ({time.time() - t0:.0f}s)")
    rows = [json.loads(l) for l in open(out)]
    print(f"\nDone: {len(rows)}/{len(tasks)} answers in {out.name}; cut off (finish_reason=length): "
          f"{sum(r['finish_reason'] == 'length' for r in rows)}; empty: {sum(not r['raw_output'] for r in rows)}")
    print("Send this file to Claude for grading.")


if __name__ == "__main__":
    main()
