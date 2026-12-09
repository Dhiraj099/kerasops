"""Build eval task files and the gold training split.

  data/tasks_eval.jsonl   eval_recent_gold (merged on/after CUTOFF) + eval_queue
  data/train_gold.jsonl   older merged helpers (prompt + verified gold code; <spec> added later)

Prompts come from dataset_schema_and_dpo.build_prompt (shared with Gemini's
dataset builder) so training and evaluation use one format.

Usage: python build_tasks.py <keras_repo>
"""
import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset_schema_and_dpo import OpExample, assert_no_leakage, build_prompt  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"
CUTOFF = "2026-11-04"  # merged on/after this date -> eval_recent_gold (17 ops)
QUEUE = {  # op -> module ; chosen 2026-12-08: no helper, no open PR, >=4 correctness/dtype tests
    "kaiser": "numpy", "lcm": "numpy", "ldexp": "numpy", "logaddexp2": "numpy",
    "logspace": "numpy", "nan_to_num": "numpy", "ptp": "numpy", "sinc": "numpy",
    "trace": "numpy", "trapezoid": "numpy", "tri": "numpy", "tril": "numpy",
    "vander": "numpy", "vdot": "numpy",
    "logsumexp": "math", "rsqrt": "math", "cdist": "math",
    "rgb_to_grayscale": "image",
}
# Added 2026-12-09 (eval v2): composable, >=3 correctness/dtype tests, no near-duplicate in the
# v2 training data (norm, heaviside, bartlett, swapaxes, outer, roll, diff, ... excluded for that reason).
QUEUE2 = {
    "logaddexp": "numpy", "meshgrid": "numpy", "trunc": "numpy", "tensordot": "numpy", "triu": "numpy",
    "unravel_index": "numpy", "count_nonzero": "numpy", "cross": "numpy", "digitize": "numpy",
    "arcsinh": "numpy", "arctanh": "numpy", "arccosh": "numpy", "erfc": "math", "pinv": "linalg",
    "lstsq": "linalg", "rgb_to_hsv": "image", "hsv_to_rgb": "image", "gaussian_blur": "image",
    # pad_images / crop_images excluded: already composed in keras/src/ops/image.py (_pad_images, _crop_images)
}
# Ops a PR could target first: late alphabet / non-numpy, away from the
# maintainer's alphabetical queue (currently at is*).
PR_CANDIDATES = ["ptp", "sinc", "trace", "trapezoid", "tri", "tril", "vander", "vdot",
                 "logsumexp", "rsqrt", "cdist"]


def public_parts(repo, module, op):
    src = (Path(repo) / f"keras/src/ops/{module}.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == op)
    sig = ast.unparse(fn.args)
    doc = ast.get_docstring(fn) or ""
    ref = ""
    np_path = Path(repo) / f"keras/src/backend/numpy/ops/{module}.py"
    if np_path.exists():
        np_src = np_path.read_text()
        for n in ast.parse(np_src).body:
            if isinstance(n, ast.FunctionDef) and n.name == op:
                ref = ast.get_source_segment(np_src, n)
    return sig, doc, ref


def main(repo):
    gold = [json.loads(l) for l in open(DATA / "gold_all.jsonl")]
    tasks, train = [], []
    for g in gold:
        sig, doc, ref = public_parts(repo, g["module"], g["op"])
        code = "\n\n".join([d["source"] for d in g["deps_added_with_helper"]] + [g["helper_source"]])
        split = "eval_recent_gold" if g["date"] >= CUTOFF else "train"
        ex = OpExample(g["op"], g["module"], sig, doc, "", code, "gold_keras_commit", split, ref)
        row = {"task_id": f"gold:{g['op']}", "op": g["op"], "module": g["module"], "split": split,
               "prompt": build_prompt(ex), "reference_completion_code": code,
               "remove_names": [d["name"] for d in g["deps_added_with_helper"]],
               "pr": g["pr"], "date": g["date"], "signature": sig, "docstring": doc,
               "reference_impl": ref}
        (tasks if split != "train" else train).append(row)
    for op, module in QUEUE.items():
        sig, doc, ref = public_parts(repo, module, op)
        ex = OpExample(op, module, sig, doc, "", "", "eval_queue", "eval_queue", ref)
        tasks.append({"task_id": f"queue:{op}", "op": op, "module": module, "split": "eval_queue",
                      "prompt": build_prompt(ex), "remove_names": [], "pr_candidate": op in PR_CANDIDATES,
                      "signature": sig, "docstring": doc, "reference_impl": ref})
    new_tasks = []
    for op, module in QUEUE2.items():
        sig, doc, ref = public_parts(repo, module, op)
        ex = OpExample(op, module, sig, doc, "", "", "eval_queue", "eval_queue", ref)
        new_tasks.append({"task_id": f"queue:{op}", "op": op, "module": module, "split": "eval_queue",
                          "eval_version": 2, "prompt": build_prompt(ex), "remove_names": [],
                          "signature": sig, "docstring": doc, "reference_impl": ref})
    with open(DATA / "tasks_eval_v2.jsonl", "w") as f:
        for r in tasks + new_tasks:
            f.write(json.dumps(r) + "\n")
    with open(DATA / "tasks_eval_new.jsonl", "w") as f:
        for r in new_tasks:
            f.write(json.dumps(r) + "\n")
    print(f"eval v2: {len(tasks) + len(new_tasks)} tasks ({len(new_tasks)} new queue ops; "
          f"{sum(bool(r['reference_impl']) for r in new_tasks)} with numpy reference)")
    assert_no_leakage(
        [OpExample(r["op"], r["module"], "", "", "", "", "", "train") for r in train],
        [OpExample(r["op"], r["module"], "", "", "", "", "", r["split"]) for r in tasks])
    with open(DATA / "tasks_eval.jsonl", "w") as f:
        for r in tasks:
            f.write(json.dumps(r) + "\n")
    with open(DATA / "train_gold.jsonl", "w") as f:
        for r in train:
            f.write(json.dumps(r) + "\n")
    n_ref = sum(bool(r["reference_impl"]) for r in tasks)
    print(f"eval tasks: {len(tasks)} ({sum(r['split']=='eval_recent_gold' for r in tasks)} recent gold, "
          f"{sum(r['split']=='eval_queue' for r in tasks)} queue; {n_ref} with numpy reference) | "
          f"train_gold: {len(train)} | leakage check passed")


if __name__ == "__main__":
    main(sys.argv[1])
