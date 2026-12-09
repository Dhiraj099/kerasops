"""Verify synthetic decomposition tasks with the 5 gates on several backends,
then emit Adaption-ready SFT rows (decompose + repair variants).

  python synth_build.py --catalog synth_catalog_seed --backends numpy,jax,mlx,openvino \
      --out ../data/synth_rows.jsonl

Rows:
  decompose      prompt = shared build_prompt (docstring only)
  decompose_ref  prompt + one-line NumPy/SciPy semantics reference
  repair         prompt + failing attempt + verifier report -> fixed code
                 (attempts = task's naive_code + generic mutations; each mutation
                  is kept only if the gates really reject it)
A task's rows are emitted only if the verified code passes every gate on every backend.
"""
import argparse
import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dataset_schema_and_dpo import OpExample, build_completion, build_prompt  # noqa: E402

BANNED = {  # eval ops (recent gold + queue) and their aliases must never appear in training
    "corrcoef", "correlate", "divide_no_nan", "dstack", "empty_like", "exp2", "fabs", "fliplr", "flipud",
    "gcd", "geomspace", "hamming", "hanning", "histogram", "hypot", "i0", "inner",
    "kaiser", "lcm", "ldexp", "logaddexp2", "logspace", "nan_to_num", "ptp", "sinc", "trace", "trapezoid",
    "tri", "tril", "vander", "vdot", "logsumexp", "rsqrt", "cdist", "rgb_to_grayscale",
}

NEAR_DUPLICATE_EXCLUDE = {  # task names too close to an eval op (technique leakage), skipped with reason
    "pearson_pair_axis": "corrcoef", "reverse_first_axis": "flipud", "reverse_last_axis": "fliplr",
    "softmax_entropy_axis": "implements log-sum-exp (logsumexp)", "log_softmin_last": "implements log-sum-exp (logsumexp)",
    # batch 2 (2026-12-09)
    "causal_strict_lower_mask": "tri (k=-1)", "strict_upper_mask_last": "tri (arange-comparison mask)",
    "cross_gram_pair": "inner (2-D)", "spatial_flip_width_img": "fliplr", "channel_reverse_img": "fliplr/flipud",
    "channel_mean_img": "rgb_to_grayscale (unweighted)", "floor_div_safe": "divide_no_nan (returns 0 on zero divisor)",
    "autocov_lag_axis": "correlate", "autocorr_lag_axis": "correlate/corrcoef", "image_exposure_scale": "ldexp (x * 2**n)",
    # run-2 batch (gemini_7/8, 2026-12-09)
    "max_minus_min_pair": "ptp (max - min)", "dot_mean_pair_reduce": "inner/vdot (dot product)",
    "img_channel_dot_df": "inner/vdot (dot product)", "circular_lag_prod_mean_k": "correlate (lag product)",
    "circular_cross_lag_sum": "correlate (cross lag product)", "manhattan_grid_from_last": "cdist (|i-j| grid)",
    "sq_dist_grid_from_last": "cdist ((i-j)^2 grid)", "exp_toeplitz_from_last": "cdist (|i-j| grid kernel)",
    "row_index_matrix_from_last": "meshgrid", "col_index_matrix_from_last": "meshgrid",
    "img_channel_sum_df": "rgb_to_grayscale (channel reduction twin)", "img_channel_blend_mean_df": "rgb_to_grayscale (channel mean)",
}

WORKER = r'''
import json, sys, numpy as np, scipy as sp, scipy.special
sys.path.insert(0, HERE)
from op_gate_checks import verify_op_callable
import keras.src.ops.numpy as kmod
from keras.src import backend
from keras.src.backend import config
tasks = json.loads(sys.stdin.read())
B = backend.ops.numpy

def kmap(domain, i, x):
    if domain == "positive" or (domain == "positive_first" and i == 0):
        return B.add(B.abs(x), backend.ops.cast(1, x.dtype))
    if domain == "nonneg":
        return B.abs(x)
    if domain == "unit":
        x2 = B.square(x)
        return B.divide(x2, B.add(x2, 1.0))
    return x

def nmap(domain, i, x):
    x = np.asarray(x)
    if domain == "positive" or (domain == "positive_first" and i == 0):
        return (np.abs(x) + np.array(1, dtype=x.dtype)).astype(x.dtype)
    if domain == "nonneg":
        return np.abs(x)
    if domain == "unit":
        return np.square(x) / (np.square(x) + 1.0)
    return x

out = []
for t in tasks:
    ns = dict(vars(kmod))
    try:
        exec(t["code"], ns)
        fn = ns["_" + t["name"]]
    except Exception as e:
        out.append({"name": t["name"], "attempt": t["attempt"], "passed": False,
                    "failure_category": "exec_error", "details": [repr(e)[:300]]}); continue
    dom = t["domain"]
    cand = lambda *xs, fn=fn, dom=dom: fn(*[kmap(dom, i, x) for i, x in enumerate(xs)])
    nat = None
    if t.get("native_code"):  # grading mode: verified reference helper as the gradient/dtype reference
        ns2 = dict(vars(kmod)); exec(t["native_code"], ns2)
        nfn = ns2["_" + t["name"]]
        nat = lambda *xs, nfn=nfn, dom=dom: nfn(*[kmap(dom, i, x) for i, x in enumerate(xs)])
    ref_expr = t["ref"]
    def ref(*xs, dom=dom, ref_expr=ref_expr):
        xs = [nmap(dom, i, x) for i, x in enumerate(xs)]
        env = {"np": np, "sp": sp, "x": xs[0], "y": xs[1] if len(xs) > 1 else None}
        with np.errstate(all="ignore"):
            return eval(ref_expr, env)
    with np.errstate(all="ignore"):
        rep = verify_op_callable(t["name"], cand, ref, source_code=t["source"], arity=t["arity"],
                                 differentiable=t["differentiable"], float_output=t["float_output"],
                                 test_special_floats=(dom == "any"), native_fn=nat)
    d = rep.to_dict()
    out.append({"name": t["name"], "attempt": t["attempt"], "passed": d["passed"],
                "failure_category": d["failure_category"],
                "details": [x for g in d["gates"] if not g["passed"] for x in g["details"]][:3]})
print("@@RESULT@@" + json.dumps(out))
'''


def reference_function(t):
    """A small NumPy/SciPy reference function shaped like the eval prompts' numpy-backend block."""
    params = [p.strip() for p in t["signature"].split(",") if p.strip()]
    names = [p.split("=")[0].strip() for p in params]
    pos = [n for n, p in zip(names, params) if "=" not in p][: t["arity"]]
    lines = [f"def {t['name']}({t['signature']}):"]
    alias = dict(zip(["x", "y"], pos))
    if any(k != v for k, v in alias.items()):
        lines.append(f"    {', '.join(alias)} = {', '.join(alias.values())}")
    lines.append(f"    return {t['ref']}")
    return "\n".join(lines)


def mutations(t):
    code = t["code"]
    muts = []
    if t.get("naive_code"):
        muts.append(("naive_single_where", t["naive_code"]))
    lines = code.splitlines()
    if len(lines) > 3 and "_use_backend_agnostic_ops" in lines[1]:
        muts.append(("drop_guard", "\n".join(lines[:1] + lines[3:])))
    if "backend.ops.numpy." in code:
        muts.append(("public_api", "from keras import ops\n\n" + code.replace("backend.ops.numpy.", "ops.", 2)))
    no_dtype = "\n".join(l for l in lines if "promote_to_float_dtype" not in l and not re.match(r"\s+\w+ = backend\.ops\.cast\(\w+, dtype\)", l))
    if no_dtype != code and "dtype" not in no_dtype.split("\n", 3)[-1]:
        muts.append(("drop_dtype_promotion", no_dtype))
    return muts


def all_mutations(t, mutation_set):
    """'base' = the v1-v3 mutations; 'v4' = only the v4 families (mutations_v4.py); 'all' = both."""
    out = []
    if mutation_set in ("base", "all"):
        out += mutations(t)
    if mutation_set in ("v4", "all"):
        import mutations_v4
        out += mutations_v4.mutations(t)
    return out


def run_backend(backend_name, jobs, python):
    env = dict(os.environ, KERAS_BACKEND=backend_name, JAX_PLATFORMS="cpu")
    proc = subprocess.run([python, "-c", f"HERE={str(HERE)!r}\n" + WORKER], input=json.dumps(jobs),
                          capture_output=True, text=True, env=env, timeout=1800)
    m = re.search(r"@@RESULT@@(.*)", proc.stdout)
    if not m:
        raise RuntimeError(f"[{backend_name}] worker failed:\n{proc.stderr[-2000:]}")
    return json.loads(m.group(1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--catalog", default="synth_catalog_seed")
    p.add_argument("--backends", default="numpy,jax,mlx,openvino")
    p.add_argument("--out", required=True)
    p.add_argument("--python", default=os.environ.get("KOPS_PYTHON", sys.executable))
    p.add_argument("--mutation-set", default="base", choices=["base", "v4", "all"])
    a = p.parse_args()
    tasks = importlib.import_module(a.catalog).TASKS
    skipped = [t["name"] for t in tasks if t["name"] in NEAR_DUPLICATE_EXCLUDE]
    tasks = [t for t in tasks if t["name"] not in NEAR_DUPLICATE_EXCLUDE]
    if skipped:
        print("skipped near-duplicates of eval ops:", {n: NEAR_DUPLICATE_EXCLUDE[n] for n in skipped})
    for t in tasks:
        assert t["name"] not in BANNED, f"eval op in synthetic catalog: {t['name']}"
    jobs = []
    for t in tasks:
        good_src = f"<spec>\n{t['spec']}\n</spec>\n```python\n{t['code']}\n```"
        jobs.append(dict(t, attempt="verified", source=good_src))
        for mname, mcode in all_mutations(t, a.mutation_set):
            jobs.append(dict(t, attempt=mname, code=mcode, source=f"```python\n{mcode}\n```"))
    results = {}
    for b in a.backends.split(","):
        for r in run_backend(b, jobs, a.python):
            results.setdefault((r["name"], r["attempt"]), {})[b] = r
    rows, report = [], []
    for t in tasks:
        good = results[(t["name"], "verified")]
        ok = all(r["passed"] for r in good.values())
        report.append({"task": t["name"], "verified_all_backends": ok,
                       "failures": {b: (r["failure_category"], r["details"][:1]) for b, r in good.items() if not r["passed"]}})
        if not ok:
            continue
        ex = OpExample(t["name"], t["module"], t["signature"], t["docstring"], t["spec"], t["code"],
                       "synthetic_numpy_decomp", "train")
        completion = build_completion(ex)
        base_prompt = build_prompt(ex)
        rows.append({"kind": "decompose", "op_name": t["name"], "prompt": base_prompt, "completion": completion})
        ref_ex = OpExample(t["name"], t["module"], t["signature"], t["docstring"], t["spec"], t["code"],
                           "synthetic_numpy_decomp", "train", reference_impl=reference_function(t))
        ref_prompt = build_prompt(ref_ex)
        rows.append({"kind": "decompose_ref", "op_name": t["name"], "prompt": ref_prompt, "completion": completion})
        for mname, mcode in all_mutations(t, a.mutation_set):
            per_b = results[(t["name"], mname)]
            failing = [r for r in per_b.values() if not r["passed"]]
            report[-1].setdefault("mutations", {})[mname] = (
                f"rejected on {len(failing)}/{len(per_b)} backends" + (f": {failing[0]['failure_category']}" if failing else " (NOT caught -> dropped)"))
            if not failing:
                continue
            fr = failing[0]
            repair_prompt = (base_prompt.split("\n\nWrite the `<spec>` plan", 1)[0]
                             + f"\n\nA previous attempt failed verification:\n```python\n{mcode}\n```\n"
                             f"Verifier report: {fr['failure_category']}: {' | '.join(fr['details'])[:400]}\n\n"
                             f"Write the corrected `<spec>` plan and backend-agnostic `_{t['name']}` implementation.")
            rows.append({"kind": "repair", "op_name": t["name"], "mutation": mname,
                         "failure_category": fr["failure_category"], "prompt": repair_prompt, "completion": completion})
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(report, indent=1))
    kinds = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print(f"verified tasks: {sum(x['verified_all_backends'] for x in report)}/{len(tasks)} | rows: {len(rows)} {kinds}")


if __name__ == "__main__":
    main()
