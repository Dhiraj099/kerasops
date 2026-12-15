"""Run 4-AD, step 1 (SELECTION_PROTOCOL_ADDENDUM_6.md): Adaptive Data on run 3's training data, with Keras's
function layout in the blueprint. Run by Dhiraj; needs ADAPTION_API_KEY in the environment. Credits are only
spent by `adapt`.

  python adaptive_data_4ad.py upload        # fresh copy of data/adaption_sft_v4.csv, adapt mode (no credits)
  python adaptive_data_4ad.py quote         # free: credit estimate for adapting every row
  python adaptive_data_4ad.py adapt         # all rows: prompt rephrase off, dedup off, blueprint v2 (spends credits)
  python adaptive_data_4ad.py download      # -> ./adaptive_4ad/ ; send Claude the .jsonl and the printed output

State: state_4ad.json (dataset id, job ids). Run it from the folder that holds adaption_sft_v4.csv (or pass --csv).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from adaption import Adaption

HERE = Path.cwd()
STATE = HERE / "state_4ad.json"
OUT = HERE / "adaptive_4ad"
COLS = {"prompt": "prompt", "completion": "completion"}
# The pilot's recipes, with prompt rephrase and deduplication off (addendum 6, section 3).
RECIPES = {"recipes": {"prompt_rephrase": False, "deduplication": False, "reasoning_traces": False}}
# The pilot's blueprint, plus Keras's function layout (addendum 6, section 3, item 3).
BLUEPRINT = (
    "Each completion is a Keras 3 backend-agnostic op helper: a short <spec> block, then one python code block "
    "defining `_<op_name>`. Keep the code's behaviour exactly; it has been verified on four backends. Keep the "
    "`config._use_backend_agnostic_ops()` guard and never import numpy/jax/torch/tf. "
    "Keras's function layout is strict: `backend.ops` itself has only these functions: cast, convert_to_tensor, "
    "convert_to_numpy, shape, cond, switch, scan, map, fori_loop, while_loop, scatter, scatter_update, slice, "
    "slice_update, stop_gradient, unstack, vectorized_map, associative_scan, custom_gradient, grad, remat, is_tensor. Every "
    "other function lives in a submodule: backend.ops.numpy (add, subtract, multiply, divide, sqrt, exp, log, "
    "where, sum, mean, ...), backend.ops.math, backend.ops.nn, backend.ops.linalg, backend.ops.image, "
    "backend.ops.core. So `backend.ops.multiply` or `backend.ops.sqrt` do not exist: write "
    "`backend.ops.numpy.multiply`, `backend.ops.numpy.sqrt`. Keep every `backend.ops...` path exactly as the "
    "original code writes it."
)


def load():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(s):
    STATE.write_text(json.dumps(s, indent=1))


def dump(x):
    try:
        return json.dumps(x.model_dump() if hasattr(x, "model_dump") else x, indent=1, default=str)
    except Exception:
        return str(x)


def wait(client, ds_id, timeout=4 * 3600):
    t0 = time.time()
    while True:
        st = client.datasets.get_status(ds_id)
        print(f"  {ds_id}: status={st.status} rows={getattr(st, 'row_count', None)}", flush=True)
        if st.status in ("succeeded", "failed", "awaiting_input") or time.time() - t0 > timeout:
            return st
        time.sleep(30)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["upload", "quote", "adapt", "download"])
    p.add_argument("--rows", type=int, default=2298, help="rows to adapt (all of v4)")
    p.add_argument("--csv", default=next((c for c in ("adaption_sft_v4.csv", "data/adaption_sft_v4.csv") if Path(c).exists()),
                                         "adaption_sft_v4.csv"))
    a = p.parse_args()
    if not os.environ.get("ADAPTION_API_KEY"):
        sys.exit("set ADAPTION_API_KEY in this shell first")
    client = Adaption()
    s = load()
    ds = s.get("dataset_id")
    brand = {"length": "concise", "blueprint": BLUEPRINT}

    if a.step == "upload":
        if ds:
            sys.exit(f"already uploaded: {ds} (delete state_4ad.json to upload again)")
        if not Path(a.csv).exists():
            sys.exit(f"{a.csv} not found: pass --csv path/to/adaption_sft_v4.csv")
        up = client.datasets.upload_file(a.csv, name="kerasops_v4_run4ad", processing_mode="adapt")
        s.update(dataset_id=up.dataset_id, uploaded=time.strftime("%Y-%m-%d %H:%M"))
        save(s)
        print("uploaded (adapt mode):", up.dataset_id)
        print(dump(wait(client, up.dataset_id, timeout=1800)))
        return
    if not ds:
        sys.exit("run `upload` first")
    if a.step == "quote":
        q = client.datasets.adapt(ds, column_mapping=COLS, recipe_specification=RECIPES, estimate=True,
                                  job_specification={"max_rows": a.rows}, brand_controls=brand)
        print(f"== adapt ({a.rows} rows) estimate:\n" + dump(q))
        return
    if a.step == "adapt":
        r = client.datasets.adapt(ds, column_mapping=COLS, recipe_specification=RECIPES,
                                  job_specification={"max_rows": a.rows, "idempotency_key": f"kops-4ad-{ds[:8]}-{a.rows}"},
                                  brand_controls=brand)
        print(dump(r))
        s.update(adapted=time.strftime("%Y-%m-%d %H:%M"), adapt_rows=a.rows,
                 adapt_output_dataset_id=getattr(r, "dataset_id", None), adapt_run_id=getattr(r, "run_id", None))
        save(s)
        print(dump(wait(client, ds)))
        return
    if a.step == "download":
        OUT.mkdir(parents=True, exist_ok=True)
        seen = set()
        for name, i in (("upload", ds), ("adapt_output", s.get("adapt_output_dataset_id"))):
            if not i or i in seen:
                continue
            seen.add(i)
            st = client.datasets.get_status(i)
            print(f"{name} {i}: status={st.status} rows={getattr(st, 'row_count', None)}")
            if st.status != "succeeded":
                continue
            path = OUT / f"{name}_{i[:8]}.jsonl"
            client.datasets.download(i, file_format="jsonl").write_to_file(path)
            print(f"  -> {path} ({sum(1 for _ in open(path))} rows)")
            ev = client.datasets.get_evaluation(i)
            (OUT / f"evaluation_{i[:8]}.json").write_text(dump(ev))
            print("  evaluation:", dump(ev)[:600])


if __name__ == "__main__":
    main()
