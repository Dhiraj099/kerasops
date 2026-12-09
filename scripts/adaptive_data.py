"""Adaptive Data study on the v4 training data (run by Dhiraj; needs ADAPTION_API_KEY in the environment).

Runs 1-3 trained on raw uploads (processing_mode="raw", augmentation off) so that every trained row stays
exactly the verified code. This study asks what Adaption's Adaptive Data does to verified code rows, and
filters its output with the same 5-gate verifier (scripts/verify_adapted.py). It trains nothing: addendum
2 fixes run 3 as the final training run.

Steps (each prints what it did; credits are only spent by `adapt` and `augment`):
  python adaptive_data.py evaluate --dataset 317c408e-efeb-47d2-aabd-4a69dadcbf59   # free: Adaption's evaluation of the run 3 data
  python adaptive_data.py upload                       # new copy of data/adaption_sft_v4.csv in adapt mode (run 3's dataset is untouched)
  python adaptive_data.py quote                        # free: credit estimates for a pilot adapt and a similar-rows augment
  python adaptive_data.py adapt --max-rows 300         # pilot: prompt rephrase + dedup on 300 rows (spends credits)
  python adaptive_data.py augment --similar-rows 200   # optional: 200 new rows in the dataset's style (spends credits)
  python adaptive_data.py download [--dataset ID]      # every finished dataset (+ its evaluation) -> ./adaptive/
State: state_adaptive.json (dataset ids). Send Claude the files in ./adaptive/ and the printed output.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from adaption import Adaption

HERE = Path.cwd()                       # run it from the folder you ran adaption_run.py from
STATE = HERE / "state_adaptive.json"
OUT = HERE / "adaptive"
COLS = {"prompt": "prompt", "completion": "completion"}
RECIPES = {"recipes": {"prompt_rephrase": True, "deduplication": True, "reasoning_traces": False}}
BLUEPRINT = (
    "Each completion is a Keras 3 backend-agnostic op helper: a short <spec> block, then one python code block "
    "defining `_<op_name>`. Keep the code's behaviour exactly; it has been verified on four backends. Use only "
    "backend.ops.* calls, keep the `config._use_backend_agnostic_ops()` guard, never import numpy/jax/torch/tf."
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
    p.add_argument("step", choices=["evaluate", "upload", "quote", "adapt", "augment", "download"])
    p.add_argument("--dataset", default=None, help="dataset id (default: the uploaded adapt-mode copy)")
    p.add_argument("--max-rows", type=int, default=300)
    p.add_argument("--similar-rows", type=int, default=200)
    p.add_argument("--csv", default=next((c for c in ("adaption_sft_v4.csv", "data/adaption_sft_v4.csv") if Path(c).exists()),
                                         "adaption_sft_v4.csv"))
    a = p.parse_args()
    if not os.environ.get("ADAPTION_API_KEY"):
        sys.exit("set ADAPTION_API_KEY in this shell first")
    client = Adaption()
    s = load()
    ds = a.dataset or s.get("dataset_id")

    if a.step == "evaluate":
        if not ds:
            sys.exit("pass --dataset")
        ev = client.datasets.get_evaluation(ds)
        print(dump(ev))
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"evaluation_{ds[:8]}.json").write_text(dump(ev))
        return
    if a.step == "upload":
        if not Path(a.csv).exists():
            sys.exit(f"{a.csv} not found: pass --csv path/to/adaption_sft_v4.csv")
        up = client.datasets.upload_file(a.csv, name="kerasops_v4_adaptive_study",
                                         processing_mode="adapt")
        s.update(dataset_id=up.dataset_id, uploaded=time.strftime("%Y-%m-%d %H:%M"))
        save(s)
        print("uploaded (adapt mode):", up.dataset_id)
        print(dump(wait(client, up.dataset_id, timeout=1800)))
        return
    if not ds:
        sys.exit("run `upload` first (or pass --dataset)")
    if a.step == "quote":
        q1 = client.datasets.adapt(ds, column_mapping=COLS, recipe_specification=RECIPES, estimate=True,
                                   job_specification={"max_rows": a.max_rows},
                                   brand_controls={"length": "concise", "blueprint": BLUEPRINT})
        print(f"== adapt pilot ({a.max_rows} rows) estimate:\n" + dump(q1))
        q2 = client.datasets.augment(ds, similar_rows=a.similar_rows, estimate=True)
        print(f"== augment ({a.similar_rows} similar rows) estimate:\n" + dump(q2))
        return
    if a.step == "adapt":
        r = client.datasets.adapt(ds, column_mapping=COLS, recipe_specification=RECIPES,
                                  job_specification={"max_rows": a.max_rows, "idempotency_key": f"kops-adapt-{ds[:8]}-{a.max_rows}"},
                                  brand_controls={"length": "concise", "blueprint": BLUEPRINT})
        print(dump(r))
        s.update(adapted=True, adapt_max_rows=a.max_rows, adapt_output_dataset_id=getattr(r, "dataset_id", None),
                 adapt_run_id=getattr(r, "run_id", None))
        save(s)
        print(dump(wait(client, ds)))
        return
    if a.step == "augment":
        r = client.datasets.augment(ds, similar_rows=a.similar_rows, idempotency_key=f"kops-augment-{ds[:8]}-{a.similar_rows}")
        new_id = getattr(r, "dataset_id", None) or getattr(r, "id", None)
        print(dump(r))
        s.update(augmented_dataset_id=new_id)
        save(s)
        if new_id:
            print(dump(wait(client, new_id)))
        return
    if a.step == "download":
        OUT.mkdir(parents=True, exist_ok=True)
        ids = [("upload", s.get("dataset_id")), ("adapt_output", s.get("adapt_output_dataset_id")),
               ("augmented", s.get("augmented_dataset_id"))] + ([("extra", a.dataset)] if a.dataset else [])
        seen = set()
        for name, i in ids:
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
