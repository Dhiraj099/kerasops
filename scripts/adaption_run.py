"""Run AutoScientist for KerasOps with explicit settings (Adaption SDK >= 0.21).

Three steps, so you can check the price in the app before anything is billed:

  pip install "adaption>=0.21"
  export ADAPTION_API_KEY=...            # from your Adaption dashboard; never share it

  python adaption_run.py prepare --csv data/adaption_sft.csv    # upload (raw) + checks; no training
  #   -> open the app, look at the dataset and the AutoScientist order summary / price
  python adaption_run.py launch --voucher <YOUR_VOUCHER_CODE>        # starts run 1 (billed unless the voucher covers it)
  python adaption_run.py status                                 # quick progress check (rounds done, win rate)
  python adaption_run.py wait                                   # waits (up to 12 h), prints results, downloads the adapter

A 9B run on the same dataset (separate state file):
  python adaption_run.py prepare --csv data/adaption_sft_v3.csv --state state_9b.json --model Qwen/Qwen3.5-9B
  python adaption_run.py launch --state state_9b.json --model Qwen/Qwen3.5-9B --voucher <YOUR_VOUCHER_CODE>

Run 4 (Phase 2, PHASE2_SCALING_PROTOCOL.md): Qwen/Qwen3.6-27B on run 3's frozen dataset, run 3's settings:
  python adaption_run.py launch --state state_r4.json --dataset-id 317c408e-efeb-47d2-aabd-4a69dadcbf59 \
      --model Qwen/Qwen3.6-27B --max-iterations 3 --target-win-rate 0.7 --voucher <YOUR_VOUCHER_CODE>
  python adaption_run.py wait --state state_r4.json --out adapter_r4.tar

Run 2 (warm start from run 1's adapter, pushed UNMODIFIED to a Hugging Face repo):
  python adaption_run.py prepare --csv data/adaption_sft_v2.csv --state state_run2.json
  python adaption_run.py launch --state state_run2.json --warm-start-repo you/kerasops-r1-raw
  python adaption_run.py wait --state state_run2.json

State (dataset_id, run_id) is kept in adaption_state.json (or --state).
"""
import argparse
import json
import sys
import time
from pathlib import Path

from adaption import Adaption

MODEL = "Qwen/Qwen3.5-4B"  # override with --model (e.g. Qwen/Qwen3.5-9B; LoRA only)


def load(state_path):
    p = Path(state_path)
    return json.loads(p.read_text()) if p.exists() else {}


def save(state_path, state):
    Path(state_path).write_text(json.dumps(state, indent=1))


def prepare(client, a):
    global MODEL
    MODEL = a.model or MODEL
    models = client.autoscientist.list_models()
    ids = [getattr(m, "id", None) or getattr(m, "model", None) or str(m) for m in getattr(models, "data", models)]
    print("models available:", ids)
    if not any(MODEL in str(i) for i in ids):
        sys.exit(f"{MODEL} not in list_models(); pick the exact id from the list and edit MODEL.")
    ds = client.datasets.upload_file(
        a.csv,
        processing_mode="raw",  # trains rows as-is; skips Adaptive Data rewriting
        column_mapping={"prompt": "prompt", "completion": "completion"},
    )
    print("uploaded dataset:", ds.dataset_id)
    while True:
        st = client.datasets.get_status(ds.dataset_id)
        print("  status:", st.status, "rows:", st.row_count)
        if st.status == "failed":
            sys.exit(f"dataset failed: {getattr(st, 'error_data', st)}")
        if st.status == "succeeded":
            break
        time.sleep(10)
    if st.row_count is not None and st.row_count != a.expect_rows:
        print(f"WARNING: expected {a.expect_rows} rows, got {st.row_count}")
    rec = client.autoscientist.recommend_hyperparams(dataset_id=ds.dataset_id, model=MODEL)
    print("derived hyperparams (what AutoScientist would use):", rec)
    save(a.state, {"dataset_id": ds.dataset_id, "rows": st.row_count})
    print(f"\nSaved {a.state}. Next: check the price in the app, then run `launch`.")


def launch(client, a):
    global MODEL
    MODEL = a.model or MODEL
    state = load(a.state)
    if a.dataset_id:                    # reuse a dataset that is already on Adaption (no upload)
        if state.get("dataset_id", a.dataset_id) != a.dataset_id:
            sys.exit(f"{a.state} holds dataset {state['dataset_id']}, not {a.dataset_id}")
        state["dataset_id"] = a.dataset_id
    if "dataset_id" not in state:
        sys.exit("run `prepare` first (or pass --dataset-id)")
    if "run_id" in state:
        sys.exit(f"a run was already launched from {a.state}: {state['run_id']} (delete it from the file to relaunch)")
    info = client.datasets.get(state["dataset_id"])
    print(f"dataset {info.dataset_id}: status={info.status} rows={info.row_count} "
          f"configured_column_mapping={info.configured_column_mapping}")
    hyper = {"train_on_inputs": False}  # loss on the answer only; the prompt rules repeat every row
    kw = dict(
        dataset_id=state["dataset_id"],
        model=MODEL,
        training_method="instruction",  # SFT
        data_format="chat",             # same chat encoding we evaluate with
        # Raw uploads store the CSV columns as original_prompt / original_completion (the launch
        # with plain "prompt"/"completion" is rejected with 400). No reasoning_trace -> reasoning off.
        column_mapping={"prompt": a.prompt_col, "completion": a.completion_col},
        augmentation_domain_rows=0,     # always 0: domain rows would be synthetic Keras code nobody verified
        # General-diversity rows (no Keras fallbacks): 0 for runs 1-4-AD; 5,784 for the 27B tier only
        # (PHASE2B_SCALING_PROTOCOL.md), to meet AutoScientist's 10,000-row floor for that model.
        augmentation_general_rows=a.general_rows,
        idempotency_key=f"kerasops-{state['dataset_id']}-{MODEL.split('/')[-1]}",
    )
    if a.max_iterations is not None:
        kw["max_iterations"] = a.max_iterations
    if a.target_win_rate is not None:
        kw["target_win_rate"] = a.target_win_rate
    if a.warm_start_repo:
        # LoRA shape is inherited from the checkpoint; do not pass lora_* or training_type
        kw["warm_start"] = {"hf_repo": a.warm_start_repo, "revision": a.revision}
    else:
        hyper["training_type"] = "lora"
    kw["hyperparams"] = hyper
    if a.voucher:
        kw["voucher"] = a.voucher
    print("launching with:", json.dumps({k: ("<set>" if k == "voucher" else v) for k, v in kw.items()}, indent=1))
    run = client.autoscientist.create(**kw)
    state.update(run_id=run.id, model=run.model, max_iterations=run.max_iterations,
                 target_win_rate=run.target_win_rate)
    save(a.state, state)
    print(f"run {run.id}: status={run.status}, model={run.model}, "
          f"iterations={run.max_iterations}, target_win_rate={run.target_win_rate}")


def status(client, a):
    state = load(a.state)
    run = client.autoscientist.get(state["run_id"])
    d = run.model_dump() if hasattr(run, "model_dump") else dict(run)
    keep = ["id", "status", "model", "iterations_completed", "max_iterations", "best_win_rate", "target_win_rate",
            "download_available", "error", "created_at", "updated_at", "started_at", "completed_at"]
    for k in keep:
        if k in d and d[k] is not None:
            print(f"{k:22s} {d[k]}")
    other = {k: v for k, v in d.items() if k not in keep and isinstance(v, (str, int, float)) and v is not None}
    if other:
        print("other:", other)


def wait(client, a):
    state = load(a.state)
    from adaption.lib.polling import TrainingTimeout
    try:
        run = client.autoscientist.wait_for_completion(state["run_id"], timeout=a.timeout)
    except TrainingTimeout:
        print(f"Still running after {a.timeout / 3600:.1f} h of waiting. Training continues on Adaption's servers.")
        status(client, a)
        print("Run `python3 adaption_run.py status` any time, or `wait` again later.")
        return
    print(f"status={run.status} iterations={run.iterations_completed}/{run.max_iterations} "
          f"best_win_rate={run.best_win_rate} error={run.error}")
    print("best hyperparams:", run.best_hyperparams)
    state.update(status=run.status, best_win_rate=run.best_win_rate,
                 best_hyperparams=run.best_hyperparams.model_dump() if run.best_hyperparams else None)
    if run.status == "succeeded" and run.download_available:
        out = Path(a.out or f"adapter_{state['run_id']}.tar")
        client.autoscientist.download(state["run_id"]).write_to_file(out)
        state["adapter_archive"] = str(out)
        print("adapter archive:", out, f"({out.stat().st_size / 1e6:.1f} MB)")
    save(a.state, state)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["prepare", "launch", "status", "wait"])
    p.add_argument("--csv", default="data/adaption_sft.csv")
    p.add_argument("--expect-rows", type=int, default=1062)
    p.add_argument("--state", default="adaption_state.json")
    p.add_argument("--voucher", default=None)
    p.add_argument("--warm-start-repo", default=None)
    p.add_argument("--dataset-id", default=None, help="launch on this existing dataset instead of a prepared one")
    p.add_argument("--max-iterations", type=int, default=None, help="default: platform default (3 for runs 1-3)")
    p.add_argument("--target-win-rate", type=float, default=None,
                   help="default: platform default (0.7 for small models, 0.9 for most larger ones)")
    p.add_argument("--revision", default="main")
    p.add_argument("--out", default=None)
    p.add_argument("--timeout", type=float, default=12 * 3600, help="seconds `wait` keeps polling (default 12 h)")
    p.add_argument("--model", default=None, help="base model id; default Qwen/Qwen3.5-4B")
    p.add_argument("--prompt-col", default="original_prompt")
    p.add_argument("--completion-col", default="original_completion")
    p.add_argument("--general-rows", type=int, default=0,
                   help="platform general-diversity augmentation rows (default 0; PHASE2B_SCALING_PROTOCOL.md: 5784)")
    a = p.parse_args()
    client = Adaption()  # reads ADAPTION_API_KEY from the environment
    {"prepare": prepare, "launch": launch, "status": status, "wait": wait}[a.step](client, a)


if __name__ == "__main__":
    main()
