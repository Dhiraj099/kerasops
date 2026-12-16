"""Publish KerasOps to Hugging Face: the LoRA adapter (model repo) and the data + code (dataset repo).

  pip install -U huggingface_hub
  huggingface-cli login                 # or: export HF_TOKEN=...   (your token; never share it)
  python release/push_to_hub.py model   --repo YOUR_USER/kerasops-qwen3.5-4b-lora --adapter-dir /path/to/fixed_adapter
  python release/push_to_hub.py merged  --repo YOUR_USER/kerasops-qwen3.5-4b --merged-dir /path/to/merged   (optional)
  python release/push_to_hub.py dataset --repo YOUR_USER/kerasops-backend-agnostic-ops

The adapter must be the key-fixed copy (scripts/fix_adaption_qwen_adapter.py) so it loads with
AutoModelForCausalLM + PeftModel on the public Qwen/Qwen3.5-4B. Keep the raw Adaption download for warm starts.
"""
import argparse
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
DATASET_FILES = [
    "data/adaption_sft_v2.csv", "data/sft_full_v2.jsonl", "data/adaption_sft_v1.csv",
    "data/tasks_eval_v2.jsonl", "data/tasks_eval.jsonl", "data/tasks_eval_new.jsonl", "data/tasks_heldout.jsonl",
    "data/gold_all.jsonl", "data/train_gold.jsonl", "data/gold_specs.json", "data/collected_ids.txt",
    "data/dataset_report_v2.json",
    "data/adaption_sft_v3.csv", "data/sft_full_v3.jsonl", "data/dataset_report_v3.json", "data/tasks_r1_all.jsonl",
    "data/visualize_v2.csv", "data/visualize_v4.csv", "data/tasks_heldout_v2.jsonl",
    "data/adaption_sft_v4.csv", "data/sft_full_v4.jsonl", "data/dataset_report_v4.json", "data/dataset_notes_v4.md",
    "data/adaption_sft_4ad.csv", "data/adaptive_4ad_0b4b7ef0.jsonl",
    "data/heldout_v2_exclusions.json", "data/tasks_r3_all.jsonl",
    "runs/passthrough_audit.md", "runs/passthrough_audit.json", "runs/results_heldout_v2_table.md",
    "runs/verifier_retro_summary.json", "runs/verifier_calibration_summary.json", "runs/verifier_selfcheck.json",
    "runs/tf_reference_check_ids.txt",
    "data/adaptive_pilot_831aaf21.jsonl", "data/adaptive_pilot_verified.jsonl", "data/adaptive_pilot_verified_pathfix.jsonl",
    "runs/adaptive_pilot_check.jsonl", "runs/adaptive_pilot_check.summary.json", "runs/adaptive_pilot_evaluation_831aaf21.json",
    "runs/verified8_report.json", "runs/repair_report_r3.json", "runs/repair_report_base4b.json",
    "runs/completions_v8_r3_selected.summary.json", "runs/completions_v8_base4b_selected.summary.json",
    "runs/completions_repair_r3_selected.summary.json", "runs/completions_repair_base4b_selected.summary.json",
    # Dec 16: fresh test (addendum 7), 27B tier (Phase 2b), upstream checks
    "data/tasks_fresh.jsonl", "runs/fresh_report.md", "runs/fresh_report.json", "runs/fresh_test_ids.txt",
    "runs/fresh_generation_summary.json", "runs/fresh_control_sweep.json",
    "runs/phase2b_report.md", "runs/phase2b_report.json", "runs/probe_27b.txt",
    "runs/env_base27b.json", "runs/env_r27b.json",
    "runs/passthrough_audit_r4ad.json", "runs/passthrough_audit_r4ad.md",
    "runs/sinc_r3_vs_pr24627_tests.summary.json",
]
DATA_DIRS = ["data/repair"]   # repair@4 prompts, every round
CODE_DIRS = ["scripts", "release"]
NOTEBOOKS = ["kaggle_reproduce.ipynb", "kaggle_publish.ipynb", "kaggle_verifier.ipynb", "kaggle_batch_4ad.ipynb",
             "kaggle_fresh.ipynb"]


def stage_dataset(tmp):
    out = Path(tmp)
    for f in DATASET_FILES:
        p = ROOT / f
        if p.exists():
            (out / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, out / f)
    for d in CODE_DIRS:
        shutil.copytree(ROOT / d, out / d, ignore=shutil.ignore_patterns("__pycache__", "zz_*", "*.pyc"))
    for d in DATA_DIRS:
        if (ROOT / d).exists():
            shutil.copytree(ROOT / d, out / d, dirs_exist_ok=True)
    for nb in NOTEBOOKS:
        if (ROOT / nb).exists():
            shutil.copy2(ROOT / nb, out / nb)
    import glob
    run_files = sorted(set(glob.glob(str(ROOT / "runs/completions_*.jsonl")) + glob.glob(str(ROOT / "runs/results_*.jsonl"))
                           + glob.glob(str(ROOT / "runs/results_table*")) + glob.glob(str(ROOT / "runs/baseline_*.json"))
                           + glob.glob(str(ROOT / "runs/run*_adaption_result.json")) + glob.glob(str(ROOT / "runs/*error_analysis.md"))
                           + glob.glob(str(ROOT / "runs/tf_reference_check_*.jsonl")) + glob.glob(str(ROOT / "runs/adaptive_pilot_*")) + glob.glob(str(ROOT / "runs/adaptive_4ad*")) + glob.glob(str(ROOT / "runs/build_4ad_data.log")) + glob.glob(str(ROOT / "runs/run4ad_adapter_info.json")) + glob.glob(str(ROOT / "runs/grade_4ad_main.log")) + glob.glob(str(ROOT / "runs/*base4b_pathfix*")) + glob.glob(str(ROOT / "runs/verifier_*.jsonl"))
                           + [str(ROOT / "runs/oracle_results.jsonl"), str(ROOT / "runs/merged_check.json"), str(ROOT / "runs/reference_hosted_models.txt"),
                              str(ROOT / "runs/posthoc_plan2_main.log")]))
    for f in [str(Path(x).relative_to(ROOT)) for x in run_files if "selftest" not in x and "sanity" not in x and "rsqrt_check" not in x and "gold3" not in x]:
        p = ROOT / f
        if p.exists():
            (out / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, out / f)
    for d in ["explorer", "patches", "visualize", "upstream", "space", "space_static", "notebooks"]:
        if (ROOT / d).exists():
            shutil.copytree(ROOT / d, out / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"), dirs_exist_ok=True)
    for f in ["SELECTION_PROTOCOL.md", "SELECTION_PROTOCOL_ADDENDUM_2.md", "SELECTION_RESULT.md", "SELECTION_RESULT_2.md",
              "RUN_COMPARISON.md", "HACKCULTURE_SUBMISSION.md",
              "VERIFIED8_IMPLEMENTATION.md", "VERIFIER_KNOWN_LIMITATIONS.md",
              "SELECTION_PROTOCOL_ADDENDUM_3.md", "ADAPTIVE_DATA_STUDY.md", "SELECTION_PROTOCOL_ADDENDUM_4.md",
              "MODEL_CARD.md", "KAGGLE_MODEL_DESCRIPTION.md", "LICENSE",
              "REPAIR_RESULT.md", "PHASE2_SCALING_PROTOCOL.md", "PHASE2_LOG.md", "SELECTION_PROTOCOL_ADDENDUM_5.md", "REFERENCE_RESULT.md",
              "POSTHOC_PLAN_2.md", "SELECTION_PROTOCOL_ADDENDUM_6.md", "SELECTION_PROTOCOL_ADDENDUM_7.md",
              "PHASE2B_SCALING_PROTOCOL.md", "PHASE2B_ADDENDUM_1.md", "PHASE2B_LOG.md"]:
        if (ROOT / f).exists():
            shutil.copy2(ROOT / f, out / f)
    if (ROOT / "docs").exists():
        shutil.copytree(ROOT / "docs", out / "docs", dirs_exist_ok=True)
    shutil.copy2(ROOT / "README.md", out / "PROJECT_README.md")   # the GitHub landing page
    shutil.copy2(ROOT / "DATASET_CARD.md", out / "README.md")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["model", "merged", "dataset"])
    p.add_argument("--repo", required=True)
    p.add_argument("--adapter-dir")
    p.add_argument("--merged-dir")
    p.add_argument("--private", action="store_true")
    a = p.parse_args()
    api = HfApi()
    repo_type = "dataset" if a.what == "dataset" else "model"
    api.create_repo(a.repo, repo_type=repo_type, private=a.private, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        if a.what == "dataset":
            folder = stage_dataset(tmp)
        else:
            src = Path(a.adapter_dir if a.what == "model" else a.merged_dir)
            need = "adapter_model.safetensors" if a.what == "model" else "config.json"
            assert (src / need).exists(), f"{need} not found in {src}"
            folder = Path(tmp) / "repo"
            shutil.copytree(src, folder)
            if a.what == "model":
                shutil.copy2(ROOT / "MODEL_CARD.md", folder / "README.md")
            else:   # the merged repo gets its own card (merged-weights note, transformers metadata)
                import subprocess, sys
                chk = folder / "merged_check.json"
                subprocess.run([sys.executable, str(ROOT / "release/make_merged_card.py"), "--out", str(folder / "README.md")]
                               + (["--check", str(chk)] if chk.exists() else []), check=True)
        api.upload_folder(repo_id=a.repo, folder_path=str(folder), repo_type=repo_type,
                          commit_message=f"KerasOps {a.what} upload")
    print(f"done: https://huggingface.co/{'datasets/' if repo_type == 'dataset' else ''}{a.repo}")


if __name__ == "__main__":
    main()
