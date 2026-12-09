"""Publish KerasOps to Kaggle: the LoRA adapter as a Kaggle Model, data + code as a Kaggle Dataset.

  pip install -U kagglehub
  # credentials: ~/.kaggle/kaggle.json, or export KAGGLE_USERNAME=... KAGGLE_KEY=...   (yours; never share)
  python release/push_to_kaggle.py model   --handle YOUR_USER/kerasops-qwen3.5-4b/transformers/lora --adapter-dir /path/to/fixed_adapter
  python release/push_to_kaggle.py dataset --handle YOUR_USER/kerasops-backend-agnostic-ops

Then paste KAGGLE_MODEL_DESCRIPTION.md into the model page's description on kaggle.com.
"""
import argparse
import shutil
import tempfile
from pathlib import Path

import kagglehub

from push_to_hub import stage_dataset

ROOT = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["model", "dataset"])
    p.add_argument("--handle", required=True)
    p.add_argument("--adapter-dir")
    p.add_argument("--notes", default="KerasOps run 1: Qwen3.5-4B LoRA trained with Adaption AutoScientist")
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        if a.what == "model":
            src = Path(a.adapter_dir)
            assert (src / "adapter_model.safetensors").exists(), f"adapter_model.safetensors not in {src}"
            folder = Path(tmp) / "model"
            shutil.copytree(src, folder)
            shutil.copy2(ROOT / "MODEL_CARD.md", folder / "README.md")
            kagglehub.model_upload(handle=a.handle, local_model_dir=str(folder),
                                   license_name="Apache 2.0", version_notes=a.notes)
        else:
            folder = stage_dataset(tmp)
            kagglehub.dataset_upload(handle=a.handle, local_dataset_dir=str(folder), version_notes=a.notes)
    print("done:", a.handle)


if __name__ == "__main__":
    main()
