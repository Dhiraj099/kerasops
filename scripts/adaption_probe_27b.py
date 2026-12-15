#!/usr/bin/env python3
"""Probe, launches nothing and bills nothing: would AutoScientist accept a larger base model on run 4-AD's
verified dataset (4,216 rows) if platform *general* augmentation rows bring the effective size to 10,000?

It calls only GET /autoscientist/models and POST /autoscientist/recommend-hyperparams, which, per the SDK,
"Returns the hyperparameters AutoScientist derives ... Nothing is launched."

  export ADAPTION_API_KEY=...        # yours; never share it
  python scripts/adaption_probe_27b.py

Paste the whole output back. Domain augmentation stays 0 in every probe: domain rows would be synthetic Keras
code that nobody verified. General rows are synthetic general-diversity rows with no Keras fallbacks.
"""
from adaption import Adaption

DATASET = "26501f3d-6b73-42f2-9719-c52cc4b45699"  # run 4-AD's dataset: data/adaption_sft_4ad.csv, 4,216 rows
ROWS = 4216
TARGET = 10000
GENERAL = TARGET - ROWS                             # 5,784 general rows -> 10,000 effective rows
CANDIDATES = ["Qwen/Qwen3.6-27B", "Qwen/Qwen3.6-35B-A3B", "Qwen/Qwen3.5-4B"]

client = Adaption()
try:
    models = client.autoscientist.list_models()
    d = models.model_dump() if hasattr(models, "model_dump") else models
    print("AVAILABLE MODELS:", d)
except Exception as e:  # listing is informational only
    print("list_models failed:", str(e)[:300])

for m in CANDIDATES:
    for general in (0, GENERAL):
        try:
            r = client.autoscientist.recommend_hyperparams(dataset_id=DATASET, model=m,
                                                           augmentation_domain_rows=0,
                                                           augmentation_general_rows=general)
            d = r.model_dump() if hasattr(r, "model_dump") else r
            print(f"ACCEPTED  {m}  general_rows={general}: {d}")
        except Exception as e:
            msg = getattr(e, "message", None) or str(e)
            print(f"REFUSED   {m}  general_rows={general}: {msg[:300]}")
