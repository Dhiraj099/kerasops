#!/usr/bin/env python3
"""Ask AutoScientist which base models accept run 3's dataset as it is (2,298 rows). Starts no run and bills
nothing: it only calls recommend_hyperparams, which inspects the derived settings without launching.

  export ADAPTION_API_KEY=...        # yours; never share it
  python scripts/adaption_probe_models.py
"""
from adaption import Adaption

DATASET = "317c408e-efeb-47d2-aabd-4a69dadcbf59"   # run 3's dataset: data/adaption_sft_v4.csv, 2,298 rows
CANDIDATES = [
    "Qwen/Qwen3.5-4B",            # known to work (run 3): checks that the probe itself works
    "Qwen/Qwen3.6-27B",           # refused at launch (min 10,000 rows): checks the probe sees the rule
    "Qwen/Qwen3.6-35B-A3B",
    "google/gemma-4-31B-it",
    "openai/gpt-oss-20b",
    "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16",
]

client = Adaption()
for m in CANDIDATES:
    try:
        r = client.autoscientist.recommend_hyperparams(dataset_id=DATASET, model=m)
        d = r.model_dump() if hasattr(r, "model_dump") else r
        hp = d.get("hyperparams", d) if isinstance(d, dict) else d
        print(f"ACCEPTED  {m}: {hp}")
    except Exception as e:
        msg = getattr(e, "message", None) or str(e)
        print(f"REFUSED   {m}: {msg[:300]}")
