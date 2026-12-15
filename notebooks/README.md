# Notebooks used to produce the released results

These are the Kaggle notebooks that generated every recorded answer and released the weights. They are kept as
run, for the record. The two notebooks for readers are at the top level: `kaggle_verifier.ipynb` (check a
fallback the way the project does) and `kaggle_reproduce.ipynb` (regenerate and grade the clean queue on a free T4).

| Notebook | What it did |
|---|---|
| `kaggle_baseline.ipynb`, `kaggle_generate.ipynb` | Early baseline generation (base Qwen3.5-4B) |
| `kaggle_generate_r1.ipynb`, `kaggle_generate_r2a.ipynb`, `kaggle_generate_r2b.ipynb`, `kaggle_generate_base9b.ipynb` | Greedy answers for runs 1, 2a, 2b and base 9B |
| `kaggle_batch_r3.ipynb` | Run 3 on the 53 Keras ops and both held-out sets |
| `kaggle_batch_hv2_4b.ipynb`, `kaggle_batch_hv2_9b.ipynb` | Held-out v2 for the 4B and 9B models |
| `kaggle_verified8.ipynb` | verified@8 sampling (`VERIFIED8_IMPLEMENTATION.md`) |
| `kaggle_repair.ipynb` | repair@4 rounds (`REPAIR_RESULT.md`) |
| `kaggle_release_adapter.ipynb` | Adapter key fix, merge into full weights, merged-weights check, Hugging Face upload |
| `kaggle_model_upload.ipynb` | Kaggle Model upload of the `lora` and `merged` variations |
| `kaggle_release_4ad.ipynb` | Key fix and Hugging Face upload of the run 4-AD ablation adapter (`SELECTION_PROTOCOL_ADDENDUM_6.md`) |
