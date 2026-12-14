# Release checklist (Dhiraj runs these; Claude prepares the files)

Order matters: results → final cards → audit → private upload → check → public → submit.

1. **verified@8 results.** Done (Dec 10): run 3 13/53, base 4B 1/53.
2. **repair@4, 3 rounds** (addendum 4). Done (Dec 10): run 3 7/53, base 4B 2/53 (`REPAIR_RESULT.md`).
   The round-1 zips were not uploaded by the notebook (no `HF_TOKEN`); the same files are in `runs/` and ship
   with the dataset.
3. **Final cards.** Done (Dec 10), with the authorship line in place; `[KAGGLE_MODEL_URL]` is filled after
   step 4.
   - An independent agent audited every number (fixes in 52801df: `arccosh` and `rgb_to_grayscale` withdrawn).
   - Gemini reviews next.
   - **Dec 11–12:** the Space becomes two tabs (verifier with presets; 53-op explorer). The explorer and the
     Space show the verifier's verdict beside Keras's, so `arccosh` and `rgb_to_grayscale` are visibly flagged.
   - Then a final re-audit and the final kops zip.
4. **Model (HF + Kaggle).** On Kaggle, upload the final zip as a dataset and attach it with `adapter-r3`.
   Run `kaggle_release_adapter.ipynb` (`TAG = 'r3'`). For the Kaggle Model, set
   `KAGGLE_HANDLE = '<kaggle-username>/kerasops-qwen3.5-4b/transformers/lora'` and paste
   `KAGGLE_MODEL_DESCRIPTION.md` into its description.
5. **Dataset + Space (HF).** Run `kaggle_publish.ipynb` with `MAKE_PUBLIC = False`, then open the three
   pages and click around.
6. **Kaggle notebook.** Import `kaggle_reproduce.ipynb` into Kaggle and save a version. It must run
   end-to-end from public links only (do it after step 8), then set it to Public.
7. **GitHub.** Claude sends `kops.bundle`, the full history.
   - `git clone kops.bundle kerasops && cd kerasops`
   - `git remote set-url origin https://github.com/<you>/kerasops.git`
   - Tag the release yourself: `git tag v1.0-submission` (the authorship line is already in the cards).
   - `git push -u origin main --tags`
8. **Go public** (submission day). Rerun `kaggle_publish.ipynb` with `MAKE_PUBLIC = True`. It refuses if a
   placeholder is left. Set the Kaggle model and notebook to Public.
9. **Clean-room check, after everything is public (Dec 13–14), logged out / incognito:**
   - every link in README, MODEL_CARD and DATASET_CARD;
   - the Space with run 3's `sinc` (passes) and run 2a's `cross` (flagged not genuine);
   - `kaggle_reproduce.ipynb` in a fresh session with **no secrets attached and no private inputs**: it must
     download everything from the public HF repos and run end-to-end.
10. **Submit on HackCulture:** the brief description (`HACKCULTURE_SUBMISSION.md`, "Brief description"), the
    Kaggle link and the HF link, plus GitHub and Space as extra URLs.
