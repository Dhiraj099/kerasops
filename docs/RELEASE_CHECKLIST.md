# Release checklist (Dhiraj runs these; Claude prepares the files)

Order matters: results → final cards → audit → private upload → check → public → submit.

1. **verified@8 results.** Download `runs_v8_r3.zip` and `runs_v8_base4b.zip` from HF `runs_raw/` and send
   them to Claude. Claude verifies all 8 slots and grades the accepted answers.
2. **repair@4, 3 rounds** (addendum 4). For each round:
   - Claude sends `repair_r3_roundN_prompts.jsonl` and `repair_base4b_roundN_prompts.jsonl`.
   - Upload them as a new version of the Kaggle dataset `repair-prompts`.
   - Run `kaggle_repair.ipynb` with `ROUND = N` (T4 x2, Internet, `HF_TOKEN`).
   - Send Claude `runs_repair_r3_roundN.zip` and `runs_repair_base4b_roundN.zip`.
3. **Final cards.** Claude fills every placeholder (`[V8]`, `[RP]`, `[R3]`, `[AUTHORSHIP]`, links). An
   independent agent and Gemini audit every number and link. Claude then sends the final kops zip.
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
   - Make the release commit yourself: add the authorship line, then `git tag v1.0-submission`.
   - `git push -u origin main --tags`
8. **Go public** (submission day). Rerun `kaggle_publish.ipynb` with `MAKE_PUBLIC = True`. It refuses if a
   placeholder is left. Set the Kaggle model and notebook to Public.
9. **Clean-room check, logged out / incognito:**
   - every link in README, MODEL_CARD and DATASET_CARD;
   - the Space with run 3's `sinc` (passes) and run 2a's `cross` (flagged not genuine);
   - `kaggle_reproduce.ipynb` in a fresh session.
10. **Submit on HackCulture:** the brief description (`FINAL_CARD_NOTES.md` §C, with the final numbers), the
    Kaggle link and the HF link, plus GitHub and Space as extra URLs.
