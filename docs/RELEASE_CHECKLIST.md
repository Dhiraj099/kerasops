# Release checklist (Dhiraj runs these; Claude prepares the files)

Order matters: results → final cards → audit → private upload → check → public → submit.

## Done
1. **verified@8** (Dec 10): run 3 13/53, base 4B 1/53. **repair@4**, 3 rounds (addendum 4): run 3 7/53, base 4B
   2/53 (`REPAIR_RESULT.md`).
2. **Large-model reference** (addendum 5, Dec 14–15) and **post-hoc plan 2** (Dec 15): `REFERENCE_RESULT.md`,
   `ADAPTIVE_DATA_STUDY.md`.
3. **Final cards**, audited by independent agents and reviewed by Gemini; authorship paragraph in every card.
4. **Model release** (`notebooks/kaggle_release_adapter.ipynb`, Dec 15): adapter `Bond789/kerasops-qwen3.5-4b-lora` and
   merged weights `Bond789/kerasops-qwen3.5-4b` (merged-weights check PASS, `runs/merged_check.json`); Kaggle Model
   `dhirajmatam/kerasops-qwen3.5-4b` with `lora` and `merged` variations (`notebooks/kaggle_model_upload.ipynb`).

## Go public
5. **GitHub.** From the release bundle (full history):
   - `git clone kerasops.bundle kerasops && cd kerasops`
   - `git remote set-url origin https://github.com/Dhiraj099/kerasops.git` (an empty public repo)
   - `git push -u origin master:main`
   - About box, social preview (`docs/social_card.png`), and a release tag (`v1.0`).
6. **Kaggle dataset.** Upload the final kops zip as a new version of the private kops dataset.
7. **Hugging Face.** `kaggle_publish.ipynb` (CPU, Internet on, `HF_TOKEN` secret, the kops dataset attached):
   first `MAKE_PUBLIC = False` (private dry run: dataset repo, static Space `Bond789/kerasops`, both model
   cards), check the pages, then `MAKE_PUBLIC = True` with `STEPS = []`. It refuses if a placeholder is left.
8. **Kaggle Model:** set to Public.
9. **Kaggle notebooks** (both need the Hugging Face repos public first):
   - `kaggle_verifier.ipynb`, titled "KerasOps Verifier": CPU, Internet on, no secrets. Save a version with
     outputs (`arccosh` rejected, `sinc` passes, `cross` flagged not genuine, broken `hypot` fails), then Public.
   - `kaggle_reproduce.ipynb`: GPU T4, Internet on, no secrets; optionally the Kaggle Model `lora` variation as
     input. Save a version with outputs, then Public. Claude then points the cards' "Reproduce" link at it.
10. **Clean-room check, logged out:** every link in README, MODEL_CARD, DATASET_CARD and the Kaggle Model page;
    the static Space; the merged weights load with `AutoModelForCausalLM` from the public repo.

## Run 4-AD (`SELECTION_PROTOCOL_ADDENDUM_6.md`), alongside the release
- Dhiraj: `python adaptive_data_4ad.py upload`, `quote`, `adapt`, `download` (Adaption key on his Mac only).
- Claude: `scripts/build_4ad_data.py prep`, `scripts/verify_adapted.py`, `scripts/build_4ad_data.py build`
  (prints GO / NO-GO).
- If GO, Dhiraj: `python adaption_run.py prepare --csv adaption_sft_4ad.csv --state state_4ad_train.json
  --expect-rows <N>`, then `launch --state state_4ad_train.json --max-iterations 3 --target-win-rate 0.7`, then
  `wait --state state_4ad_train.json --out adapter_4ad.tar`.
- Done Dec 16: 85% of 2,095 changed-code rewrites verified; GO; AutoScientist run `ab239356`; graded like run 3
  (indistinguishable from run 3). Release the ablation adapter with `notebooks/kaggle_release_4ad.ipynb`.

## Upstream and submission
11. **Keras** (Dhiraj, in his own words, under Keras's AI-assisted contribution policy): the `arccosh` domain-test
    PR (`upstream/arccosh_domain_test.patch`) and the comment on keras-team/keras#23702 (`upstream/NOTES.md`).
12. **Submit on HackCulture** (deadline Dec 17, 11:59 PM IST): the brief description (`HACKCULTURE_SUBMISSION.md`),
    the Kaggle and Hugging Face links, GitHub and the Space as extra URLs, and the LinkedIn post.
