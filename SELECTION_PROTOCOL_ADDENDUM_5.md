# Selection protocol, addendum 5: a large-model reference (descriptive)

Written 2026-12-15, before any reference answer exists. The git commit that adds this file records that order.

**Purpose.** To show how hard the tasks are, by scoring one large untuned model on exactly the same tasks and
grading. The reference changes nothing else: it is not a selection input, it is not released, and no existing
number changes.

**Model.** From the models Adaption hosts for our key (`GET /models?type=hosted`) when the script runs:
- the largest Qwen3.5 model (the same family as our base model);
- if there is none, the largest model whose id states its size.

`scripts/adaption_reference.py` applies this rule and prints the full list, which is kept with the results.
`--model` overrides the pick only if the picked model fails on every request; any override is disclosed.

**Prompts and decoding.**
- The same task prompts as our runs (`data/tasks_eval_v2.jsonl`, 53 Keras ops; `data/tasks_heldout_v2.jsonl`,
  103 held-out tasks), as a single user message with no system prompt.
- One answer per task, temperature 0.
- `max_completion_tokens` 4,096, more than our runs' 1,536, so that a cut-off answer is not why the reference
  fails. This favours the reference.
- Reasoning off (`reasoning_effort="none"`), as our runs disable thinking, if the model accepts it; otherwise
  the model's default. The setting used is recorded on every row.

**Grading: identical to run 3.**
- 53 Keras ops: Keras's own tests on numpy, jax, mlx and openvino at the pinned commits, plus the 3
  TensorFlow-referenced image tests (strict); the passthrough audit (genuine); and the frozen verifier on the
  same answers, as in `runs/verifier_retro_r3.jsonl`.
- Held-out v2: our 5 checks, as for every run (`scripts/grade_hv2.sh`).

**Reporting, whatever the result.**
- One row labelled *large-model reference (untuned, descriptive)* in the results tables, the leaderboard and the
  submission, with strict, genuine and verifier counts on the 53 ops, held-out v2, and exact McNemar tests
  against run 3 on both.
- If the reference scores higher than run 3, the cards say so plainly beside run 3's numbers.
- Caveats stated with the row:
  - the reference may have seen Keras source in pre-training (our recent-gold helpers were merged after our
    training cut-off, which may fall before the reference's);
  - it is a different size and is served by Adaption, while run 3 runs on a free T4.

**Time limit.** If the answers are not back by 2026-12-16 18:00 IST, the reference is dropped and not reported.
