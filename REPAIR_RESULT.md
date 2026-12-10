# repair@4 result (pre-registered in `SELECTION_PROTOCOL_ADDENDUM_4.md`)

A **system-level result**. It is never the headline, never pooled with greedy pass@1 or with verified@8, and
never used for selection. Greedy pass@1 stays the primary model metric.

**How it works.** Attempt 0 is the greedy answer (verified@8 slot 0). If the frozen verifier rejects it, the
model is shown its own code and the verifier's report and answers again, greedily. There are up to 3 repair
rounds, so at most 4 attempts per op. The first attempt the verifier accepts is graded once by Keras's own
tests (strict). If no attempt is accepted, the system abstains, which counts as a fail.

## 1. Result: 53 Keras ops, strict (all passes are genuine)

`repair@k` counts ops whose first accepted attempt is among the first k and passes Keras's tests.

| Model | Split | repair@1 | repair@2 | repair@3 | **repair@4** |
|---|---|---:|---:|---:|---:|
| Run 3 | clean queue (32) | 3 | 3 | 3 | **3/32** |
| Run 3 | exposed queue (4) | 0 | 0 | 0 | 0/4 |
| Run 3 | recent gold (17) | 3 | 4 | 4 | 4/17 |
| Run 3 | **all 53** | 6 | 7 | 7 | **7/53** |
| Base 4B | clean queue (32) | 0 | 0 | 0 | **1/32** |
| Base 4B | exposed queue (4) | 0 | 0 | 0 | 0/4 |
| Base 4B | recent gold (17) | 1 | 1 | 1 | 1/17 |
| Base 4B | **all 53** | 1 | 1 | 1 | **2/53** |

- **Verifier precision on accepted answers:** run 3 7/11, base 4B 2/2.
- **Native passthroughs among the passes:** none, so strict = genuine for both models.
- **TF-referenced image tests:** none of the accepted answers is a TF-referenced image op, so the TensorFlow
  check had nothing to run (`runs/tf_reference_check_repair_*.jsonl` are empty files).

**Context, not pooled** (same 53 ops, strict / genuine):

| Model | Greedy pass@1 | verified@8 | repair@4 |
|---|---:|---:|---:|
| Run 3, all 53 | 10 / 8 | 13 / 13 | 7 / 7 |
| Run 3, clean queue | 5 / 5 | 8 / 8 | 3 / 3 |
| Base 4B, all 53 | 1 / 1 | 1 / 1 | 2 / 2 |

## 2. Rounds

| Model | Round | Prompts | Accepted | Answers repeating the previous code |
|---|---:|---:|---|---:|
| Run 3 | 1 | 43 | 1 (`empty_like`) | 30/43 |
| Run 3 | 2 | 42 | 0 | 39/42 |
| Run 3 | 3 | 42 | 0 | 39/42 |
| Base 4B | 1 | 52 | 0 | 1/52 |
| Base 4B | 2 | 52 | 0 | 5/52 |
| Base 4B | 3 | 52 | 1 (`arcsinh`) | 12/52 |

"Repeating" compares the extracted code with whitespace normalized. Run 3 repeated its code for most
forward-mismatch and dtype reports (round 1: 23/31 and 3/3), and changed it for every JIT/symbolic and syntax
report (0/3, 0/1).

## 3. Findings

1. **For run 3, repair adds one op; sampling adds seven.** Repair took run 3 from 6 to 7 accepted passes
   (`empty_like`, fixed in round 1 after a "uses `.shape` directly" report). Eight samples (verified@8) reached 13.
   Run 3 mostly hands back the same code when told its values are wrong. Its repair training rows fixed small,
   planted bugs; its real failures are mostly wrong logic.
2. **Base 4B rewrites almost every time, and fixed one op.** `arcsinh` was accepted in round 3 and passes
   Keras's tests 14/14 on all 4 backends (genuine). Base 4B's repair@4 (2/53) is above its verified@8 (1/53).
3. **Why repair@1 (6) is below greedy pass@1 (10).** The system abstains when the verifier rejects. Of run 3's
   10 greedy strict passes, the verifier rejected 4:
   - `gcd` and `arctanh` call the native op (native passthroughs). They are not genuine, so refusing them is
     correct.
   - `arccosh` and `rgb_to_grayscale` pass Keras's tests but were rejected. *Corrected Dec 10, after an
     independent audit; this line first called both rejections false negatives.* Both rejections are
     defensible:
     - `arccosh` is mathematically wrong (log2 instead of the natural log). Keras's only arccosh value test uses
       inputs ≤ 1, so it cannot tell.
     - `rgb_to_grayscale` returns float32 for integer images, where the native op keeps the input dtype.
       Keras's dtype test is float-only.

   It accepted 4 greedy answers that fail Keras's tests: `hypot`, `ldexp`, `logaddexp`, `vdot`.
4. **Reproducibility.** Verified@8 slot 0 (a separate Kaggle session) matched run 3's original greedy answers
   byte for byte on all 53 ops. Across repair rounds, identical prompts gave byte-identical answers in 74 of 75
   cases. The exception is run 3's `queue:kaiser` in round 3: same prompt and same batch, but the answer took a
   different turn early in its plan, and its code differs too. This comes from GPU floating-point
   nondeterminism. Both versions were rejected, so no result changes.

## 4. Disclosures

- **Code cap.** Code shown in a repair prompt is capped at 6,000 characters (`MAX_CODE_CHARS` in
  `scripts/repair_loop.py`, commit 63730f7, one minute after Addendum 4 and before any verified@8 result). The
  addendum text does not mention it. It cut: run 3 `gold:i0` in rounds 1 and 3 (runaway answers, 30,279
  characters in round 1); base 4B `queue:ptp` in round 1, `gold:empty_like` and `queue:tri` in round 3.
- **Report wording.** The categories use the training names. The frozen op verifier words its details
  differently from the verifier used for training rows ("values differ at 12 positions (max abs diff ...)"
  against "Value mismatch (random, (4, 3)): max_diff=..."). Three categories never appeared in training
  reports: native_passthrough, symbolic_or_jit_violation, syntax_error.
- **Re-check.** The verifier was re-run on run 3's round-1 answers and gave identical results for all 43.
- **Raw zips.** The round-1 notebook ran without `HF_TOKEN`, so its two zips were not uploaded by the notebook.
  The same files are in `runs/` and are uploaded with the release.

## 5. Files

- **Prompts:** `data/repair/repair_<tag>_round<N>_prompts.jsonl` (N = 1, 2, 3).
- **Answers:** `runs/completions_repair_<tag>_round<N>.jsonl`.
- **Verifier records:** `runs/verifier_repair_<tag>_round<N>.jsonl` and `.log`.
- **Selection:** `runs/completions_repair_<tag>_selected.jsonl` and `.summary.json`.
- **Keras results:** `runs/results_repair_<tag>_ops.jsonl` and `runs/results_repair_<tag>_ops_strict.jsonl`,
  log `runs/grade_repair_<tag>.log`.
- **repair@k report:** `runs/repair_report_<tag>.json`.

Attempt 0 is `runs/completions_v8_<tag>.jsonl` (slot 0) with `runs/verifier_v8_<tag>.jsonl`.
