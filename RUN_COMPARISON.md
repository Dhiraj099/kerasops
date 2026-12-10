## Run Comparison & Model Selection

> Base 9B was generated with `Qwen/Qwen3.5-9B` (checked in every row of `runs/completions_base9b.jsonl`) and graded on 2026-12-09 (strict, including the TF-referenced image tests). An earlier "base 9B" file was really the 4B model and is kept as `base4b_repeat`.

All runs were trained in Adaption AutoScientist raw mode (SFT LoRA, augmentation off, reasoning off, loss on answers only) with hyperparameters chosen by AutoScientist:
- **Run 1 (`Qwen/Qwen3.5-4B`, v2, 1,494 rows):** LoRA `r=32`, 3 epochs, lr `5e-5`; Adaption win rate `0.6241`.
- **Run 2a (`Qwen/Qwen3.5-4B`, v3, 1,818 rows):** LoRA `r=32`, 3 epochs, lr `1e-4`; Adaption win rate `0.6791`.
- **Run 2b (`Qwen/Qwen3.5-9B`, v3, 1,818 rows):** LoRA `r=16`, 6 epochs, lr `1e-4`; Adaption win rate `0.6383`.

Every `pass@1` score requires passing all Keras unit tests across `numpy`, `jax`, `mlx`, and `openvino` (for the 53 Keras ops) or all 5 gates across all 4 backends (for the 128 held-out tasks). All deltas below are **matched to each run's own base model** (Run 1 and Run 2a vs. Base 4B; Run 2b vs. Base 9B).

### 4B Family (`Qwen/Qwen3.5-4B` — Matched to Base 4B)

| Split (Tasks) | Base 4B | Run 1 (v2) [Δ vs. Base 4B] | Run 2a (v3) [Δ vs. Base 4B] |
|---|---:|---:|---:|
| **Held-out synthetic (128, selection metric)** | 0/128 (0.0%) | 87/128 (68.0%) [+68.0 pp] | **93/128 (72.7%) [+72.7 pp]** |
| **Clean queue (32, headline)** | 0/32 (0.0%) | 4/32 (12.5%) [+12.5 pp] | **6/32 (18.8%) [+18.8 pp]** (TF-free count: 7/32) |
| Exposed queue (4, disclosed) | 0/4 (0.0%) | 0/4 (0.0%) [0.0 pp] | 0/4 (0.0%) [0.0 pp] |
| All queue (36) | 0/36 (0.0%) | 4/36 (11.1%) [+11.1 pp] | 6/36 (16.7%) [+16.7 pp] (TF-free: 7/36) |
| Recent-gold (17, separate) | 1/17 (5.9%) | 3/17 (17.6%) [+11.8 pp] | 6/17 (35.3%) [+29.4 pp] |
| All Keras ops (53) | 1/53 (1.9%) | 7/53 (13.2%) [+11.3 pp] | 12/53 (22.6%) [+20.8 pp] (TF-free: 13/53) |
| Adaption LLM-judge win rate (tie-breaker only) | — | 0.6241 | 0.6791 |

### 9B Family (`Qwen/Qwen3.5-9B` — Matched to Base 9B)

| Split (Tasks) | Base 9B | Run 2b (v3) [Δ vs. Base 9B] |
|---|---:|---:|
| **Held-out synthetic (128, selection metric)** | 0/128 (0.0%) | 89/128 (69.5%) [+69.5 pp] |
| **Clean queue (32, headline)** | 0/32 (0.0%) | 7/32 (21.9%) [+21.9 pp] |
| Exposed queue (4, disclosed) | 0/4 (0.0%) | 1/4 (25.0%) [+25.0 pp] |
| All queue (36) | 0/36 (0.0%) | 8/36 (22.2%) [+22.2 pp] |
| Recent-gold (17, separate) | 0/17 (0.0%) | 4/17 (23.5%) [+23.5 pp] |
| All Keras ops (53) | 0/53 (0.0%) | 12/53 (22.6%) [+22.6 pp] |
| Adaption LLM-judge win rate (tie-breaker only) | — | 0.6383 |

### Run 3 (`Qwen/Qwen3.5-4B`, v4, 2,298 rows; selected under Addendum 2 — matched to Base 4B)

AutoScientist: LoRA `r=32`, `alpha=64`, 3 epochs, lr `1.5e-4`, 2/3 rounds, win rate `0.6602`. Selected over Run 2a on held-out v2 (`91/103` vs `88/103`, exact McNemar `p = 0.63`; `SELECTION_RESULT_2.md`), recorded before any Run 3 Keras-op grading.

| Split (Tasks) | Base 4B | Run 3 [Δ vs. Base 4B] | genuine |
|---|---:|---:|---:|
| **Held-out v2 (103, selection metric)** | 8/103 (7.8%) | **91/103 (88.3%) [+80.6 pp]** | – |
| Held-out v1 (128, diagnostic) | 0/128 (0.0%) | 91/128 (71.1%) [+71.1 pp] | – |
| **Clean queue (32, headline)** | 0/32 (0.0%) | **5/32 (15.6%) [+15.6 pp]** | 5/32 |
| Exposed queue (4) | 0/4 | 1/4 (`arctanh`) | 0/4 |
| All queue (36) | 0/36 | 6/36 (16.7%) | 5/36 |
| Recent gold (17) | 1/17 (5.9%) | 4/17 (23.5%) [+17.6 pp] | 3/17 |
| All Keras ops (53) | 1/53 (1.9%) | 10/53 (18.9%) [+17.0 pp] | 8/53 |

TF-free counts equal the strict counts for Run 3 (its `rgb_to_grayscale` passes the `tf.image` reference test). **Added Dec 10:** two of Run 3's passes are not right even so. `arccosh` uses log2 instead of the natural log, and Keras's only arccosh value test uses inputs ≤ 1. `rgb_to_grayscale` returns float32 for integer images, and Keras's dtype test is float-only. The verifier rejects both, and their patches are withdrawn (`patches/INDEX.md`). Descriptive: mean per-op NumPy Keras test pass rate `57.0%`; 23 ops pass at least 90% of their NumPy tests (13 near-misses). **Rule 4:** Run 3 is below Runs 2a and 2b on the Keras ops (strict 10 vs 12 and 12; genuine 8 vs 9 and 11); this is reported and does not change the pre-registered selection.

### Failure causes on the 53 Keras ops (every run, per the protocol's reporting rules)

| Cause | Base 4B | Run 1 | Run 2a | Base 9B | Run 2b | Run 3 |
|---|---:|---:|---:|---:|---:|---:|
| passed | 1 | 7 | 12 | 0 | 12 | 10 |
| invented API path | 16 | 5 | 5 | 27 | 7 | 3 |
| forbidden import | 13 | 0 | 0 | 3 | 0 | 0 |
| cut off (rambling) | 21 | 0 | 1 | 20 | 1 | 1 |
| undefined name | 0 | 0 | 2 | 0 | 4 | 3 |
| contract (Gate 1) | 0 | 1 | 0 | 0 | 0 | 1 |
| wrong logic | 2 | 40 | 33 | 3 | 29 | 35 |

### Scaling & Selection

- **Data scaling (v2 → v3 on 4B):** Run 2a vs. Run 1 shifts held-out `pass@1` from `87/128 (68.0%)` to `93/128 (72.7%)` (`+4.7 pp`) and clean-queue `pass@1` from `4/32 (12.5%)` to `6/32 (18.8%)` (`+6.3 pp`). Run 2a also differs in learning rate (`1e-4` vs `5e-5`, chosen by AutoScientist), so this is a v3-run vs v2-run comparison, not a pure data ablation.
- **Model scaling (4B → 9B on v3):** Run 2b achieves `89/128 (69.5%)` held-out (`+69.5 pp` over Base 9B) and `7/32 (21.9%)` clean-queue (`+21.9 pp` over Base 9B), compared with Run 2a's `93/128 (72.7%)` held-out (`+72.7 pp` over Base 4B) and `6/32 (18.8%)` clean-queue (`+18.8 pp` over Base 4B). On the same v3 data, the 9B model scores lower on held-out and one op higher on the clean queue.
- **Descriptive, not pre-registered:** Mean per-op NumPy Keras test pass rate across all 53 ops, with the number of ops passing at least 90% of their NumPy tests (in brackets: of those, still failing somewhere, i.e. near-misses): Base 4B `8.0%`, 1 (0) → Run 1 `56.7%`, 21 (14) → Run 2a `59.2%`, 23 (11); Base 9B `6.8%`, 0 (0) → Run 2b `56.7%`, 21 (9). Like the 4B base, the 9B base mostly invents API paths (27 ops) or runs out of tokens (20 ops).

**Model selection, phase 1 (per `SELECTION_PROTOCOL.md`; superseded by Addendum 2, which selected Run 3, see above):** **Run 2a** was selected based on the highest held-out synthetic `pass@1` (`93/128 = 72.7%`, ahead of Run 2b `89/128` and Run 1 `87/128`; no tie-breaker needed), without using the clean-queue headline for selection. The selection was recorded (`SELECTION_RESULT.md`) before any Run 2a/2b Keras-op result was graded. Per protocol rule 4: Run 2b scores higher than Run 2a on the clean queue (`7/32` vs. `6/32`, strict counting) and on all 36 queue ops (`8/36` vs. `6/36`); this is reported and does not change the selection. The two runs tie on all 53 Keras ops (`12/53`). Headline Keras-op counts are strict: three `tf.image`-referenced correctness tests that Keras skips without TensorFlow were re-run with TensorFlow, and Run 2a's `rgb_to_grayscale` fails one (it drops the channel axis); the TF-free counts are given in brackets. Run 2a's patches from that phase are archived in `patches/run2a/`; the released patches are run 3's.

### Native-passthrough audit (added 2026-12-09, after selection)

The verified@8 verifier's lint found answers that pass Keras's tests while their "fallback" just calls the native op (every test backend has it, so the tests cannot tell). Counting only answers that pass Keras's tests **and** do their own computation (`runs/passthrough_audit.md`; strict Keras-test count in brackets when different): **all 53 Keras ops** Base 4B 1/53, Base 9B 0/53, Run 1 6/53 (7), Run 2b 11/53 (12), Run 2a 9/53 (12); **clean queue** Run 1 4/32, Run 2b 7/32, Run 2a 5/32 (6). The flagged answers are Run 1 `empty_like`; Run 2b `gcd`; Run 2a `empty_like`, `gcd`, `cross`. Selection is unchanged (held-out pass@1 only; rule 4: reported, not acted on), and Run 2a's `cross` patch is withdrawn.

### Release Note: Adapter-Loading Safety Guard

During Kaggle generation, the first `r2b` attempt picked up Run 1's 4B adapter; PEFT halted immediately on a tensor shape mismatch and produced no outputs. The generation notebooks now select adapters explicitly by run name and verify both the target base model and LoRA rank before loading (in addition to asserting `TAG`/`MODEL` agreement and verifying that every non-zero `lora_B` tensor loads).

### System results for Run 3 (added 2026-12-10; never used for selection)

- **verified@8** (`SELECTION_PROTOCOL_ADDENDUM_2.md` section 5): Run 3 reaches 13/53 on all 53 ops, all
  genuine. That is 8/32 on the clean queue, 1/4 exposed and 4/17 recent gold. 13 of the 18 accepted answers pass
  Keras's tests. Base 4B gets 1/53.
- **repair@4** (`SELECTION_PROTOCOL_ADDENDUM_4.md`; `REPAIR_RESULT.md`): Run 3 reaches 7/53 (clean queue 3/32),
  and Base 4B 2/53.
- **Every number,** recomputed from the raw files: `docs/NUMBERS.md`.

### Phase 2 (27B), refused by the platform

`PHASE2_SCALING_PROTOCOL.md` pre-registered Qwen3.6-27B on Run 3's exact data. AutoScientist refused it before
any run was created: 27–35B models need at least 10,000 rows (`PHASE2_LOG.md`).

