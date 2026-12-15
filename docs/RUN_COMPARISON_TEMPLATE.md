## Run Comparison & Model Selection

All runs were trained in Adaption AutoScientist raw mode (SFT LoRA, augmentation off, reasoning off, loss on answers only) with hyperparameters chosen by AutoScientist:
- **Run 1 (`Qwen/Qwen3.5-4B`, v2, 1,494 rows):** LoRA `r=32`, 3 epochs, lr `5e-5`; Adaption win rate `0.6241`.
- **Run 2a (`Qwen/Qwen3.5-4B`, v3, 1,818 rows):** LoRA `r=32`, 3 epochs, lr `1e-4`; Adaption win rate `0.6791`.
- **Run 2b (`Qwen/Qwen3.5-9B`, v3, 1,818 rows):** LoRA `r=16`, 6 epochs, lr `1e-4`; Adaption win rate `0.6383`.

Every `pass@1` score requires passing all Keras unit tests across `numpy`, `jax`, `mlx`, and `openvino` (for the 53 Keras ops) or all 5 gates across all 4 backends (for the 128 held-out tasks). All deltas below are **matched to each run's own base model** (Run 1 and Run 2a vs. Base 4B; Run 2b vs. Base 9B).

### 4B Family (`Qwen/Qwen3.5-4B` — Matched to Base 4B)

| Split (Tasks) | Base 4B | Run 1 (v2) [Δ vs. Base 4B] | Run 2a (v3) [Δ vs. Base 4B] |
|---|---:|---:|---:|
| **Held-out synthetic (128, selection metric)** | 0/128 (0.0%) | 87/128 (68.0%) [+68.0 pp] | [TBD]/128 ([TBD]%) [+[TBD] pp] |
| **Clean queue (32, headline)** | 0/32 (0.0%) | 4/32 (12.5%) [+12.5 pp] | [TBD]/32 ([TBD]%) [+[TBD] pp] |
| Exposed queue (4, disclosed) | 0/4 (0.0%) | 0/4 (0.0%) [0.0 pp] | [TBD]/4 ([TBD]%) [+[TBD] pp] |
| All queue (36) | 0/36 (0.0%) | 4/36 (11.1%) [+11.1 pp] | [TBD]/36 ([TBD]%) [+[TBD] pp] |
| Recent-gold (17, separate) | 1/17 (5.9%) | 3/17 (17.6%) [+11.8 pp] | [TBD]/17 ([TBD]%) [+[TBD] pp] |
| All Keras ops (53) | 1/53 (1.9%) | 7/53 (13.2%) [+11.3 pp] | [TBD]/53 ([TBD]%) [+[TBD] pp] |
| Adaption LLM-judge win rate (tie-breaker only) | — | 0.6241 | 0.6791 |

### 9B Family (`Qwen/Qwen3.5-9B` — Matched to Base 9B)

| Split (Tasks) | Base 9B | Run 2b (v3) [Δ vs. Base 9B] |
|---|---:|---:|
| **Held-out synthetic (128, selection metric)** | [TBD]/128 ([TBD]%) | [TBD]/128 ([TBD]%) [+[TBD] pp] |
| **Clean queue (32, headline)** | [TBD]/32 ([TBD]%) | [TBD]/32 ([TBD]%) [+[TBD] pp] |
| Exposed queue (4, disclosed) | [TBD]/4 ([TBD]%) | [TBD]/4 ([TBD]%) [+[TBD] pp] |
| All queue (36) | [TBD]/36 ([TBD]%) | [TBD]/36 ([TBD]%) [+[TBD] pp] |
| Recent-gold (17, separate) | [TBD]/17 ([TBD]%) | [TBD]/17 ([TBD]%) [+[TBD] pp] |
| All Keras ops (53) | [TBD]/53 ([TBD]%) | [TBD]/53 ([TBD]%) [+[TBD] pp] |
| Adaption LLM-judge win rate (tie-breaker only) | — | 0.6383 |

### Failure causes on the 53 Keras ops (every run, per the protocol's reporting rules)

| Cause | Base 4B | Run 1 | Run 2a | Base 9B | Run 2b |
|---|---:|---:|---:|---:|---:|
| passed | 1 | 7 | [TBD] | [TBD] | [TBD] |
| invented API path | 16 | 5 | [TBD] | [TBD] | [TBD] |
| forbidden import | 13 | 0 | [TBD] | [TBD] | [TBD] |
| cut off (rambling) | 21 | 0 | [TBD] | [TBD] | [TBD] |
| undefined name | 0 | 0 | [TBD] | [TBD] | [TBD] |
| contract (Gate 1) | 0 | 1 | [TBD] | [TBD] | [TBD] |
| wrong logic | 2 | 40 | [TBD] | [TBD] | [TBD] |

### Scaling & Selection

- **Data scaling (v2 → v3 on 4B):** Run 2a vs. Run 1 shifts held-out `pass@1` from `87/128 (68.0%)` to `[TBD]/128 ([TBD]%)` (`[±TBD] pp`) and clean-queue `pass@1` from `4/32 (12.5%)` to `[TBD]/32 ([TBD]%)` (`[±TBD] pp`).
- **Model scaling (4B → 9B on v3):** Run 2b achieves `[TBD]/128 ([TBD]%)` held-out (`+[TBD] pp` over Base 9B) and `[TBD]/32 ([TBD]%)` clean-queue (`+[TBD] pp` over Base 9B), compared with Run 2a's `[TBD]/128 ([TBD]%)` held-out (`+[TBD] pp` over Base 4B) and `[TBD]/32 ([TBD]%)` clean-queue (`+[TBD] pp` over Base 4B).
- **Descriptive, not pre-registered:** Mean per-op NumPy Keras test pass rate across all 53 ops: Base 4B `8.0%` → Run 1 `56.7%` (`14` ops ≥90%) → Run 2a `[TBD]%` (`[TBD]` ops ≥90%); Base 9B `[TBD]%` → Run 2b `[TBD]%` (`[TBD]` ops ≥90%).

**Model selection (per pre-registered `SELECTION_PROTOCOL.md`):** **[SELECTED_RUN]** is selected as the final released adapter based on the highest held-out synthetic `pass@1` (`[WINNING_HELDOUT]/128 = [WINNING_PCT]%` [; tie broken by Adaption win rate `[WINNING_WR]` vs. `[RUNNER_UP_WR]`, noting that win rates come from each run's own dataset split and are not strictly comparable between v2 and v3 runs | — no tie-breaker needed]), without using the clean-queue headline for selection. [If applicable, per protocol rule 4: Run [X] scores higher on the clean queue (`[a]/32` vs. `[b]/32`); this is reported and does not change the selection.] Released patches (`patches/`) come from the selected run only.

### Release Note: Adapter-Loading Safety Guard

During Kaggle generation, the first `r2b` attempt picked up Run 1's 4B adapter; PEFT halted immediately on a tensor shape mismatch and produced no outputs. The generation notebooks now select adapters explicitly by run name and verify both the target base model and LoRA rank before loading (in addition to asserting `TAG`/`MODEL` agreement and verifying that every non-zero `lora_B` tensor loads).
