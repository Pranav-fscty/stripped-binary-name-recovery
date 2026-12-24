# Agent A: full local training (branch feat/full-training, worktree /home/pranav/snr-train)

**Best full-run adapter (absolute path): `/home/pranav/stripped-name-recovery/models/mvp_full/adapter`**
(epoch 2 of 3, step 2082, chosen by validation masked F1; written by PID 1332 from the main checkout.
The 30-minute capped adapter is `/home/pranav/stripped-name-recovery/models/mvp/adapter`.)

## Progress

- 2026-12-10T09:45Z worktree venv: overlay on main's venv (`zz_main_venv.pth`) + editable install of this worktree's `src/`.
- 2026-12-10T09:50Z `results/agent-a/capped_run_summary.json` written by `scripts/agent_a_capped_summary.py` (`make capped-summary`).
- 2026-12-10T09:55Z `scripts/agent_a_eval_adapter.py` + `make eval-full`: tested by (a) re-scoring the capped run's stored
  predictions, which reproduces `results/mvp/eval.json` exactly (overall and per variant), and (b) generating with the capped
  adapter on CPU (4 threads, 16 functions; GPU reserved for PID 1332). `results/agent-a/eval_capped.json` = capped run with CIs.
- 2026-12-10T09:59Z waiting for PID 1332 (polled every 5 min with `ps -p 1332`; not touched).
- 2026-12-10T17:49Z PID 1332 exited with code 0 (`exit 0` at the end of its train.log): 3123/3123 steps, 3 epochs, no resume needed.
- 2026-12-10T17:55Z `make capped-vram-replay` (GPU, 40 steps + worst-case micro-batch) -> `results/agent-a/capped_vram_replay.json`;
  `make capped-summary` re-run to include it.
- 2026-12-10T18:05Z `make full-vs-capped` (GPU eval of the best adapter, 4-bit nf4 base, same code path as the capped eval)
  -> `results/agent-a/eval_full.json`, `results/agent-a/full_vs_capped.json`; full run's train.json / train_curve.json copied
  to `results/agent-a/full_run/`. `make test`: 90 passed.

## Decisions

- D-A-1: The capped run's loss curve can only be partly reconstructed. The trainer printed a 20-step running mean and did not
  save it, and the console log was not kept. The surviving points (step 1, 20, 40, 1220, final) come from `results/mvp/train.json`
  and the stdout lines kept in the Claude Code transcript of the session that ran it. Each point in the JSON names its source.
- D-A-2: The capped run did not record peak VRAM. Reported instead: (a) the pre-training probe of the same configuration on
  synthetic 4 x 1200-token batches (2.0 GB allocated), and (b) a replay of its first 40 steps on the real batches (same config,
  seed, batch order) plus one micro-batch of the 4 longest training examples: 1.948 GB allocated, 2.236 GB reserved.
- D-A-3: The eval script is a new script rather than a change to `namerec.evaluate`, so it can take any adapter path and any
  dataset dir (main's read-only `data/mvp/dataset` by default) without touching shared pipeline code. It reuses
  `namerec.metrics` (bootstrap_ci, paired_bootstrap_diff) so the numbers are defined the same way.
- D-A-4: CIs: percentile bootstrap over functions, 2000 resamples, seed 0, for EM/P/R/F1, overall and per compiler x opt level.
  The run comparison is a paired bootstrap of per-function differences on the same 815 test functions.
- D-A-5: The capped run's test predictions are the stored ones from its original eval (`results/mvp/predictions_*.jsonl`, GPU,
  4-bit). The full run was evaluated with the same Predictor code on the same GPU and precision, so the two are comparable.
- D-A-6: `train_minutes` of the full run (501.26) is not trustworthy. The trainer measures it with `time.time()`, and the wall
  clock jumped during the run: at step 2680 the log said 432.3 min while `ps -p 1332` reported 3 h 23 min of process time.
  Most likely the machine slept. Treat 501 min as an upper bound; not reported as a training-time result.

## Results (from results/agent-a/full_vs_capped.json)

| run | steps | epochs | eff. batch | peak VRAM allocated | test raw EM [95% CI] | test raw F1 [95% CI] | test masked EM [95% CI] | test masked F1 [95% CI] |
|---|---|---|---|---|---|---|---|---|
| capped (30 min) | 1223 / 2082 | 1.175 | 4 x 2 | 1.948 GB (replay) | 14.7 [12.4, 17.2] | 25.3 [22.8, 27.8] | 1.0 [0.4, 1.7] | 8.6 [7.3, 9.9] |
| full, best epoch (2 of 3) | 2082 of 3123 | 2.0 | 2 x 4 | 1.819 GB (logged) | 15.3 [13.0, 17.8] | 26.2 [23.6, 28.7] | 1.3 [0.6, 2.1] | 8.6 [7.3, 10.0] |

Paired difference, full minus capped (same 815 functions): raw F1 +0.9 [-0.5, +2.3], raw EM +0.6 [-0.6, +1.8],
masked F1 +0.0 [-1.1, +1.2], masked EM +0.4 [-0.4, +1.1] points. **No difference is significant.**

Full run, per epoch (validation split, 581 functions; val loss on a fixed 200-function sample):

| epoch | train loss (epoch mean) | val loss | val raw F1 | val masked F1 | val masked EM |
|---|---|---|---|---|---|
| 1 | 3.4986 | 5.6346 | 9.9 | 5.1 | 0.0 |
| 2 (selected) | 2.1215 | 6.2678 | 11.9 | 6.6 | 0.9 |
| 3 | 1.3928 | 6.5673 | 11.2 | 5.8 | 0.9 |

## README text to merge

### Full local training run (MVP dataset)

The 30-minute run stopped after 1.2 of 2 planned epochs. `configs/mvp_full.yaml` trains the same model
(Qwen2.5-Coder-0.5B-Instruct, 4-bit NF4 QLoRA, attention-only LoRA r=16, bf16) on the same MVP split with no time cap: 3 epochs,
micro-batch 2 x gradient accumulation 4 (effective batch 8, as before), gradient checkpointing, checkpoints every 200 steps
(re-running `make train` resumes). After every epoch it computes validation loss and greedy-decodes the whole validation
split. It keeps the epoch with the best validation masked subtoken F1. That was **epoch 2**.
Peak GPU memory was 1.82 GB allocated (2.58 GB reserved) on the RTX 4050 6 GB.

| run | optimiser steps | epochs | raw EM | raw F1 | masked EM | masked F1 |
|---|---|---|---|---|---|---|
| 30-min capped run | 1223 | 1.18 | 14.7 [12.4, 17.2] | 25.3 [22.8, 27.8] | 1.0 [0.4, 1.7] | 8.6 [7.3, 9.9] |
| full run, best epoch (2 of 3) | 2082 | 2.0 | 15.3 [13.0, 17.8] | 26.2 [23.6, 28.7] | 1.3 [0.6, 2.1] | 8.6 [7.3, 10.0] |

Percent on the 815-function test split; brackets are 95% percentile-bootstrap intervals over functions (2000 resamples).
Paired difference (full minus capped, same functions): raw F1 +0.9 [-0.5, +2.3], masked F1 +0.0 [-1.1, +1.2] points.

**Reading:** training longer did not measurably help. Training loss kept falling (3.50 -> 2.12 -> 1.39 per-epoch mean).
Validation loss rose every epoch (5.63 -> 6.27 -> 6.57), and validation F1 peaked at epoch 2. The model fits the
training projects but transfers little to unseen projects. The bottleneck is data (22 training projects) and the
string-leak shortcut (raw vs masked gap), not training time on this dataset.

Per compiler x optimisation level, test subtoken F1 with 95% CI (full run best epoch / capped run):

| | clang-O0 | clang-O2 | gcc-O0 | gcc-O2 |
|---|---|---|---|---|
| raw, full | 24.1 [19.5, 28.7] | 27.2 [20.4, 33.9] | 27.7 [23.3, 32.4] | 26.2 [20.4, 32.3] |
| raw, capped | 24.6 [20.2, 29.1] | 27.6 [20.8, 34.1] | 26.0 [21.6, 30.6] | 23.3 [17.7, 29.0] |
| masked, full | 8.9 [6.7, 11.3] | 9.3 [6.0, 13.0] | 8.1 [6.1, 10.4] | 8.3 [5.3, 11.6] |
| masked, capped | 8.7 [6.5, 11.1] | 10.9 [7.5, 14.7] | 8.0 [5.9, 10.1] | 7.5 [4.9, 10.3] |

Capped run, for the record (`results/agent-a/capped_run_summary.json`): 1223 of 2082 optimiser steps (1.175 epochs, 9784
examples seen), stopped by the 30-min cap; loss 6.44 (step 1) -> 6.02 (20) -> 5.32 (40) -> 2.28 (1220); one validation loss
at the end, 5.74. It logged neither a full loss curve nor GPU memory. A replay of its first 40 steps on the same batches
plus the longest micro-batch peaks at 1.95 GB allocated.

## Requested changes for integration

1. `src/namerec/train.py`: measure `train_minutes` / `elapsed_min` with `time.monotonic()` instead of `time.time()`, so a
   wall-clock jump (sleep, NTP) cannot inflate it (see D-A-6). Note: CLOCK_MONOTONIC on Linux does not count suspend, which
   is what "training minutes" should mean.
2. `README.md`: add the "Full local training run (MVP dataset)" section above (under Results, next to the `mvp` config).
3. `src/namerec/report.py`: render `results/agent-a/full_vs_capped.json` (or `results/mvp_full/*`) so the README tables
   above are generated, not pasted. Until then, the numbers above are copied from that file.
4. `results/mvp_full/` in the main checkout is untracked (written by PID 1332). Its train.json / train_curve.json are copied
   into `results/agent-a/full_run/` on this branch; main can either commit `results/mvp_full/` or drop it in favour of the copy.
5. `PROGRESS.md` / `DECISIONS.md`: decision #14 is superseded by the user's instruction (0.5B QLoRA trains locally on the
   RTX 4050; Kaggle for 1.5B). Add D-A-1..6 as needed.
