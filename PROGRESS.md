# PROGRESS (UTC timestamps, 2026-11-11)

Budget: 5 h, started 14:20Z, target finish ~19:20Z.

- [x] 14:20 environment verified (gcc 15.2, clang 21.1, JDK 21+25, RTX 4050 6 GB, 7.4 GB RAM)
- [x] 14:30 Ghidra 12.2 in ~/tools (needs JDK 25); export script proven on one stripped binary (kilo, 15 s)
- [x] 14:37 catalog: 42 projects build on gcc/clang x O0/O2; core modules + unit tests written
- [x] 14:38 smoke dataset built and validated (first commit)
- [x] 14:45 out-of-memory incident during MVP decompile (too many Ghidra workers); fixed worker cap, per-binary timeout, lz4 dropped from mvp
- [x] 15:05 MVP decompile done (120 binaries, 18.8 min with 3 workers); MVP dataset built and validated
- [x] 15:17 PyTorch/CUDA wheels finally installed (slow network: ~55 min of download)
- [x] 15:25 zero-shot baseline runs (0.5B model mostly echoes the FUN_ placeholder)
- [x] 15:33 training speed fixed (loss on target positions only + gradient checkpointing)
- [x] 15:38 smoke: train, eval, plugin headless test, SAE study, report all pass (second commit)
- [x] 16:19 MVP GPU chain done: baselines, train (stopped by 30 min cap), eval, plugin test, SAE study
- [x] 15:42-17:00 session paused (usage limit)
- [x] 17:02 MVP results reported and committed; private GitHub repo created
- [x] 17:27 3x fresh-clone `make e2e` (smoke) all PASS; dataset hashes, splits, baselines identical
- [x] README / FINAL_REPORT / TESTING written; pushed; remote clone `make test` (see TESTING.md)

Not done (as of 2026-11-11; see the 2026-12-10/11 section for what changed): cloud-LLM baseline (skipped by
choice), GGUF export, O1/O3 builds, Kaggle run, fresh-clone `make e2e` for the MVP config (MVP was run stage
by stage in the development tree).

# PROGRESS (UTC, 2026-12-10/11): owner changes, four parallel agents, integration

Owner changes: the model must run on users' CPUs (GGUF + llama.cpp serving required, CPU seconds per function
reported next to accuracy); the 0.5B QLoRA trains locally on the RTX 4050, Kaggle is for the 1.5B run
(DECISIONS #14 superseded). Work was split over four git worktrees/branches; each agent kept
`notes/agent-*.md` (full logs there).

- [x] 2026-12-10 09:30 resumable epoch training, per-epoch validation generation, best-epoch selection,
  bootstrap CIs (`57f5536`); full MVP run (`configs/mvp_full.yaml`) started on the GPU from main (PID 1332)
- [x] 09:40 `Prep for parallel agents` (`9aa3686`): `mk/*.mk` include, `notes/`; worktrees
  `feat/full-training` (A), `feat/gguf-cpu` (B), `feat/corpus-large` (C), `feat/kaggle-prep` (D);
  MVP dataset and 30-min adapter made read-only for the duration
- [x] A 09:50-10:00 capped-run summary (`results/agent-a/capped_run_summary.json`), `make eval-full` with CIs
- [x] B 10:00-10:15 llama.cpp `b12651` built, `make gguf` (30-min adapter): F16 / Q8_0 / Q4_K_M
- [x] D 10:08-10:43 Kaggle notebook, `configs/kaggle_1p5b*.yaml`, reproducible dataset zip, CPU dry run of the
  notebook incl. a resume across two sessions: 9/9 checks passed
- [x] B 10:48 parity found an llama-cpp-python detokenize bug (11/1630 prompts), fixed; 1630/1630 identical prompts
- [x] C 10:05-10:50 catalog probe: 301 candidates, 186 accepted, 200 used (`configs/large.yaml`)
- [x] C 10:50-19:03 large build (800/800) and decompile (800/800); ~3 h 52 min of the wall time was VM suspension
- [x] B 10:50-18:38 GGUF full test-set eval (30-min adapter) under heavy load; 18:39-20:37 CPU bench under load
- [x] A 17:49 full MVP run finished (exit 0, 3 epochs, no resume needed); best epoch 2 by val masked F1
- [x] A 18:05 full vs capped evaluation on the GPU with paired bootstrap (`results/agent-a/full_vs_capped.json`)
- [x] C 19:10 large dataset validated (10/10 checks after the `cpuid` false positive fix); 19:55 cheap baselines
- [x] B 2026-12-11 08:15-09:25 plugin test on the llama.cpp backend; idle CPU bench; parity re-run; branch pushed
- [x] 2026-12-11 13:20 integration in main: merged B, A, D, C in that order (`--no-ff`), no conflicts,
  `make test` after each merge: 100 / 102 / 102 / 109 passed (2 skipped: real-GGUF tests, no GGUF in main yet)
- [x] 13:23 integration fixes from the agents' requested changes (`1fb5932`, DECISIONS #64-#68); MVP dataset and
  adapter writable again
- [x] 13:28-13:30 `make cpu-deps` in main's venv; `make gguf` of the best adapter (`models/mvp_full/adapter`)
- [x] 13:31-14:48 `make bench-cpu` (mvp_full GGUFs) with no other jobs running; replaces the under-load timings
- [x] 14:50 worktree outputs moved into main (`data_large/`, `builds_large/`, `models/agent-b/mvp/`,
  `data/agent-b/`, `data/kaggle_upload/`), then all four worktrees removed (`git worktree remove`)
- [x] 14:49-17:16 `make gguf-eval` (mvp_full Q8_0 / Q4_K_M on the full raw + masked test sets, 4 threads)

## 2026-12-11: training on the large corpus

- [x] loss check before training: only the target-name tokens + `<|im_end|>` carry labels (2581 examples checked, loss
  equal to Hugging Face's masked loss); it had no test, now `tests/test_train_loss.py`
- [x] 20:33 `make train CONFIG=configs/large_full.yaml` started on the RTX 4050 (44022 train functions, 11006 steps)
- [x] `make eval-large`, `make gguf-threshold` written and tested while training runs
- [x] 2026-12-12 10:41 training finished: 11006 steps, 2 epochs, 544 min of process time, no resume needed (the wall
  time includes ~5 h of laptop sleep); best epoch 1 by val masked F1 (0.05562 vs 0.05553 in epoch 2, practically a tie;
  val loss 4.72 vs 4.96) (`results/large_full/train.json`)
- [x] 10:42-11:41 `make eval-large`: large adapter on the 815 MVP test functions and on the large test set. The third
  stage (MVP adapter on the large test set) died with "CUDA error: unknown error" at ~11:43 while the GGUF export ran
  next to it (cause not confirmed); rerun alone, finished 12:40; then `make compare-large`
- [x] 11:43 `make gguf GGUF_TAG=large_full GGUF_QUANTS=Q8_0` (506.47 MiB)
- [x] result (`results/large_full/large_vs_mvp.json`): on 27 unseen projects raw exact match 13.5% vs 9.2% (+4.3 points,
  project CI [+1.1, +7.6]), raw F1 21.5 vs 19.1, masked F1 5.2 vs 5.2 (no difference)
- [x] 12:41-13:51 `make gguf-eval GGUF_TAG=large_full GGUF_QUANTS=Q8_0`: raw F1 27.5 (GPU 27.5), masked F1 9.2 (GPU 8.8)
- [x] 13:53-14:25 `make bench-cpu` (large_full Q8_0) with no other jobs running: 2.68 s/function at 4 threads, 7.08 at 1
- [x] 14:25-18:35 `make gguf-threshold GGUF_TAG=large_full` (5450 val functions): threshold -0.778, val precision 50.0%
  at 11.9% coverage, MVP test 89.5% at 20.6%. The gap between the two comes from names visible in the pseudocode;
  the results file now splits by that (not visible: val 16.2%, test 34.8%) and scores the masked test set (13.7%)
- [x] threshold set in `configs/export.yaml` and as the plugin script's default; `large_full` is the default GGUF model
- [x] plugin test at -0.778: `clox` gcc-O2 0/70 renamed (expected from the stored confidences, max -0.863), so renaming
  was also tested on `qrcodegen` gcc-O2 (`PLUGIN_PROJECT=qrcodegen`): 21/27 renamed, 76.2% exact
- [x] `make test`: 120 passed, none skipped (the real-GGUF tests now accept the Q8_0 file)

## 2026-12-13: baselines on unseen projects, string dropout

- [x] pushed the 10 commits of the large-corpus run to `main` (first push timed out with HTTP 408; retried with a larger
  `http.postBuffer`)
- [x] `scripts/baselines_unseen.py` (27 min, BM25 over 44022 train functions): masked F1 on unseen projects: most frequent
  0.3, BM25 1.5, large model 5.2; 39.6% of the model's masked F1 comes from its 20 most frequent predicted subtokens
- [x] string dropout (`string_dropout_p`, DECISIONS #80-#82): training functions get the masked test set's string masking
  with p = 0.5, seeded per function id; val/test untouched (tests/test_string_dropout.py); `make test`: 124 passed
- [x] 2026-12-14 08:08-12:06 `make train CONFIG=configs/large_dropout.yaml` (1 epoch, 5503 steps, 237 min, no resume):
  22146/44022 training functions masked; val masked F1 6.05 (large_full epoch 1: 5.56), val raw F1 12.00 (12.44)
- [x] 12:08-14:39 `make eval-dropout` (the machine slept for part of it): large test set raw + masked, then
  `scripts/compare_dropout.py`. Unseen projects, `large_dropout` - `large_full`: masked F1 +0.98 points (project CI
  [+0.65, +1.41]), raw F1 -0.38 ([-1.50, +0.71]); `large_full` predicted `masked` in 3.49% of masked functions,
  `large_dropout` in 0.03%
- [x] rule #82 not passed (gain below +2 points); default model stays `large_full` (DECISIONS #83)

## 2026-12-15: Kaggle 1.5B run prepared, SAE study of copying

- [x] `configs/kaggle_1p5b_large.yaml`: 1.5B, large corpus, string dropout 0.5, 1 epoch (5503 steps), fp16, micro-batch
  4 x 2, checkpoint every 500 steps, 540 training min per session (DECISIONS #85)
- [x] notebook: a session stopped at the time cap skips the test evaluation (DECISIONS #86)
- [x] pre-registered rule for the 1.5B (DECISIONS #84) and `make compare-1p5b` (`scripts/compare_dropout.py` now takes
  the model, thresholds and rule reference as options; its default output is byte-identical to before)
- [x] expected GGUF size (`scripts/gguf_size_estimate.py`): Q8_0 1.647 GB, F16 3.09 GB; `configs/export.yaml` entries can
  override the base model and repetition penalty (1.1 for the 1.5B); CPU s/function to be measured after export
- [x] local check: 1.5B 4-bit inference at batch 16 peaks at 3.2 GB on the 6 GB GPU; full local eval ~70 min
- [x] `make package-kaggle KAGGLE_CONFIG=configs/large.yaml`: 30.6 MB, sha256 71c069ff...b442, code e43ef93 (clean)
- [x] docs/KAGGLE.md: exact steps for this run (sessions 1 and 2, download, local eval, rule, GGUF/CPU)
- [x] `make kaggle-dryrun` at e43ef93: PASSED (9/9 checks, 408 s, resume from step 2 to 3). Its session 1 stops by
  max_steps, so the new skip-at-time-cap branch is not exercised by it
- [x] SAE study of copying on `large_full` (preliminary, `make sae-copy`, DECISIONS #89, #90): 18.6% of unseen test
  functions have their name visible; new SAE on `large_full`; feature 247 predicts visibility with test precision 81.4% /
  recall 92.0%; removing the top 5 costs 1.5 raw F1 points on visible functions (2.1 at every step), the control ~0;
  on `large_dropout` feature 247 stays active, the other four are near silent, but the SAE transfers poorly (FVE < 0)
- [ ] after the Kaggle run: local `make eval CONFIG=configs/kaggle_1p5b_large.yaml`, `make compare-1p5b`, GGUF + CPU
  benchmark (docs/KAGGLE.md A5-A6)
