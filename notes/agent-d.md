# Agent D: Kaggle preparation for the 1.5B run

Worktree `../snr-kaggle`, branch `feat/kaggle-prep`. CPU only (`CUDA_VISIBLE_DEVICES=""`, 1 thread), no training.

## Progress

- 2026-12-10T10:08Z Read the training/eval code. `train.py` already supports `checkpoint_every`, `resume`,
  `eval_each_epoch` and best-epoch selection, so no src change is needed for resumable Kaggle runs.
  Found two issues to handle in the notebook (D-D-2, D-D-3).
- 2026-12-10T10:20Z Wrote `scripts/package_kaggle.py`, `configs/kaggle_1p5b.yaml`, `configs/kaggle_1p5b_large.yaml`,
  `configs/kaggle_smoke.yaml`, the notebook, `scripts/kaggle_dryrun.py`, `mk/agent-d.mk`, `docs/KAGGLE.md`.
- 2026-12-10T10:27Z Packaged the MVP dataset (read from main's `data/mvp/dataset`):
  `results/agent-d/package_mvp.json`. Packaging twice gave the same sha256 (reproducible zip).
- 2026-12-10T10:32Z Worktree venv installed (the first `pip install` died without output; the retry succeeded).
  `make test`: 88 passed.
- 2026-12-10T10:33Z Committed `bc77e04`. First CPU dry run: all 9 checks passed. It surfaced a
  DeprecationWarning (`re.split` positional maxsplit) in the notebook, fixed in `a397fee` together with
  fixed cell ids, so regenerating the notebook gives an identical file.
- 2026-12-10T10:43Z Final dry run on `a397fee`: all 9 checks passed in 279.4 s (budget 15 min),
  `results/agent-d/dryrun.json`. Session 1 (bundled code) stopped at step 2; session 2 (git clone,
  session 1's output attached as input) resumed from step 2 and finished step 3. Both produced a results
  zip with the adapter and eval.json. Re-packaged MVP via `make package-kaggle`:
  `results/agent-d/package_mvp.json` (3,888,830 bytes, sha256 `68403a43...`).
- Not exercised locally: a real GPU (fp16/T4 path, 4-bit loading, VRAM), pip installs on Kaggle's image,
  the `GITHUB_TOKEN` clone, and the `stopped_by: time_cap` branch (the dry run stops sessions with
  `max_steps`; the resume code path is the same).

## Decisions

- **D-D-1 Code reaches Kaggle by git clone of `main`, with the dataset's code bundle as fallback.**
  The repo is private, so a clone needs a `GITHUB_TOKEN` Kaggle secret. With it, merged changes
  (Agent A's training code) are used without re-packaging. Without it, the notebook unpacks
  `code/namerec-src.tar.gz` (`git archive HEAD` at packaging time) from the dataset. A wheel was rejected
  because `namerec.config.ROOT` is derived from the package's file location (configs/, results/,
  ghidra_scripts/ must sit next to `src/`), so a non-editable install would put every path in site-packages.
  Stages run as `python -m namerec.cli`-equivalent subprocesses with `PYTHONPATH=<repo>/src`.
- **D-D-2 fp16 on the T4 is forced in the notebook launcher.** `model.compute_dtype()` calls
  `torch.cuda.is_bf16_supported()`, which in torch 2.15 defaults to `including_emulation=True`
  and returns True on Turing (capability 7.5). The run would then use emulated bf16 and skip loss scaling.
  The notebook's stage launcher replaces that function with `lambda *a, **k: False` when the
  capability is below 8, then calls `namerec.cli.main()`. See the requested change below.
- **D-D-3 Per-session time cap.** `train.py` restores `elapsed_min` from the checkpoint, so
  `time_cap_minutes` is cumulative across resumes. The notebook writes `configs/_session_<name>.yaml` with
  `time_cap = minutes already spent + 540`, so every Kaggle session gets a full 540 min of training.
- **D-D-4 540 min training per session.** Kaggle GPU sessions end at 12 h and the weekly quota is about 30 h.
  That leaves about 3 h for pip, the model download, per-epoch validation generation (not counted by the cap),
  the test eval and zipping. Checkpoint every 100 optimiser steps; a timed-out session loses at most 100 steps.
- **D-D-5 Resume = copy `models/<name>/` from the attached previous output.** Kaggle wipes
  `/kaggle/working` between sessions. The notebook searches `/kaggle/input` for
  `models/<name>/checkpoint/state.pt`, keeps the highest step, and copies the whole `models/<name>/`
  folder: the checkpoint *and* the best-epoch `adapter/`, which `train.py` keeps only there. It also
  copies `results/<name>/` (train curve).
- **D-D-6 Hyperparameters for 16 GB:** micro-batch 4 x accumulation 2 (effective 8, as in mvp/mvp_full),
  1024 code tokens, LoRA r16/alpha32 on all 7 projections (attention + MLP), 3 epochs on MVP, best epoch by
  val masked F1 over all 581 val functions. `compare_to: mvp` works on Kaggle because
  `results/mvp/predictions_*.jsonl` are tracked. The large-corpus config uses 2 epochs and caps validation
  generation at 1500.
- **D-D-7 Dependencies:** keep Kaggle's torch and pip-install the repo's pinned training libraries, read
  from the cloned `pyproject.toml`. The pinned torch is installed only if the import check fails. The server
  deps (fastapi, uvicorn, ...) are skipped.
- **D-D-8 Dataset zip is byte-reproducible:** fixed entry timestamps and order. The zip goes to the
  gitignored `data/kaggle_upload/`. The manifest records a sha256 per file, and the notebook verifies
  them before training.
- **D-D-9 Accelerator "GPU T4 x2":** Kaggle offers T4s in pairs. The code loads onto one device
  (`device_map {"": 0}`), and the notebook sets `CUDA_VISIBLE_DEVICES=0` for its subprocesses.
- **D-D-10 New file `scripts/kaggle_dryrun.py`** (not in the owned list, but new and used only by
  `make kaggle-dryrun`). The notebook reads `SNR_*` environment variables, used only by the dry run, to
  relocate `/kaggle/input` and `/kaggle/working`, skip pip, allow CPU and stop at a given step. On Kaggle
  none are set.
- **D-D-11 `configs/kaggle.yaml` left untouched** (README references it). It is superseded by
  `configs/kaggle_1p5b.yaml`, and the notebook no longer uses it.

## Requested changes for integration

1. `src/namerec/model.py::compute_dtype`: use `torch.cuda.is_bf16_supported(including_emulation=False)`
   (or a `model.dtype` config key). Without it, every T4/V100 user gets emulated bf16. The notebook works
   around it (D-D-2); with the fix the workaround is a no-op.
2. `src/namerec/train.py`: an optional per-session cap (e.g. `session_time_cap_minutes` measured from
   process start) would remove the session-config rewrite in the notebook (D-D-3).
3. `src/namerec/train.py`: on `stopped == "time_cap"`, write a checkpoint after the partial-epoch
   evaluation. Today two things go wrong. Up to `checkpoint_every` steps are lost. Worse, that
   evaluation may overwrite `adapter/` as the new best while the last checkpoint still holds the older
   `best`. After a resume, if no later epoch beats the older best, the adapter on disk (partial epoch) and
   `train.json["selected"]` (older epoch) disagree.
4. `src/namerec/report.py::render_all` renders every folder in `results/`, which would include
   `results/agent-d/` (and the other agents' folders) as configs. Skip `agent-*`.
5. `.gitignore`: nothing needed for Agent D (`data/` already covers `data/kaggle_upload/` and `data/kaggle_dryrun/`).
6. README "Kaggle" paragraph and layout list: point to `docs/KAGGLE.md`, `configs/kaggle_1p5b.yaml` and
   `make package-kaggle` (text below).

## README text to merge

### Training the 1.5B model on Kaggle

The 1.5B model (Qwen2.5-Coder-1.5B-Instruct, QLoRA) trains on a free Kaggle GPU with
`notebooks/train_kaggle.ipynb` and `configs/kaggle_1p5b.yaml`. Step-by-step instructions are in
`docs/KAGGLE.md`. In short:

```bash
make package-kaggle            # data/kaggle_upload/snr-dataset-mvp.zip, size + sha256 printed
```

Upload the zip as a private Kaggle dataset. Import the notebook and set Accelerator = GPU T4 x2,
Internet = on, then Save & Run All. Download `snr_kaggle_1p5b_results.zip` and unzip it into the repo.
`python -m namerec.cli rescore --config configs/kaggle_1p5b.yaml` re-checks its numbers from the stored
predictions.

* fp16 with loss scaling (the T4 has no bf16), 4-bit NF4 base, gradient checkpointing, batch 4 x 2.
* Checkpoint every 100 steps and a 540-minute training cap per session (Kaggle stops sessions at 12 h).
  A run that hits the cap continues in a new version that takes the previous version's output as input.
* The notebook verifies the dataset checksums and uses the repo's own training, evaluation and metric code.

`make kaggle-dryrun` executes the notebook on CPU with the smoke data, including a resume across two
sessions (results/agent-d/dryrun.json: all checks passed, 279.4 s).

| Dataset zip (`make package-kaggle`) | train | val | test | size | sha256 |
|---|---|---|---|---|---|
| snr-dataset-mvp.zip (code @ a397fee) | 8325 | 581 | 815 | 3.89 MB | `68403a439abeca30...` |

Layout additions:

```
configs/          kaggle_1p5b.yaml, kaggle_1p5b_large.yaml (Kaggle T4 runs), kaggle_smoke.yaml (notebook dry run)
docs/KAGGLE.md    how to run the 1.5B training on Kaggle and bring the adapter back
scripts/          package_kaggle.py (dataset zip for Kaggle), kaggle_dryrun.py (CPU dry run of the notebook)
```

Replace README line 389 ("Train the 1.5B model on a free Kaggle T4 with `notebooks/train_kaggle.ipynb` and
`configs/kaggle.yaml`") with: "Train the 1.5B model on a free Kaggle T4: `docs/KAGGLE.md`
(`configs/kaggle_1p5b.yaml`)." `configs/kaggle.yaml` can be deleted at integration; nothing uses it any more.
