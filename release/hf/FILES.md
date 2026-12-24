# Files to upload

This list is for the maintainer and is not uploaded itself. Weights are not in git; the local paths are where
`make train` and `make gguf` put them.

| local file | path in the Hugging Face repo | bytes | sha256 |
|---|---|---|---|
| `models/agent-b/large_full/namerec-large_full-q8_0.gguf` | `namerec-large_full-q8_0.gguf` | 531067872 | `1e1efab4ebf77a094109f866ef38fa985baa7816ec4c41a86d6bc5c98227903a` |
| `models/large_full/adapter/adapter_model.safetensors` | `adapter/adapter_model.safetensors` | 8676008 | `d6d72c771c706d84b4a33dc787c320a353c90bed67f39b33830ab22f2ad33749` |
| `models/large_full/adapter/adapter_config.json` | `adapter/adapter_config.json` | 1139 | `7a15b8a7643088e22211b0feac1d9cda2160266ef6e018848113eb04b2cd4cfa` |
| `release/hf/export_config.yaml` | `export_config.yaml` | 795 | `980bbb6f05c7b33089d42a584df1e8caf10548cc6f3698d652ebf1641b387324` |
| `release/hf/LICENSE` | `LICENSE` | 11343 | `832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e` |
| `release/hf/README.md` | `README.md` (the model card) | | changes when the repo id is filled in |

Do not upload `models/large_full/adapter/README.md`: it is PEFT's empty template.

**Licence check.** `LICENSE` is Apache-2.0 with "Copyright 2024 Alibaba Cloud". Its git blob id,
`6634c8cc3133b3848ec74b9f275acaaa1ea618ab`, is the one the local Hugging Face cache records for the base model's
`LICENSE` at the revision used here (`ea3f2471cf1b1f0db85067f1ef93848e38e88c25`), so it is the same file. Check with
`git hash-object release/hf/LICENSE`. The base repo has no NOTICE file.

## Commands

Run from the repository root. `huggingface-cli` was replaced by `hf` in the installed huggingface_hub 2.4.0.

```bash
# 1. your repo id, filled in wherever the placeholder is
export HF_USER=your-hf-username
export REPO=$HF_USER/stripped-binary-name-recovery-0.5b
sed -i "s|YOUR_HF_USERNAME/|$HF_USER/|g" configs/export.yaml README.md release/hf/README.md

# 2. log in with a write token, create the repo as private
.venv/bin/hf auth login
.venv/bin/hf repos create "$REPO" --private

# 3. upload
.venv/bin/hf upload "$REPO" release/hf/README.md README.md
.venv/bin/hf upload "$REPO" release/hf/LICENSE LICENSE
.venv/bin/hf upload "$REPO" release/hf/export_config.yaml export_config.yaml
.venv/bin/hf upload "$REPO" models/large_full/adapter/adapter_config.json adapter/adapter_config.json
.venv/bin/hf upload "$REPO" models/large_full/adapter/adapter_model.safetensors adapter/adapter_model.safetensors
.venv/bin/hf upload "$REPO" models/agent-b/large_full/namerec-large_full-q8_0.gguf namerec-large_full-q8_0.gguf

# 4. test the download (keeps your export as a backup)
mv models/agent-b/large_full/namerec-large_full-q8_0.gguf models/agent-b/large_full/namerec-large_full-q8_0.gguf.bak
make download-model

# 5. make it public once the page looks right
.venv/bin/hf repos settings "$REPO" --public
```

Afterwards, remove the "Not published yet" note from section 5 of the main README and commit the filled-in repo id. The
card links to the GitHub repository, so that has to be public too, or the link and the plugin are unreachable.
