# Agent B: GGUF export and llama.cpp CPU serving (branch feat/gguf-cpu)

## Progress (UTC)

- 2026-12-10 09:56 started; worktree ../snr-gguf, overlay venv (main's site-packages via .pth, like the other worktrees)
- 10:00 llama.cpp pinned to tag b12651 (= commit f5e6915c2 vendored by llama-cpp-python 0.3.38); cloned to
  ~/tools/llama.cpp, `llama-quantize` built CPU-only with -j4
- 10:05 export package src/namerec/export/, configs/export.yaml, server backends, tests written;
  llama-cpp-python 0.3.38 building from the local sdist (CPU only, 4 jobs)
- 10:15 `make gguf` OK after adding sentencepiece (converter needs it for Qwen): F16 948 MiB,
  Q8_0 506 MiB, Q4_K_M 379 MiB (144/290 tensors fell back, D-B-7); `make test` 101 passed
- 10:48 parity run 1: prompt check found 11/1630 prompts differing -> llama-cpp-python detokenize
  bug (D-B-9), fixed + regression test; parity re-run: 1630/1630 identical prompts and token ids
- 10:50-18:38 full raw+masked test-set eval of Q8_0 and Q4_K_M (4 threads, machine under heavy load)
- 18:39-20:37 `make bench-cpu` (load average 8-10 throughout: labelled preliminary)
- 2026-12-11 08:15 `make gguf-plugin-test` (Q8_0, Q4_K_M) OK; machine now idle -> second bench run
  to cpu_bench_idle.json, parity re-run storing per-function names + agreement with the GPU eval
- 09:25 idle bench + parity done; `make serve-cpu` smoke-tested over HTTP; `make test` 102 passed;
  README text written (tables generated from results/agent-b/*.json); branch pushed

## Decisions

- **D-B-1 llama.cpp pinned to b12651.** It is exactly the commit (f5e6915c2) vendored by
  llama-cpp-python 0.3.38, so the converter / quantiser that write the GGUF and the runtime that
  reads it are the same llama.cpp. Pinned in configs/export.yaml; `scripts/export_gguf.sh` refuses
  a checkout at another tag.
- **D-B-2 Merge in fp32 on CPU, save fp16.** Base loaded in fp32 (no bitsandbytes on CPU), LoRA
  merged with `merge_and_unload`, cast to fp16. Note: the adapter was trained on a 4-bit NF4 base
  (QLoRA) and evaluated that way on GPU; the merged model uses the unquantised base, which is the
  standard export path but means GGUF results are not bit-for-bit the original eval (measured in
  gguf_eval.json `vs_reference`).
- **D-B-3 Own greedy loop instead of `Llama.create_completion`.** The transformers path
  (`Predictor.generate`) inherits `repetition_penalty: 1.05` from the base model's
  generation_config (only temperature/top_p/top_k are overridden) and reports log-probs of the
  *penalised* distribution. The llama backend reproduces that exactly: greedy argmax over logits
  with the HF penalty rule (divide positive / multiply negative logits of every token already in
  the sequence, prompt included), stop at <|im_end|>/<|endoftext|>, max_new_tokens from the
  pipeline config, confidence = mean log-prob before the stop token. Only last-position logits are
  read (`logits_all=False`), so memory stays at the KV cache instead of n_ctx x 152k floats.
  The penalty lives in export.yaml and `make gguf-parity` fails if it differs from generation_config.
- **D-B-4 No torch/transformers at serving time.** The llama backend builds the prompt with the
  same `namerec.prompt.build_prompt` through a tiny tokenizer adapter (GGUF vocab + hand-written
  Qwen2.5 ChatML template). Equality with the HF tokenizer is unit-tested (template) and checked on
  every raw+masked test prompt (string and token ids) in parity.json `prompt_check`.
- **D-B-5 Backend selection.** `server.app` with only `--config` behaves exactly as before
  (transformers + adapter), so main's `make plugin-test` is unchanged. `--export-config
  configs/export.yaml` selects `serve.backend` (llama_cpp by default); `--backend` overrides.
- **D-B-6 Dependencies as extras, not core.** `llama-cpp-python==0.3.38` in extra `cpu`
  (compiles llama.cpp at install; not needed by `make test`, which uses a fake engine) and
  `sentencepiece==0.2.3` in extra `export` (convert_hf_to_gguf.py imports it for Qwen before
  falling back to the BPE vocab). gguf-py comes from the pinned llama.cpp checkout via PYTHONPATH.
  `make cpu-deps` / `make gguf` install them on demand. llama-cpp-python was built here from the
  sdist with GGML_NATIVE=ON (this CPU); a distributable build would use the generic wheels.
- **D-B-7 Q4_K_M is mostly q5_0 for this model.** Qwen2.5-0.5B has hidden size 896, not a
  multiple of 256, so llama-quantize cannot use k-quants for 144 of 290 tensors and falls back
  (q4_K -> q5_0, q6_K -> q8_0): 6.35 bits/weight, 379 MiB vs 506 MiB for Q8_0. Recorded per file
  in gguf_export.json (`fallback_tensors`, `tensor_types`, `bits_per_weight`).
- **D-B-8 Outputs.** Large files in models/agent-b/<tag>/ (gitignored); Ghidra scratch in
  data/agent-b/ (gitignored); results in results/agent-b/. A different adapter (Agent A) is
  exported with `make gguf GGUF_ADAPTER=/path GGUF_TAG=name`; its results get a `_<name>` suffix.

- **D-B-9 Own detokenize.** llama-cpp-python 0.3.38 `Llama.detokenize` uses a fixed 32-byte
  buffer per token; `llama_token_to_piece` returns a negative size for longer pieces, the
  `assert n <= size` does not catch it, and stale bytes are returned. Qwen has whitespace-run
  tokens longer than 32 bytes, so 11/1630 truncated test prompts were corrupted. `LlamaEngine.detokenize`
  grows the buffer; regression test in tests/test_server.py.
- **D-B-10 Plugin confidence threshold is backend-specific.** At the unchanged threshold -1.0 the
  llama.cpp backend renames far fewer functions on the plugin binary (Q8_0 12/70, Q4_K_M 8/70 vs
  36/70 for the original transformers run) although the quality of all 70 predictions is the same
  (F1 0.141 in all three). Confidences shift because the exported model uses the unquantised base
  instead of the NF4 base the adapter was trained/evaluated on. Not changed here (plugin config is
  not mine): see requested change 3.

## README text to merge

### CPU inference: GGUF + llama.cpp

The fine-tuned model runs on an ordinary CPU through llama.cpp, with no PyTorch or GPU needed.
`make gguf` merges the LoRA adapter into the base model on the CPU (fp32, saved as fp16). It then
converts the merged model to GGUF with llama.cpp's converter and quantises it to Q8_0 and Q4_K_M.
llama.cpp is pinned to tag `b12651`, the same commit that llama-cpp-python 0.3.38 vendors. The
adapter is a config value (`source.adapter` in `configs/export.yaml`), so another adapter can be
exported with `make gguf GGUF_ADAPTER=/path/to/adapter GGUF_TAG=name`.

```
make cpu-deps          # llama-cpp-python 0.3.38 (CPU build) into the venv
make gguf              # -> models/agent-b/mvp/namerec-mvp-{f16,q8_0,q4_k_m}.gguf
make serve-cpu         # same POST /predict {name, confidence} API, llama.cpp backend, 4 threads
make bench-cpu         # CPU speed benchmark -> results/agent-b/cpu_bench.json
make gguf-parity gguf-eval gguf-plugin-test
```

The server keeps both backends. `python -m server.app --config <cfg>` is the original
transformers + LoRA backend, unchanged. `--export-config configs/export.yaml` selects
`serve.backend` (`llama_cpp` by default), and `--backend` overrides it. The llama.cpp backend
builds the same prompt and decodes exactly as `transformers.generate` did: greedy, with the base
model's repetition penalty of 1.05, stopping at `<|im_end|>`. confidence is still the mean
log-probability of the generated name tokens.

Qwen2.5-0.5B's hidden size is 896, which is not a multiple of 256. llama.cpp therefore cannot use
k-quants for half the tensors, so "Q4_K_M" is mostly q5_0 here (6.35 bits per weight), and it is
slower than Q8_0 on this CPU. **Q8_0 is the recommended file**: it is half the size of F16, agrees
with the unquantised model on 94% of names, and is the fastest.

| File | Size (MiB) | Bits/weight | Tensors on fallback type |
|---|---:|---:|---:|
| merged HF checkpoint (fp16 safetensors) | 953.22 | 16 | - |
| F16 GGUF | 948.1 | 16 | - |
| Q8_0 GGUF | 506.47 | 8.5 | 0 / 290 |
| Q4_K_M GGUF | 379.38 | 6.35 | 144 / 290 |

Parity on 50 fixed test functions (CPU; reference = transformers fp32 base + LoRA):

| Model | Same name as reference | Mean abs. confidence diff |
|---|---:|---:|
| merged fp16 (transformers) | 49/50 (98%) | 0.016 |
| F16 GGUF (llama.cpp) | 50/50 (100%) | 0.0011 |
| Q8_0 GGUF | 47/50 (94%) | 0.0532 |
| Q4_K_M GGUF | 23/50 (46%) | 0.252 |

Prompts: 1630/1630 raw+masked test prompts have identical token ids in both backends. The CPU reference itself gives the same name as the original GPU evaluation (4-bit NF4 base) for 24% of these 50 functions: most disagreement with the original run comes from the QLoRA base, not from GGUF.

Full test set (815 functions each), llama.cpp on CPU vs the original transformers + LoRA evaluation (paired bootstrap, 95% CI):

| Model | Set | Exact match | Subtoken F1 [95% CI] | F1 diff vs original [95% CI] |
|---|---|---:|---:|---:|
| original (GPU, NF4 base) | raw | 0.147 | 0.253 [0.228, 0.278] | - |
| Q8_0 | raw | 0.140 | 0.245 [0.220, 0.271] | -0.0074 [-0.019, +0.005] |
| Q4_K_M | raw | 0.139 | 0.252 [0.227, 0.278] | -0.0005 [-0.013, +0.012] |
| original (GPU, NF4 base) | masked | 0.010 | 0.086 [0.073, 0.099] | - |
| Q8_0 | masked | 0.010 | 0.076 [0.064, 0.089] | -0.0096 [-0.020, +0.000] |
| Q4_K_M | masked | 0.013 | 0.083 [0.071, 0.097] | -0.0026 [-0.013, +0.007] |

Preliminary, measured under load (load average 8-10, other agents running) (AMD Ryzen 7 7735HS with Radeon Graphics, 100 fixed test functions, mean prompt 526.7 tokens):

| Quant | Threads | Mean s/function | p95 s/function | Prompt tokens/s |
|---|---:|---:|---:|---:|
| Q8_0 | 4 | 3.54 | 7.88 | 157.4 |
| Q8_0 | 1 | 13.05 | 35.64 | 43.1 |
| Q4_K_M | 4 | 6.23 | 15.68 | 89.1 |
| Q4_K_M | 1 | 12.86 | 28.35 | 41.8 |

Second run, machine otherwise idle (AMD Ryzen 7 7735HS with Radeon Graphics, 100 fixed test functions, mean prompt 526.7 tokens):

| Quant | Threads | Mean s/function | p95 s/function | Prompt tokens/s |
|---|---:|---:|---:|---:|
| Q8_0 | 4 | 2.37 | 5.23 | 229.3 |
| Q8_0 | 1 | 7.10 | 15.66 | 75.9 |
| Q4_K_M | 4 | 2.81 | 6.26 | 192.6 |
| Q4_K_M | 1 | 8.71 | 19.37 | 61.6 |

Headless Ghidra plugin test (clox gcc-O2, stripped, test split; threshold -1.0):

| Backend | Renamed | F1 renamed only | F1 all 70 predictions |
|---|---:|---:|---:|
| transformers + LoRA (original, GPU) | 36/70 | 0.144 | 0.141 |
| llama.cpp Q8_0 (CPU) | 12/70 | 0.172 | 0.141 |
| llama.cpp Q4_K_M (CPU) | 8/70 | 0.279 | 0.141 |

Notes:
- The adapter was trained and evaluated on a 4-bit NF4 base (QLoRA). Exporting merges it into the
  unquantised base, which shifts many individual names (24% agreement with the original GPU run,
  even before GGUF). Quality is unchanged, though: no F1 difference on the full test set is
  significant.
- The plugin's confidence threshold (-1.0) was tuned on the transformers backend. Exported models
  are less confident, so fewer functions clear it (12 or 8 renamed vs 36), while overall
  prediction quality is the same (F1 0.141 on all 70). Re-tune the threshold per backend.
- Benchmark times are model time per function: the full prompt is evaluated from an empty cache,
  then the name is generated greedily. Re-run with `make bench-cpu`.
- llama-cpp-python 0.3.38's `detokenize` corrupts tokens longer than 32 bytes (long whitespace
  runs in indented pseudocode). The backend uses its own detokenizer; there is a regression test.

## Requested changes for integration

1. **README.md**: add the section above (e.g. after the plugin section). In "Not done", remove
   "GGUF export (stretch goal, not attempted)". PROGRESS.md: same for its "Not done" line.
2. **Makefile** (optional): nothing is required. mk/agent-b.mk is included automatically. If
   `make e2e` should also cover CPU serving, append `gguf gguf-parity` after `plugin-test`. Note that
   the Makefile's venv rule runs `pip install -e ".[dev]"`, which does not include the new
   `cpu`/`export` extras; `make cpu-deps` and `make gguf` install those on demand.
3. **configs/*.yaml `plugin.confidence_threshold`** (owner: whoever owns the plugin config): the
   threshold is backend-specific (D-B-10). Either add `plugin.confidence_threshold_llama_cpp`, or
   re-tune it once Agent A's adapter has been exported.
4. **Agent A's adapter**: `make gguf gguf-parity gguf-eval gguf-plugin-test GGUF_ADAPTER=<dir>
   GGUF_TAG=<name>` (results get a `_<name>` suffix). If that adapter is trained with a different
   pipeline config, set `pipeline_config` in configs/export.yaml.
5. **FINAL_REPORT.md / TESTING.md**: cite results/agent-b/*.json for the CPU numbers; TESTING can
   mention the two real-GGUF tests in tests/test_server.py (they skip when no GGUF is present).
6. **Upstream** (optional): report the llama-cpp-python `LlamaModel.detokenize` 32-byte buffer bug.
