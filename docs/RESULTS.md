# Results in detail

Full tables, measurements and reference material behind the [README](../README.md). The interpretability studies
are in [INTERPRETABILITY.md](INTERPRETABILITY.md). File paths in backticks are relative to the repository root.

Predict the original names of functions in **stripped x86-64 Linux ELF binaries (C only)** from Ghidra
pseudocode, with a small fine-tuned code LLM, and take a first look inside the model with a sparse
autoencoder.

> **Status: v1.2, small scale.** Every stage is built, tested and run end to end, on a 30-project corpus and
> on a 200-project one, trained on a 6 GB laptop GPU. The fine-tuned model is exported to GGUF and runs on an
> ordinary CPU through llama.cpp (see [CPU inference](#cpu-inference-gguf--llamacpp)). The numbers show
> that the pipeline works; they are not competitive results. See [Limitations](#limitations-in-full).

- [The problem](#the-problem)
- [Pipeline in detail](#pipeline-in-detail)
- [Metrics](#metrics)
- [Generated tables per config](#generated-tables-per-config)
- [Full local training run (MVP dataset)](#full-local-training-run-mvp-dataset)
- [CPU inference (GGUF + llama.cpp)](#cpu-inference-gguf--llamacpp)
- [Plugin rename threshold (llama.cpp backend)](#plugin-rename-threshold-llamacpp-backend)
- [Large corpus (200 projects)](#large-corpus-200-projects)
- [Best model on the large corpus: `large_full`](#best-model-on-the-large-corpus-large_full)
- [Baselines on unseen projects, and what the masked F1 is made of](#baselines-on-unseen-projects-and-what-the-masked-f1-is-made-of)
- [String dropout: `large_dropout` next to `large_full` on unseen projects](#string-dropout-large_dropout-next-to-large_full-on-unseen-projects)
- [Scaling to 1.5B: `kaggle_1p5b_large` next to `large_full` on unseen projects](#scaling-to-15b-kaggle_1p5b_large-next-to-large_full-on-unseen-projects)
- [How to read these results](#how-to-read-these-results)
- [Limitations in full](#limitations-in-full)
- [Next steps](#next-steps)
- [All make targets](#all-make-targets)
- [Training the 1.5B model on Kaggle (MVP dataset, summary)](#training-the-15b-model-on-kaggle-mvp-dataset-summary)
- [Repository layout](#repository-layout)

## The problem

Released and malicious binaries are usually stripped: the symbol table is gone and a decompiler shows
every function as `FUN_00101234`. A reverse engineer spends much of their time working out what each
function does and giving it a name. A model that proposes plausible names (`parse_header`,
`sha256_update`) speeds up triage, malware analysis, vulnerability research and firmware audits.

The task here: given the decompiled pseudocode of one function from a stripped binary, plus the
imported functions it calls and the string literals it references, predict its original name.

## Pipeline in detail

```mermaid
flowchart TD
    A[Pinned C projects from GitHub<br/>configs/projects.yaml] --> B[Build matrix<br/>gcc, clang x O0, O2]
    B --> C[Unstripped binary<br/>symbol table kept]
    B --> D[Stripped binary<br/>strip --strip-all]
    D --> E[Ghidra headless<br/>pseudocode, imports, strings]
    C --> F[Function names by address<br/>pyelftools, PIE base handled]
    E --> G[Join by address, drop stubs and tiny functions,<br/>normalise names into subtokens]
    F --> G
    G --> H[Dedupe by normalised pseudocode hash,<br/>split BY PROJECT 70/15/15, frozen]
    H --> I[train / val / test raw / test masked]
    I --> J[Baselines: most frequent, BM25, zero-shot]
    I --> K[QLoRA fine-tune<br/>Qwen2.5-Coder-0.5B-Instruct]
    K --> L[Evaluation: exact match, subtoken P/R/F1<br/>per compiler x opt level, raw and masked]
    K --> O[GGUF export<br/>merge LoRA, convert, Q8_0 / Q4_K_M]
    O --> M[FastAPI server on llama.cpp, CPU<br/>+ Ghidra rename script]
    K --> N[TopK sparse autoencoder<br/>on residual-stream activations]
```

Key design points:

- **Inputs only ever come from the stripped binary.** The unstripped copy is used for labels only
  (`decompile.py` refuses any file that does not end in `.stripped`, and `validate_dataset.py` checks
  that no project-defined symbol name appears in any input).
- **Split by project**, so the test set contains only projects the model has never seen.
- **Dedupe across splits**: pseudocode is hashed after replacing `FUN_`/`DAT_`/`LAB_` labels, addresses
  and Ghidra variable names with placeholders. Any hash present in train is removed from val/test.
- **String leakage is measured and controlled.** Some functions contain their own name in a string
  (`"json_parse: unexpected token"`). Everything is reported on the raw test set and on a masked test
  set where such strings are replaced by `<masked>`.

## Metrics

Names are normalised into lowercase subtokens (`cJSON_ParseWithOpts` -> `c json parse with opts`).

- **Exact match (EM)**: predicted subtoken sequence equals the reference sequence.
- **Subtoken precision / recall / F1**, set-based per function:
  `P = |pred ∩ ref| / |pred|`, `R = |pred ∩ ref| / |ref|`, `F1 = 2PR / (P + R)` (0 if the denominator is 0).
  Reported values are the mean over functions (macro average).

## Generated tables per config

The tables between the markers are generated from `results/<config>/*.json` by `make report`, which writes the
same block into FINAL_REPORT.md. `smoke` is the 3-project config used for the reproducibility runs; `mvp` is the
30-project config. The other configs have only the parts whose JSON files exist under `results/<config>/`; their
evaluations are in the hand-written sections below.

<!-- RESULTS:BEGIN (generated by `make report`, do not edit) -->

### Config `mvp`

**Dataset**

| split | projects | functions before dedupe | functions after dedupe | functions with name-token leak in strings | mean leaked-token rate |
|---|---|---|---|---|---|
| train | 22 | 9729 | 8325 | 7.4% | 4.1% |
| val | 4 | 609 | 581 | 17.4% | 11.0% |
| test | 4 | 906 | 815 | 27.0% | 23.3% |

- Ghidra functions seen: 19121; dropped as stubs/thunks: 6667; dropped as too short: 1192; dropped because Ghidra did not name them `FUN_*`: 7.
- Label coverage (kept functions that got a symbol-table name): 99.9%.
- Test projects: clox, genann, hoedown, qrcodegen. Validation projects: linenoise, lzfse, sds, yyjson.
- Masked test set: 220 of 815 test functions had at least one string replaced; leak rate after masking: 0.4%.
- `scripts/validate_dataset.py`: all checks passed (all_records_labelled, hashes_disjoint, inputs_from_stripped_binaries, label_coverage_gt_90pct, manifest_matches, masked_matches_test, projects_disjoint).

**Name recovery on the test split** (percent; P/R/F1 are set-based subtoken scores, macro-averaged)

| method | n | raw EM | raw P | raw R | raw F1 | masked EM | masked P | masked R | masked F1 |
|---|---|---|---|---|---|---|---|---|---|
| most frequent name (`next_token`) | 815 | 0.0 | 0.9 | 0.9 | 0.9 | 0.0 | 0.9 | 0.9 | 0.9 |
| BM25 nearest neighbour | 815 | 2.5 | 5.3 | 5.9 | 5.4 | 1.2 | 3.9 | 4.2 | 3.9 |
| zero-shot Qwen2.5-Coder-0.5B-Instruct (fixed sample) | 300 | 10.0 | 11.4 | 11.5 | 11.5 | 0.0 | 0.0 | 0.0 | 0.0 |
| fine-tuned QLoRA [mvp run (single 6 GB laptop GPU, time-capped)] (full test set) | 815 | 14.7 | 25.6 | 26.0 | 25.3 | 1.0 | 8.6 | 9.3 | 8.6 |

**Subtoken F1 per compiler x optimisation level** (raw / masked)

| method | clang-O0 | clang-O2 | gcc-O0 | gcc-O2 |
|---|---|---|---|---|
| BM25 | 4.6 / 3.4 | 5.8 / 4.2 | 6.2 / 4.4 | 5.4 / 3.7 |
| zero-shot | 10.5 / 0.0 | 13.8 / 0.0 | 15.1 / 0.0 | 5.6 / 0.0 |
| fine-tuned [mvp run (single 6 GB laptop GPU, time-capped)] | 24.6 / 8.7 | 27.6 / 10.9 | 26.0 / 8.0 | 23.3 / 7.5 |

**Exact match per compiler x optimisation level, fine-tuned** (raw / masked)

| clang-O0 | clang-O2 | gcc-O0 | gcc-O2 |
|---|---|---|---|
| 15.7 / 1.1 | 15.4 / 1.6 | 16.0 / 1.1 | 9.8 / 0.0 |

**Training** [mvp run (single 6 GB laptop GPU, time-capped)]: Qwen/Qwen2.5-Coder-0.5B-Instruct, 4-bit nf4, device NVIDIA GeForce RTX 4050 Laptop GPU, 8325 train functions, 1223 of 2082 planned optimiser steps (stopped by time_cap), 30.33 min, loss 6.4369 -> 2.2739 (mean of last 20 steps), validation loss 5.7372.

**Ghidra plugin, headless** [mvp run (single 6 GB laptop GPU, time-capped)] on `clox/clox gcc-O2 (stripped, test split)`: 72 `FUN_*` functions sent to the server, 70 have a ground-truth symbol, 36 renamed at confidence >= -1.0 (rename rate 51.4%). Renamed functions: exact match 0.0%, subtoken F1 14.4%. All predictions regardless of threshold: exact match 0.0%, F1 14.1%. Original names kept in comments: True.

**Sparse autoencoder** [preliminary] on Qwen/Qwen2.5-Coder-0.5B-Instruct + LoRA (mvp run (single 6 GB laptop GPU, time-capped)), block 12 output at the last prompt token (d=896): TopK SAE width 4096, k=32, fitted on 4185 train functions, evaluated on 815 held-out test functions.

| | fraction of variance explained | normalised MSE | mean cosine | L0 |
|---|---|---|---|---|
| fit set | 0.9626 | 0.001044 | 0.9995 | 32.0 |
| held-out | 0.7688 | 0.007849 | 0.996 | 32.0 |

Dead features (never active on the fit set): 38.8%.

Name accuracy on 200 held-out functions when the activation is replaced:

| activation | exact match | subtoken F1 |
|---|---|---|
| original | 4.5 | 15.8 |
| SAE reconstruction | 4.5 | 15.7 |
| mean activation (control) | 3.5 | 15.4 |

Drop from splicing in the SAE: 0.0 points exact match, 0.1 points F1.

Top features (features firing on >= 10 functions, ranked by precision*(1-base_rate) of their best name subtoken (token count >= 5)):

| feature | fires on | best subtoken | precision | recall | base rate | example top functions |
|---|---|---|---|---|---|---|
| 265 | 12 | `md` | 0.8333 | 0.0599 | 0.0334 | `md_enter_leave_span_footnote_ref`, `md_enter_leave_span_footnote_ref`, `md_process_table_cell`, `md_process_footnote_def` |
| 387 | 11 | `lua` | 0.9091 | 0.0158 | 0.1268 | `lua_newuserdatauv`, `lua_pushlstring`, `lua_pushlstring`, `lua_t_call_t_mres` |
| 2162 | 10 | `utf8` | 0.8 | 0.1404 | 0.0114 | `mpack_utf8_check_impl`, `utf8_proc_iterate`, `toml_ucs_to_utf8`, `utf8_proc_iterate` |
| 2904 | 22 | `md` | 0.8182 | 0.1078 | 0.0334 | `md_process_inlines`, `deflate`, `md_process_verbatim_block_contents`, `md_process_verbatim_block_contents` |
| 2919 | 12 | `print` | 0.75 | 0.25 | 0.0072 | `print_string`, `print_value`, `print_qr`, `print_value` |
| 335 | 22 | `md` | 0.7273 | 0.0958 | 0.0334 | `md_process_doc`, `md_process_table_cell`, `md_process_verbatim_block_contents`, `md_process_doc` |
| 2610 | 15 | `lua` | 0.8 | 0.0189 | 0.1268 | `lua_k_semerror`, `lua_k_semerror`, `lua_k_semerror`, `lua_g_opinterror` |
| 4090 | 15 | `lua` | 0.8 | 0.0189 | 0.1268 | `lua_gettable`, `lua_gettable`, `lua_rawget`, `lua_getfield` |
| 4029 | 13 | `write` | 0.6923 | 0.2432 | 0.0074 | `wren_byte_buffer_write`, `wren_byte_buffer_write`, `wren_byte_buffer_fill`, `write_chunk` |
| 2697 | 13 | `lua` | 0.7692 | 0.0158 | 0.1268 | `wren_num_to_string`, `wren_num_to_string`, `lua_k_infix`, `lua_getlocal` |
| 3290 | 37 | `mpack` | 0.7027 | 0.1116 | 0.0466 | `mpack_expect_array_range`, `mpack_expect_map_range`, `mpack_expect_map_range`, `mpack_expect_u32_range` |
| 2818 | 25 | `lua` | 0.76 | 0.03 | 0.1268 | `lua_createtable`, `lua_concat`, `lua_concat`, `lua_createtable` |
| 3700 | 55 | `mp` | 0.6909 | 0.1583 | 0.048 | `s_mp_mul_comba`, `s_mp_mul_high_comba`, `s_mp_sub`, `rax_remove_child` |
| 1413 | 12 | `lua` | 0.75 | 0.0142 | 0.1268 | `lua_o_tostringbuff`, `lua_v_concat`, `lua_h_resize`, `wren_num_to_string` |
| 936 | 12 | `mpack` | 0.6667 | 0.0343 | 0.0466 | `mpack_write_map_notrack`, `mpack_write_array_notrack`, `mpack_start_bin_notrack`, `mpack_write_map_notrack` |
| 3506 | 11 | `error` | 0.6364 | 0.175 | 0.008 | `cp_message`, `cp_message`, `kiss_fftnd_alloc`, `error_at` |
| 3073 | 14 | `mpack` | 0.6429 | 0.0386 | 0.0466 | `mpack_expect_native_u8`, `mpack_expect_native_u16`, `mpack_expect_native_u32`, `propagatemark` |
| 2948 | 13 | `body` | 0.6154 | 0.1404 | 0.0114 | `cp_body_activate_static`, `cp_body_activate_static`, `cp_body_activate_static`, `cp_body_activate_static` |
| 1933 | 14 | `cp` | 0.6429 | 0.0323 | 0.0558 | `cp_space_remove_constraint`, `cp_space_remove_body`, `cp_body_activate_static`, `cp_body_activate_static` |
| 217 | 40 | `get` | 0.625 | 0.1736 | 0.0288 | `cp_segment_shape_get_b`, `cp_circle_shape_get_offset`, `hashmap_test`, `cp_pivot_joint_get_anchor_b` |

Single-feature ablations (share of predictions containing the feature's subtoken):

| feature | subtoken | n | before | after ablation | after control ablation | predictions changed (ablation / control) |
|---|---|---|---|---|---|---|
| 265 | `md` | 12 | 0.8333 | 0.8333 | 0.8333 | 0.0 / 0.0 |
| 387 | `lua` | 11 | 0.8182 | 0.8182 | 0.8182 | 0.0 / 0.0 |
| 2162 | `utf8` | 10 | 0.9 | 0.9 | 0.9 | 0.0 / 0.0 |
| 2904 | `md` | 22 | 0.7727 | 0.7727 | 0.7727 | 0.1364 / 0.0909 |
| 2919 | `print` | 12 | 0.6667 | 0.6667 | 0.6667 | 0.0 / 0.0 |

ablation subtracts the feature's decoder contribution at the last prompt token; control subtracts the strongest other active feature instead. Functions are the feature's top activations and may include train functions.

**Pipeline wall-clock per stage (seconds, last run)**

| baselines | build | corpus | dataset | decompile | eval | interp | plugin_test | train |
|---|---|---|---|---|---|---|---|---|
| 140.6 | 0.0 | 113.7 | 4.9 | 1129.4 | 184.6 | 293.4 | 61.8 | 1847.3 |

### Config `kaggle_1p5b_large`

**Training** [kaggle T4 1.5B, large corpus + string dropout 0.5 (QLoRA, fp16, 1 epoch)]: Qwen/Qwen2.5-Coder-1.5B-Instruct, 4-bit nf4, device Tesla T4, 44022 train functions, 5503 of 5503 planned optimiser steps (stopped by max_steps), 518.97 min, loss 2.9066 -> 1.5805 (mean of last 20 steps), validation loss 4.6767.

**Pipeline wall-clock per stage (seconds, last run)**

| eval | train |
|---|---|
| 7767.9 | 31315.7 |

### Config `kaggle_large_full_t4`

**Name recovery on the test split** (percent; P/R/F1 are set-based subtoken scores, macro-averaged)

| method | n | raw EM | raw P | raw R | raw F1 | masked EM | masked P | masked R | masked F1 |
|---|---|---|---|---|---|---|---|---|---|
| fine-tuned QLoRA [large corpus run (RTX 4050 6 GB, 2 epochs, best epoch by val masked F1)] | 10135 | 12.2 | 20.7 | 19.4 | 19.7 | 0.2 | 5.7 | 4.8 | 5.0 |

**Subtoken F1 per compiler x optimisation level** (raw / masked)

| method | clang-O0 | clang-O2 | gcc-O0 | gcc-O2 |
|---|---|---|---|---|
| fine-tuned [large corpus run (RTX 4050 6 GB, 2 epochs, best epoch by val masked F1)] | 18.4 / 4.8 | 21.5 / 5.7 | 19.3 / 5.0 | 21.6 / 4.8 |

**Exact match per compiler x optimisation level, fine-tuned** (raw / masked)

| clang-O0 | clang-O2 | gcc-O0 | gcc-O2 |
|---|---|---|---|
| 11.3 / 0.1 | 12.3 / 0.0 | 12.5 / 0.4 | 13.3 / 0.1 |

**Pipeline wall-clock per stage (seconds, last run)**

| eval |
|---|
| 3250.9 |

### Config `large_dropout`

**Training** [large corpus + string dropout 0.5 (RTX 4050 6 GB, 1 epoch)]: Qwen/Qwen2.5-Coder-0.5B-Instruct, 4-bit nf4, device NVIDIA GeForce RTX 4050 Laptop GPU, 44022 train functions, 5503 of 5503 planned optimiser steps (stopped by max_steps), 237.43 min, loss 3.1892 -> 2.7088 (mean of last 20 steps), validation loss 4.6457.

**Pipeline wall-clock per stage (seconds, last run)**

| train |
|---|
| 14421.5 |

### Config `large_full`

**Training** [large corpus run (RTX 4050 6 GB, 2 epochs, best epoch by val masked F1)]: Qwen/Qwen2.5-Coder-0.5B-Instruct, 4-bit nf4, device NVIDIA GeForce RTX 4050 Laptop GPU, 44022 train functions, 11006 of 11006 planned optimiser steps (stopped by max_steps), 544.24 min, loss 2.1714 -> 2.0485 (mean of last 20 steps), validation loss 4.7181.

**Pipeline wall-clock per stage (seconds, last run)**

| train |
|---|
| 32878.8 |

### Config `smoke`

**Dataset**

| split | projects | functions before dedupe | functions after dedupe | functions with name-token leak in strings | mean leaked-token rate |
|---|---|---|---|---|---|
| train | 1 | 107 | 102 | 10.8% | 4.7% |
| val | 1 | 277 | 246 | 0.0% | 0.0% |
| test | 1 | 234 | 205 | 0.5% | 0.2% |

- Ghidra functions seen: 1405; dropped as stubs/thunks: 734; dropped as too short: 53; dropped because Ghidra did not name them `FUN_*`: 0.
- Label coverage (kept functions that got a symbol-table name): 100.0%.
- Test projects: parson. Validation projects: cjson.
- Masked test set: 1 of 205 test functions had at least one string replaced; leak rate after masking: 0.0%.
- `scripts/validate_dataset.py`: all checks passed (all_records_labelled, hashes_disjoint, inputs_from_stripped_binaries, label_coverage_gt_90pct, manifest_matches, masked_matches_test, projects_disjoint).

**Name recovery on the test split** (percent; P/R/F1 are set-based subtoken scores, macro-averaged)

| method | n | raw EM | raw P | raw R | raw F1 | masked EM | masked P | masked R | masked F1 |
|---|---|---|---|---|---|---|---|---|---|
| most frequent name (`editor_del_char`) | 205 | 0.0 | 0.3 | 0.2 | 0.3 | 0.0 | 0.3 | 0.2 | 0.3 |
| BM25 nearest neighbour | 205 | 0.0 | 3.0 | 2.3 | 2.6 | 0.0 | 3.0 | 2.3 | 2.6 |
| zero-shot Qwen2.5-Coder-0.5B-Instruct (fixed sample) | 120 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| fine-tuned QLoRA [smoke run] (fixed sample) | 120 | 0.0 | 5.3 | 4.1 | 4.6 | 0.0 | 5.3 | 4.1 | 4.6 |

**Subtoken F1 per compiler x optimisation level** (raw / masked)

| method | clang-O0 | clang-O2 | gcc-O0 | gcc-O2 |
|---|---|---|---|---|
| BM25 | 4.3 / 4.3 | 0.0 / 0.0 | 3.0 / 3.0 | 0.0 / 0.0 |
| zero-shot | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| fine-tuned [smoke run] | 6.3 / 6.3 | 1.7 / 1.7 | 5.1 / 5.1 | 1.2 / 1.2 |

**Exact match per compiler x optimisation level, fine-tuned** (raw / masked)

| clang-O0 | clang-O2 | gcc-O0 | gcc-O2 |
|---|---|---|---|
| 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |

**Training** [smoke run]: Qwen/Qwen2.5-Coder-0.5B-Instruct, 4-bit nf4, device NVIDIA GeForce RTX 4050 Laptop GPU, 102 train functions, 78 of 78 planned optimiser steps (stopped by max_steps), 0.93 min, loss 7.757 -> 1.2645 (mean of last 20 steps), validation loss 6.2003.

**Ghidra plugin, headless** [smoke run] on `parson/parson gcc-O2 (stripped, test split)`: 34 `FUN_*` functions sent to the server, 32 have a ground-truth symbol, 23 renamed at confidence >= -1.0 (rename rate 71.9%). Renamed functions: exact match 0.0%, subtoken F1 2.7%. All predictions regardless of threshold: exact match 0.0%, F1 1.9%. Original names kept in comments: True.

**Sparse autoencoder** [preliminary] on Qwen/Qwen2.5-Coder-0.5B-Instruct + LoRA (smoke run), block 12 output at the last prompt token (d=896): TopK SAE width 512, k=16, fitted on 102 train functions, evaluated on 120 held-out test functions.

| | fraction of variance explained | normalised MSE | mean cosine | L0 |
|---|---|---|---|---|
| fit set | 0.8587 | 0.00079 | 0.9996 | 16.0 |
| held-out | 0.5596 | 0.002798 | 0.9986 | 16.0 |

Dead features (never active on the fit set): 43.8%.

Name accuracy on 60 held-out functions when the activation is replaced:

| activation | exact match | subtoken F1 |
|---|---|---|
| original | 0.0 | 5.3 |
| SAE reconstruction | 0.0 | 5.2 |
| mean activation (control) | 0.0 | 4.7 |

Drop from splicing in the SAE: 0.0 points exact match, 0.1 points F1.

Top features (features firing on >= 5 functions, ranked by precision*(1-base_rate) of their best name subtoken (token count >= 3)):

| feature | fires on | best subtoken | precision | recall | base rate | example top functions |
|---|---|---|---|---|---|---|
| 42 | 6 | `enable` | 0.6667 | 1.0 | 0.018 | `enable_raw_mode`, `enable_raw_mode`, `enable_raw_mode`, `get_window_size` |
| 432 | 9 | `editor` | 1.0 | 0.1098 | 0.3694 | `editor_refresh_screen`, `editor_find`, `editor_save`, `editor_find` |
| 63 | 6 | `editor` | 1.0 | 0.0732 | 0.3694 | `editor_del_row`, `editor_row_del_char`, `editor_del_row`, `editor_row_del_char` |
| 482 | 6 | `editor` | 1.0 | 0.0732 | 0.3694 | `editor_move_cursor`, `editor_insert_newline`, `editor_row_insert_char`, `editor_rows_to_string` |
| 22 | 5 | `editor` | 1.0 | 0.061 | 0.3694 | `editor_save`, `editor_save`, `editor_open`, `editor_save` |
| 27 | 5 | `editor` | 1.0 | 0.061 | 0.3694 | `editor_process_keypress`, `editor_process_keypress`, `editor_process_keypress`, `editor_find` |
| 348 | 5 | `editor` | 1.0 | 0.061 | 0.3694 | `editor_save`, `editor_update_row`, `editor_save`, `editor_update_row` |
| 167 | 5 | `enable` | 0.6 | 0.75 | 0.018 | `enable_raw_mode`, `enable_raw_mode`, `editor_insert_row`, `parse_number_value` |
| 54 | 11 | `editor` | 0.9091 | 0.122 | 0.3694 | `editor_save`, `editor_find`, `editor_refresh_screen`, `editor_save` |
| 82 | 5 | `char` | 0.6 | 0.2143 | 0.0631 | `editor_insert_char`, `editor_insert_char`, `editor_insert_char`, `json_object_get_cell_ix` |

Single-feature ablations (share of predictions containing the feature's subtoken):

| feature | subtoken | n | before | after ablation | after control ablation | predictions changed (ablation / control) |
|---|---|---|---|---|---|---|
| 42 | `enable` | 6 | 0.0 | 0.0 | 0.0 | 0.1667 / 0.1667 |
| 432 | `editor` | 9 | 1.0 | 1.0 | 1.0 | 0.0 / 0.0 |
| 63 | `editor` | 6 | 1.0 | 1.0 | 1.0 | 0.0 / 0.0 |
| 482 | `editor` | 6 | 1.0 | 1.0 | 1.0 | 0.0 / 0.1667 |
| 22 | `editor` | 5 | 1.0 | 1.0 | 1.0 | 0.0 / 0.0 |

ablation subtracts the feature's decoder contribution at the last prompt token; control subtracts the strongest other active feature instead. Functions are the feature's top activations and may include train functions.

**Pipeline wall-clock per stage (seconds, last run)**

| baselines | build | corpus | dataset | decompile | eval | interp | plugin_test | train |
|---|---|---|---|---|---|---|---|---|
| 40.2 | 1.8 | 5.1 | 0.3 | 82.4 | 30.7 | 40.2 | 45.4 | 60.4 |

<!-- RESULTS:END -->

The sections below are written by hand; every number in them is copied from the results file named in
the section.

## Full local training run (MVP dataset)

The 30-minute run above stopped after 1.2 of 2 planned epochs. `configs/mvp_full.yaml` trains the same model
(Qwen2.5-Coder-0.5B-Instruct, 4-bit NF4 QLoRA, attention-only LoRA r=16, bf16) on the same MVP split with no
time cap: 3 epochs, micro-batch 2 x gradient accumulation 4 (effective batch 8, as before), gradient
checkpointing, a checkpoint every 200 steps (re-running `make train` resumes). After every epoch it computes the
validation loss and greedy-decodes the whole validation split, and it keeps the epoch with the best validation
masked subtoken F1: **epoch 2**. Peak GPU memory was 1.82 GB allocated (2.58 GB reserved) on the 6 GB RTX 4050.
Source: `results/agent-a/full_vs_capped.json`.

| run | optimiser steps | epochs | peak VRAM | raw EM | raw F1 | masked EM | masked F1 |
|---|---|---|---|---|---|---|---|
| 30-min capped run | 1223 | 1.18 | 1.95 GB (replayed) | 14.7 [12.4, 17.2] | 25.3 [22.8, 27.8] | 1.0 [0.4, 1.7] | 8.6 [7.3, 9.9] |
| full run, best epoch (2 of 3) | 2082 | 2.0 | 1.82 GB | 15.3 [13.0, 17.8] | 26.2 [23.6, 28.7] | 1.3 [0.6, 2.1] | 8.6 [7.3, 10.0] |

Percent on the 815-function test split (GPU, 4-bit base + LoRA); brackets are 95% percentile-bootstrap
intervals over functions (2000 resamples). Paired difference, full minus capped on the same functions: raw F1
+0.9 [-0.5, +2.3], masked F1 +0.0 [-1.1, +1.2] points. **Training longer did not measurably help.**

| epoch | train loss (epoch mean) | val loss | val raw F1 | val masked F1 |
|---|---|---|---|---|
| 1 | 3.50 | 5.63 | 9.9 | 5.1 |
| 2 (selected) | 2.12 | 6.27 | 11.9 | 6.6 |
| 3 | 1.39 | 6.57 | 11.2 | 5.8 |

Training loss keeps falling while validation loss rises from the first epoch on: the model fits the 22
training projects and transfers little to unseen ones. The bottleneck is data, not training time.

Per compiler x optimisation level, test subtoken F1 [95% CI], full run / capped run:

| | clang-O0 | clang-O2 | gcc-O0 | gcc-O2 |
|---|---|---|---|---|
| raw, full | 24.1 [19.5, 28.7] | 27.2 [20.4, 33.9] | 27.7 [23.3, 32.4] | 26.2 [20.4, 32.3] |
| raw, capped | 24.6 [20.2, 29.1] | 27.6 [20.8, 34.1] | 26.0 [21.6, 30.6] | 23.3 [17.7, 29.0] |
| masked, full | 8.9 [6.7, 11.3] | 9.3 [6.0, 13.0] | 8.1 [6.1, 10.4] | 8.3 [5.3, 11.6] |
| masked, capped | 8.7 [6.5, 11.1] | 10.9 [7.5, 14.7] | 8.0 [5.9, 10.1] | 7.5 [4.9, 10.3] |

The capped run did not log its loss curve or GPU memory. What survives (`results/agent-a/capped_run_summary.json`):
loss 6.44 (step 1) -> 6.02 (20) -> 5.32 (40) -> 2.28 (1220), one validation loss of 5.74 at the end. Its peak
VRAM above comes from replaying its first 40 steps on the same batches plus one micro-batch of the longest
examples (`results/agent-a/capped_vram_replay.json`).

## CPU inference (GGUF + llama.cpp)

The fine-tuned model runs on an ordinary CPU through llama.cpp, without PyTorch or a GPU. `make gguf` merges the
LoRA adapter into the base model on the CPU (fp32, saved as fp16), converts it with llama.cpp's converter and
quantises it to Q8_0 and Q4_K_M. llama.cpp is pinned to tag `b12651`, the commit llama-cpp-python 0.3.38
vendors, so the converter and the runtime are the same llama.cpp. `configs/export.yaml` lists the adapters
(`source.models`); the default is the large-corpus model (`large_full`); `GGUF_TAG=mvp_full` and `GGUF_TAG=mvp` select
the MVP full run and the 30-min run.

```bash
make cpu-deps          # llama-cpp-python 0.3.38 (CPU build) into the venv
make gguf              # -> models/agent-b/large_full/namerec-large_full-{f16,q8_0,q4_k_m}.gguf
make serve-cpu         # same POST /predict -> {name, confidence} API, llama.cpp backend, 4 threads
make bench-cpu         # CPU speed -> results/agent-b/cpu_bench_large_full.json
make gguf-eval gguf-parity gguf-plugin-test   # accuracy of the GGUFs, agreement with transformers, Ghidra test
```

The server keeps both backends: `python -m server.app --config <cfg>` is the original transformers + LoRA
backend; `--export-config configs/export.yaml` selects `serve.backend` (`llama_cpp` by default). The llama.cpp
backend builds the same prompt (all 1630 raw + masked test prompts give identical token ids) and decodes exactly
as `transformers.generate` did: greedy, the base model's repetition penalty 1.05, stop at `<|im_end|>`;
confidence is still the mean log-probability of the generated name tokens.

**Large-corpus model (`large_full`), accuracy and CPU speed.** Same 815 MVP test functions and the same 100 benchmark
functions as the MVP table below, so the rows can be compared; AMD Ryzen 7 7735HS with Radeon Graphics, machine idle: no other jobs running, 1-min load average
0.96-3.54 at the start of each run. Sources: `results/large_full/eval_mvp_test.json`,
`results/agent-b/{gguf_eval,cpu_bench,gguf_export}_large_full.json`.

| model (large corpus, best epoch) | runs on | raw F1 [95% CI] | masked F1 [95% CI] | s / function, 4 threads (mean / p95) | s / function, 1 thread (mean / p95) |
|---|---|---|---|---|---|
| transformers + LoRA, 4-bit base (reference eval) | GPU | 27.5 [24.8, 30.1] | 8.8 [7.5, 10.1] | - | - |
| GGUF Q8_0, llama.cpp (506.47 MiB) | CPU | 27.5 [24.8, 30.1] | 9.2 [7.8, 10.6] | 2.68 / 5.92 | 7.08 / 15.66 |

GGUF minus GPU evaluation, paired, in points: raw F1 -0.1 [-1.2, 1.1], raw exact match -0.1 [-1.1, 0.9];
masked F1 0.4 [-0.7, 1.6], masked exact match 0.7 [0.0, 1.6]. Unlike for the MVP adapter, the export
costs no measurable accuracy (43.8% of raw names are identical). The architecture, quantisation and prompts are the same
as for the MVP file, so the speed differences to it (2.68 vs 2.40 s at 4 threads, 7.08 vs 7.48 s at 1) are most
likely run-to-run variation of the laptop, not a property of the model. Only Q8_0 was exported for this model.

**MVP model (`mvp_full`): accuracy and CPU speed** (test split, 815 functions, percent; speed on 100 fixed test functions, AMD Ryzen 7 7735HS with Radeon Graphics, machine idle: no other jobs running, 1-min load average 1.24-3.54 at the start of each run). Sources: `results/agent-a/eval_full.json`, `results/agent-b/gguf_eval_mvp_full.json`, `results/agent-b/cpu_bench_mvp_full.json`.

| model (full run, best epoch) | runs on | raw F1 [95% CI] | masked F1 [95% CI] | s / function, 4 threads (mean / p95) | s / function, 1 thread (mean / p95) |
|---|---|---|---|---|---|
| transformers + LoRA, 4-bit base (reference eval) | GPU | 26.2 [23.6, 28.7] | 8.6 [7.3, 10.0] | - | - |
| GGUF Q8_0, llama.cpp | CPU | 24.6 [22.2, 27.0] | 7.6 [6.5, 8.9] | 2.40 / 5.39 | 7.48 / 16.46 |
| GGUF Q4_K_M, llama.cpp | CPU | 25.5 [23.0, 28.1] | 8.4 [7.1, 9.8] | 3.44 / 7.86 | 9.86 / 22.79 |

F1 difference of the GGUF vs the GPU evaluation of the same adapter, paired over the same functions, in points: Q8_0 raw -1.6 [-2.9, -0.2] (same name as the GPU eval: 31.8%); Q8_0 masked -1.0 [-2.1, 0.1] (same name as the GPU eval: 18.8%); Q4_K_M raw -0.7 [-2.2, 0.8] (same name as the GPU eval: 31.2%); Q4_K_M masked -0.2 [-1.4, 0.9] (same name as the GPU eval: 19.0%).

Qwen2.5-0.5B's hidden size (896) is not a multiple of 256, so llama.cpp cannot use k-quants for half the
tensors: "Q4_K_M" is mostly q5_0 here (6.35 bits per weight) and is slower than Q8_0 (3.44 vs 2.40 s per
function at 4 threads). On accuracy, Q8_0 is 1.6 raw-F1 points below the GPU evaluation (95% CI excludes 0) and
Q4_K_M 0.7 points (CI includes 0); only about 31% of the names are identical to the GPU evaluation for either
file. For the 30-min adapter, parity showed that most of such changes come from merging the adapter into the
unquantised base rather than from the GGUF quantisation (below); parity was not re-run for this adapter, and the
two quants were not compared with each other directly. **Q8_0 is
the default file** (fastest, 506 MiB); use Q4_K_M if the 0.9-point raw-F1 difference matters more than 43% more
time per function.

Export of the MVP adapter (`results/agent-b/gguf_export_mvp_full.json`):

| File (`mvp_full`) | Size (MiB) | Bits/weight | Tensors on fallback type |
|---|---:|---:|---:|
| merged HF checkpoint (fp16 safetensors) | 953.22 | 16 | - |
| F16 GGUF | 948.1 | 16 | - |
| Q8_0 GGUF | 506.47 | 8.5 | 0 / 290 |
| Q4_K_M GGUF | 379.38 | 6.35 | 144 / 290 |

CPU benchmark (`make bench-cpu`, `results/agent-b/cpu_bench_mvp_full.json`): machine idle: no other jobs running; AMD Ryzen 7 7735HS with Radeon Graphics, 16 logical CPUs; fixed_sample(test.jsonl, 100, seed=1234), mean prompt 526.7 tokens (max 1183); per function the whole prompt is evaluated from an empty cache, then the name is generated greedily, exactly as the server does.

| Quant | Threads | Mean s/function | p50 | p95 | Prompt tokens/s | load avg before |
|---|---:|---:|---:|---:|---:|---:|
| Q8_0 | 4 | 2.40 | 1.78 | 5.39 | 226.6 | 1.43 |
| Q8_0 | 1 | 7.48 | 5.27 | 16.46 | 72.0 | 3.54 |
| Q4_K_M | 4 | 3.44 | 2.44 | 7.86 | 159.0 | 1.24 |
| Q4_K_M | 1 | 9.86 | 6.71 | 22.79 | 54.6 | 3.15 |

The 1-thread runs follow the 4-thread run of the same file, so their higher 1-minute load average (3.2-3.5) is
the benchmark's own previous run decaying, not another job. The JSON also has `gen_tokens_per_s_approx`; it is
not shown because it divides ~3.5 generated tokens by the difference of two separately timed passes, which is
near zero for short names and gives meaningless values (e.g. 423 tokens/s for Q4_K_M, 4 threads).

**30-minute adapter, measured by Agent B before the full run existed** (`results/agent-b/*_mvp.json`).
Parity on 50 fixed test functions, CPU, reference = transformers fp32 base + LoRA: merged fp16 49/50 same names,
F16 GGUF 50/50, Q8_0 47/50, Q4_K_M 23/50. The CPU reference itself agrees with the original GPU evaluation
(4-bit NF4 base) on only 24% of these names: most of the change comes from merging into the unquantised base,
not from GGUF, and it does not change quality:

| Model (30-min adapter) | Set | Exact match | Subtoken F1 [95% CI] | F1 diff vs GPU eval [95% CI] |
|---|---|---:|---:|---:|
| GPU eval (NF4 base) | raw | 0.147 | 0.253 [0.228, 0.278] | - |
| Q8_0, CPU | raw | 0.140 | 0.245 [0.220, 0.271] | -0.0074 [-0.019, +0.005] |
| Q4_K_M, CPU | raw | 0.139 | 0.252 [0.227, 0.278] | -0.0005 [-0.013, +0.012] |
| GPU eval (NF4 base) | masked | 0.010 | 0.086 [0.073, 0.099] | - |
| Q8_0, CPU | masked | 0.010 | 0.076 [0.064, 0.089] | -0.0096 [-0.020, +0.000] |
| Q4_K_M, CPU | masked | 0.013 | 0.083 [0.071, 0.097] | -0.0026 [-0.013, +0.007] |

Headless Ghidra plugin test (clox gcc-O2, 30-min adapter, threshold -1.0): transformers backend renamed 36/70,
llama.cpp Q8_0 12/70, Q4_K_M 8/70, with the same F1 over all 70 predictions (0.141 in all three). The exported
model is less confident, so the threshold is tuned per backend (next section).

llama-cpp-python 0.3.38's `detokenize` corrupts tokens longer than 32 bytes (long whitespace runs in indented
pseudocode); the backend uses its own detokenizer, covered by a regression test.

## Plugin rename threshold (llama.cpp backend)

The plugin renames a function only when the model's confidence (mean token log-probability) reaches a threshold.
`make gguf-threshold GGUF_TAG=large_full` tunes it on the large validation split (5450 functions) with the Q8_0 GGUF. The
rule was fixed before any validation number was seen: the lowest threshold whose renamed functions have a mean subtoken
precision of at least 50%, while still renaming at least 5% of functions. **Chosen: -0.778** (it was -1.0). Precision is the
share of proposed words that are right; coverage is the share of functions renamed. Source:
`results/agent-b/rename_threshold_large_full.json`.

| set, threshold | functions | renamed (coverage) | precision % [95% CI] | exact match % |
|---|---|---|---|---|
| val, -0.778 (chosen) | 5450 | 649 (11.9%) | 50.0 [46.3, 53.7] | 41.0 |
| - full name visible in the pseudocode | 297 | 276 (92.9%) | 95.7 [93.7, 97.5] | 92.8 |
| - name not visible | 5153 | 373 (7.2%) | 16.2 [13.3, 19.5] | 2.7 |
| val, -1.0 (old) | 5450 | 1182 (21.7%) | 33.2 [30.8, 35.7] | 22.9 |
| MVP test, -0.778 | 815 | 168 (20.6%) | 89.5 [85.0, 93.7] | 85.7 |
| - full name visible in the pseudocode | 154 | 146 (94.8%) | 97.8 [95.7, 99.4] | 95.2 |
| - name not visible | 661 | 22 (3.3%) | 34.8 [18.9, 51.5] | 22.7 |
| MVP test, -1.0 (old) | 815 | 195 (23.9%) | 79.8 [74.3, 84.7] | 73.8 |
| MVP test, masked, -0.778 | 815 | 39 (4.8%) | 13.7 [5.1, 23.9] | 7.7 |

**Read the overall precision with care: most of it is copying.** Confident renames are right when the function's own
name is already printed in the pseudocode (an assert or log string), and mostly wrong otherwise. The overall figure
therefore depends on how many names a binary leaks (5.4% of val functions, 18.9% of MVP test functions), which is why
test looks so much better than val. On a binary without such strings, expect precision near the "not visible" rows.

Headless Ghidra plugin test at -0.778 (`results/agent-b/plugin_test_q8_0_{,qrcodegen_}large_full.json`): on
`clox` gcc-O2 it renamed 0 of 70 functions, on `qrcodegen` gcc-O2 21 of 27, of which 76.2% exactly right (precision
83.8%). `qrcodegen` is full of asserts that print function names; `clox` is not.

## Large corpus (200 projects)

`make data-large` builds a 200-project corpus (`configs/large.yaml`, catalog `configs/projects_large.yaml`) under
`data_large/` and `builds_large/`, split by project into `splits/large/split.json`. The four MVP test projects
(clox, genann, hoedown, qrcodegen) are pinned to test, and dedupe never drops a test function in favour of a
train one, so the 815 MVP test functions are preserved unchanged. `make validate-large`: 10/10 checks pass.
Sources: `results/agent-c/{run_summary,dataset_stats,validation,baselines}.json`. The model trained on it is in the next
section.

| | projects | functions | gcc-O0 | gcc-O2 | clang-O0 | clang-O2 |
|---|---|---|---|---|---|---|
| train | 140 | 44022 | 15628 | 7214 | 14535 | 6645 |
| val | 30 | 5450 | 1854 | 969 | 1755 | 872 |
| test | 30 | 10135 | 3540 | 1723 | 3359 | 1513 |

Label coverage 99.8%. Functions with a name leak in their strings: train 17.4%, val 16.0%, test 24.5%, masked
test 0.2%. Catalog: 301 candidates probed, 186 accepted, 200 used (rejections with reasons in
`results/agent-c/catalog_probe.json`). Build failures 0/800, decompile failures 0/800. Decompile took 15,379 s of
active time with 3 workers.

Cheap baselines on the large test set (n = 10135), subtoken F1 [95% CI]: most frequent name (`main`) 0.2
[0.2, 0.3]; BM25 1.6 [1.4, 1.7] (masked 1.5). On the 815 MVP test functions BM25 over the large training set scores
2.3 raw F1, lower than the 5.4 it reaches with the MVP training set.

## Best model on the large corpus: `large_full`

`configs/large_full.yaml` trains with exactly the `mvp_full` settings on the 44022 large training functions, for 2
epochs (11006 optimiser steps, 544 min, peak 1.84 GB VRAM). The loss covers only the target-name tokens
(`tests/test_train_loss.py`). **Epoch 1** was kept, by validation masked F1, but the two epochs are practically tied.
Sources: `results/large_full/train.json`, `results/large_full/large_vs_mvp.json` (`make eval-large`).

| epoch | train loss (epoch mean) | val loss | val raw EM | val raw F1 | val masked EM | val masked F1 |
|---|---|---|---|---|---|---|
| 1 (selected) | 2.99 | 4.72 | 5.2 | 12.4 | 0.02 | 5.6 |
| 2 | 1.87 | 4.96 | 5.4 | 12.4 | 0.06 | 5.6 |

Both models on the same functions, GPU evaluation, percent [95% CI over functions]. The full large test set contains
three projects the MVP model was trained on or selected with (`libtommath`, `monocypher`, `yyjson`); **"unseen" leaves
them out and is the fair comparison**.

| test set | n (projects) | names | large EM | MVP EM | large F1 | MVP F1 |
|---|---|---|---|---|---|---|
| MVP test | 815 (4) | raw | 18.8 [16.2, 21.5] | 15.3 [13.0, 17.8] | 27.5 [24.8, 30.1] | 26.2 [23.6, 28.7] |
| MVP test | 815 (4) | masked | 1.1 [0.5, 1.8] | 1.3 [0.6, 2.1] | 8.8 [7.5, 10.1] | 8.6 [7.3, 10.0] |
| large test, all | 10135 (30) | raw | 12.2 [11.6, 12.9] | 10.0 [9.4, 10.6] | 19.8 [19.1, 20.5] | 21.0 [20.4, 21.7] |
| large test, all | 10135 (30) | masked | 0.2 [0.1, 0.3] | 1.8 [1.6, 2.1] | 5.0 [4.7, 5.3] | 8.4 [8.0, 8.7] |
| large test, unseen | 9176 (27) | raw | 13.5 [12.8, 14.2] | 9.2 [8.6, 9.7] | 21.5 [20.8, 22.2] | 19.1 [18.4, 19.8] |
| large test, unseen | 9176 (27) | masked | 0.2 [0.1, 0.3] | 0.2 [0.1, 0.3] | 5.2 [4.9, 5.5] | 5.2 [4.9, 5.4] |

Paired difference, large minus MVP, in points. The second interval resamples whole projects instead of functions: it
is the one that answers "would this hold on other projects?".

| test set | names | EM diff | 95% CI, functions | 95% CI, projects | F1 diff | 95% CI, functions | 95% CI, projects |
|---|---|---|---|---|---|---|---|
| MVP test | raw | +3.4 | [+1.5, +5.4] | [-1.9, +16.3] | +1.4 | [-0.5, +3.2] | [-4.5, +7.4] |
| MVP test | masked | -0.2 | [-1.2, +0.7] | [-0.9, +1.0] | +0.2 | [-1.3, +1.6] | [-2.6, +2.3] |
| large test, all | raw | +2.3 | [+1.7, +2.9] | [-3.2, +6.4] | -1.2 | [-1.7, -0.7] | [-9.4, +3.5] |
| large test, all | masked | -1.6 | [-1.9, -1.4] | [-5.8, +0.1] | -3.4 | [-3.8, -3.0] | [-10.9, +0.6] |
| large test, unseen | raw | +4.3 | [+3.8, +4.9] | [+1.1, +7.6] | +2.4 | [+1.9, +2.9] | [0.0, +4.7] |
| large test, unseen | masked | 0.0 | [-0.1, +0.1] | [-0.1, +0.1] | 0.0 | [-0.3, +0.3] | [-1.2, +1.0] |

Per compiler x optimisation level, subtoken F1 [95% CI over functions]:

| test set | names | model | clang-O0 | clang-O2 | gcc-O0 | gcc-O2 |
|---|---|---|---|---|---|---|
| MVP test | raw | large | 26.2 [21.6, 30.7] | 25.6 [19.2, 32.1] | 28.9 [24.1, 33.8] | 29.2 [23.0, 35.7] |
| MVP test | raw | MVP | 24.1 [19.5, 28.7] | 27.2 [20.4, 33.9] | 27.7 [23.3, 32.4] | 26.2 [20.4, 32.3] |
| MVP test | masked | large | 9.5 [7.2, 12.2] | 9.4 [6.4, 12.5] | 7.8 [5.5, 10.3] | 8.7 [5.8, 11.9] |
| MVP test | masked | MVP | 8.9 [6.7, 11.3] | 9.3 [6.0, 13.0] | 8.1 [6.1, 10.4] | 8.3 [5.3, 11.6] |
| large test, all | raw | large | 18.7 [17.6, 19.9] | 21.5 [19.8, 23.2] | 19.2 [18.0, 20.4] | 21.8 [20.2, 23.5] |
| large test, all | raw | MVP | 20.2 [19.1, 21.3] | 24.4 [22.7, 26.2] | 19.7 [18.5, 20.7] | 22.5 [20.9, 24.2] |
| large test, all | masked | large | 4.9 [4.5, 5.4] | 5.8 [5.1, 6.4] | 4.8 [4.4, 5.3] | 5.0 [4.4, 5.6] |
| large test, all | masked | MVP | 7.4 [6.8, 8.0] | 10.5 [9.5, 11.6] | 7.9 [7.2, 8.5] | 9.3 [8.3, 10.3] |
| large test, unseen | raw | large | 19.8 [18.7, 21.1] | 24.1 [22.1, 26.1] | 20.7 [19.4, 22.0] | 24.2 [22.3, 26.0] |
| large test, unseen | raw | MVP | 18.7 [17.6, 19.9] | 22.3 [20.5, 24.2] | 17.8 [16.7, 19.0] | 20.0 [18.3, 21.6] |
| large test, unseen | masked | large | 4.9 [4.4, 5.3] | 6.2 [5.4, 6.9] | 5.0 [4.5, 5.5] | 5.2 [4.6, 5.9] |
| large test, unseen | masked | MVP | 4.8 [4.3, 5.2] | 6.5 [5.8, 7.3] | 5.0 [4.5, 5.5] | 5.1 [4.5, 5.8] |

Per compiler x optimisation level, exact match [95% CI over functions]:

| test set | names | model | clang-O0 | clang-O2 | gcc-O0 | gcc-O2 |
|---|---|---|---|---|---|---|
| MVP test | raw | large | 17.1 [12.9, 21.8] | 15.4 [8.9, 22.0] | 21.6 [16.7, 26.4] | 19.6 [13.3, 26.6] |
| MVP test | raw | MVP | 16.1 [11.8, 20.4] | 15.4 [8.9, 22.0] | 16.4 [12.3, 20.8] | 11.9 [7.0, 17.5] |
| MVP test | masked | large | 1.1 [0.0, 2.5] | 0.0 [0.0, 0.0] | 1.9 [0.4, 3.3] | 0.7 [0.0, 2.1] |
| MVP test | masked | MVP | 1.4 [0.4, 2.9] | 1.6 [0.0, 4.1] | 1.1 [0.0, 2.6] | 1.4 [0.0, 3.5] |
| large test, all | raw | large | 11.4 [10.4, 12.5] | 12.3 [10.7, 13.9] | 12.4 [11.3, 13.5] | 13.4 [11.8, 15.0] |
| large test, all | raw | MVP | 10.5 [9.5, 11.6] | 11.2 [9.6, 12.8] | 9.0 [8.0, 9.9] | 10.0 [8.6, 11.5] |
| large test, all | masked | large | 0.1 [0.0, 0.3] | 0.0 [0.0, 0.0] | 0.4 [0.2, 0.6] | 0.1 [0.0, 0.3] |
| large test, all | masked | MVP | 1.5 [1.1, 2.0] | 2.5 [1.7, 3.3] | 1.6 [1.2, 2.0] | 2.3 [1.6, 3.0] |
| large test, unseen | raw | large | 12.4 [11.3, 13.6] | 14.0 [12.2, 15.9] | 13.6 [12.4, 14.9] | 15.1 [13.4, 16.9] |
| large test, unseen | raw | MVP | 9.9 [8.9, 10.9] | 10.0 [8.5, 11.6] | 8.4 [7.4, 9.3] | 8.8 [7.3, 10.2] |
| large test, unseen | masked | large | 0.1 [0.0, 0.3] | 0.0 [0.0, 0.0] | 0.4 [0.2, 0.6] | 0.1 [0.0, 0.3] |
| large test, unseen | masked | MVP | 0.1 [0.0, 0.3] | 0.2 [0.0, 0.4] | 0.3 [0.1, 0.5] | 0.1 [0.0, 0.3] |

- **Raw names improve on unseen projects.** Exact match rises +4.3 points and the gain holds when
  projects are resampled. The F1 gain (+2.4) is borderline: its project interval just includes zero. On the four MVP test
  projects alone, the exact-match gain holds over functions but not over projects.
- **Masked names do not measurably improve** (0.0 F1 [-0.3, +0.3] over functions). With the names hidden from
  the strings, 5.3 times as many training functions made no measurable difference: the raw gain is consistent with better use of the
  names that strings already reveal, not with better reading of code.
- **The MVP model "wins" the full large test set only through projects it was trained on**: on `libtommath` its masked F1
  is 59.6 against 3.4, on `monocypher` 25.6 against 1.8.

## Baselines on unseen projects, and what the masked F1 is made of

Large test set without `libtommath`, `monocypher`, `yyjson` (9176 functions, 27 projects); baselines use the large training
split. Percent; first interval resamples functions, second resamples projects. Source:
`results/large_full/baselines_unseen.json` (`scripts/baselines_unseen.py`).

| names | method | exact match | CI functions | CI projects | F1 | CI functions | CI projects |
|---|---|---|---|---|---|---|---|
| masked | most frequent name (`main`) | 0.1 | [0.1, 0.2] | [0.1, 0.3] | 0.3 | [0.2, 0.3] | [0.1, 0.4] |
| masked | BM25 nearest neighbour | 0.2 | [0.1, 0.2] | [0.0, 0.3] | 1.5 | [1.3, 1.7] | [1.2, 2.1] |
| masked | large model | 0.2 | [0.1, 0.3] | [0.0, 0.5] | 5.2 | [4.9, 5.5] | [3.4, 6.9] |
| raw | most frequent name (`main`) | 0.1 | [0.1, 0.2] | [0.1, 0.3] | 0.3 | [0.2, 0.3] | [0.1, 0.4] |
| raw | BM25 nearest neighbour | 0.2 | [0.1, 0.3] | [0.1, 0.4] | 1.6 | [1.4, 1.8] | [1.2, 2.4] |
| raw | large model | 13.5 | [12.8, 14.2] | [4.3, 23.0] | 21.5 | [20.8, 22.2] | [9.8, 33.3] |

The 20 subtokens the large model predicts most often on masked code (share of functions where it predicts it; functions
where it is right; F1 points it contributes). Per-function F1 splits exactly into one share per correct subtoken
(2 / (|predicted| + |true|)), so the contributions add up to the F1.

| subtoken | predicted in | correct in | F1 points | share of masked F1 |
|---|---|---|---|---|
| `brotli` | 8.6% | 0 | 0.00 | 0.0% |
| `b2` | 8.5% | 0 | 0.00 | 0.0% |
| `get` | 7.4% | 154 | 0.48 | 9.2% |
| `mask` | 6.7% | 14 | 0.05 | 0.9% |
| `compress` | 6.1% | 7 | 0.02 | 0.3% |
| `gravity` | 5.8% | 0 | 0.00 | 0.0% |
| `json` | 5.7% | 7 | 0.02 | 0.3% |
| `block` | 5.7% | 14 | 0.05 | 0.9% |
| `is` | 5.3% | 179 | 0.57 | 11.1% |
| `mdb` | 5.2% | 0 | 0.00 | 0.0% |
| `read` | 4.4% | 62 | 0.24 | 4.7% |
| `lua` | 4.2% | 0 | 0.00 | 0.0% |
| `page` | 4.1% | 17 | 0.05 | 1.0% |
| `jx9` | 4.0% | 0 | 0.00 | 0.0% |
| `bitmap` | 3.7% | 4 | 0.01 | 0.2% |
| `vm` | 3.6% | 0 | 0.00 | 0.0% |
| `fragment` | 3.5% | 0 | 0.00 | 0.0% |
| `parse` | 3.5% | 46 | 0.20 | 3.9% |
| `masked` | 3.5% | 0 | 0.00 | 0.0% |
| `init` | 3.4% | 97 | 0.37 | 7.1% |

**39.6% of the masked F1 (2.05 of 5.17 points) comes from these 20 subtokens**, and 72.2% of
predictions contain at least one of them. Almost all of that share is generic verbs (`is`, `get`, `init`, `read`,
`parse`). 9 of the 20 are never right: `brotli`, `b2`, `gravity`, `mdb`, `lua`, `jx9`, `vm`, `fragment`, `masked`. Most are prefixes of training projects (`brotli`, `b2`,
`gravity`, `mdb`, `lua`, `jx9`) and one is the mask token itself (`masked`). The model beats BM25 on masked code,
but a large part of that margin is common verbs rather than project-specific words.

## String dropout: `large_dropout` next to `large_full` on unseen projects

`configs/large_dropout.yaml` is `large_full` with `string_dropout_p: 0.5`: half of the training functions (22146 of 44022, seeded per function) get the same string masking as the masked test set; val and test are unchanged. One epoch (`large_full`'s adapter is epoch 1 of a 2-epoch schedule; DECISIONS #81). Same unseen subset as above (9176 functions, 27 projects). Percent; first interval resamples functions, second resamples projects. Source: `results/large_dropout/dropout_vs_full.json` (`make eval-dropout`).

| names | model | exact match | CI functions | CI projects | F1 | CI functions | CI projects |
|---|---|---|---|---|---|---|---|
| raw | `large_full` | 13.5 | [12.8, 14.2] | [4.3, 23.0] | 21.5 | [20.8, 22.2] | [9.8, 33.3] |
| raw | `large_dropout` | 12.8 | [12.1, 13.5] | [3.8, 21.9] | 21.1 | [20.4, 21.8] | [10.3, 31.9] |
| masked | `large_full` | 0.2 | [0.1, 0.3] | [0.0, 0.5] | 5.2 | [4.9, 5.5] | [3.4, 6.9] |
| masked | `large_dropout` | 0.3 | [0.2, 0.4] | [0.1, 0.7] | 6.1 | [5.9, 6.5] | [4.5, 8.1] |

Difference `large_dropout` - `large_full` in F1 points, overall and per compiler x optimisation level:

| names | variant | n | `large_full` F1 | `large_dropout` F1 | difference | CI functions | CI projects |
|---|---|---|---|---|---|---|---|
| raw | overall | 9176 | 21.5 | 21.1 | -0.38 | [-0.77, -0.01] | [-1.50, +0.71] |
| raw | clang-O0 | 3095 | 19.8 | 19.4 | -0.41 | [-1.07, +0.22] | [-1.21, +0.53] |
| raw | clang-O2 | 1324 | 24.1 | 23.9 | -0.22 | [-1.33, +0.85] | [-2.54, +2.02] |
| raw | gcc-O0 | 3232 | 20.7 | 20.4 | -0.34 | [-0.97, +0.24] | [-1.45, +0.79] |
| raw | gcc-O2 | 1525 | 24.2 | 23.7 | -0.53 | [-1.51, +0.49] | [-1.81, +0.91] |
| masked | overall | 9176 | 5.2 | 6.1 | +0.98 | [+0.70, +1.25] | [+0.65, +1.41] |
| masked | clang-O0 | 3095 | 4.9 | 5.9 | +0.98 | [+0.55, +1.44] | [+0.45, +1.37] |
| masked | clang-O2 | 1324 | 6.2 | 7.5 | +1.29 | [+0.54, +1.99] | [+0.66, +2.24] |
| masked | gcc-O0 | 3232 | 5.0 | 5.9 | +0.91 | [+0.46, +1.35] | [+0.28, +1.53] |
| masked | gcc-O2 | 1525 | 5.2 | 6.1 | +0.86 | [+0.17, +1.56] | [+0.21, +2.14] |

**Pre-registered rule (DECISIONS #82): not passed.** Masked F1 rose by +0.98 points (project CI [+0.65, +1.41]): the CI excludes 0, but the gain is below the required +2 points. Raw F1 changed by -0.38 points (project CI [-1.50, +0.71]), within the allowed -2. The default model stays `large_full`; `configs/export.yaml` and the plugin are unchanged.

The masked gain appears in all four compiler x optimisation variants (every project CI excludes 0). One visible change is that the model no longer emits the mask token as a name: `large_full` predicts `masked` in 3.49% of masked functions, `large_dropout` in 0.03%. Raw exact match changed by -0.73 points (project CI [-1.38, -0.04]).

## Scaling to 1.5B: `kaggle_1p5b_large` next to `large_full` on unseen projects

`configs/kaggle_1p5b_large.yaml`: Qwen2.5-Coder-1.5B-Instruct, QLoRA r16 on all 7 projections, string dropout 0.5, 1 epoch (5503 steps), trained and evaluated on a free Kaggle T4 (fp16, eval batch 16, repetition penalty 1.1; DECISIONS #85). Run facts: `results/kaggle_1p5b_large/train.json`, `timings.json`, `kaggle_run_info.json`.

**Same hardware.** Both models below were evaluated on a Kaggle T4 (fp16, eval batch 16, same notebook and evaluation code). The 1.5B predictions come from its own run (`results/kaggle_1p5b_large/kaggle_t4/`); the local RTX 4050 could not run that evaluation (DECISIONS #91). `large_full`'s come from an eval-only run of the same epoch-1 adapter (`results/kaggle_large_full_t4/`, 54 min; DECISIONS #93, docs/KAGGLE.md A7). On the full large test set (10135 functions), `large_full` scores the same on the T4 as on the RTX 4050 (bf16, batch 8): raw F1 19.74 vs 19.82, masked F1 5.00 vs 5.01, raw exact match 12.22 vs 12.23, masked exact match 0.19 on both. Individual predictions differ more often than the scores suggest: the two runs give the same name for 86.0% of raw and 83.9% of masked functions.

Same unseen subset as above (9176 functions, 27 projects). Percent; first interval resamples functions, second resamples projects. Source: `results/kaggle_1p5b_large/vs_large_full_t4_both.json` (`make compare-1p5b-t4`).

| names | model | exact match | CI functions | CI projects | F1 | CI functions | CI projects |
|---|---|---|---|---|---|---|---|
| raw | `large_full` (0.5B) | 13.5 | [12.8, 14.2] | [4.3, 23.0] | 21.4 | [20.7, 22.1] | [9.8, 33.2] |
| raw | `kaggle_1p5b_large` | 15.6 | [14.8, 16.3] | [4.1, 27.6] | 23.8 | [23.0, 24.6] | [11.7, 36.2] |
| masked | `large_full` (0.5B) | 0.2 | [0.1, 0.3] | [0.0, 0.5] | 5.2 | [4.9, 5.5] | [3.5, 6.9] |
| masked | `kaggle_1p5b_large` | 0.4 | [0.3, 0.6] | [0.2, 1.0] | 7.9 | [7.5, 8.2] | [6.8, 9.2] |

Difference `kaggle_1p5b_large` - `large_full` in points:

| names | metric | difference | CI functions | CI projects |
|---|---|---|---|---|
| raw | F1 | +2.38 | [+1.96, +2.81] | [-0.35, +3.89] |
| raw | exact match | +2.07 | [+1.61, +2.50] | [-1.19, +4.89] |
| masked | F1 | +2.69 | [+2.35, +3.03] | [+1.65, +3.81] |
| masked | exact match | +0.23 | [+0.11, +0.35] | [+0.10, +0.51] |

Masked F1 per compiler x optimisation level: +2.38 (clang-O0), +3.93 (clang-O2), +2.20 (gcc-O0), +3.24 (gcc-O2); every project CI excludes 0. The 1.5B model never emits the mask token as a name on masked functions; `large_full` does so on 3.42% of them.

**Pre-registered rule (DECISIONS #84): not passed.** Masked F1 rose by +2.69 points, and the project CI excludes 0. But the gain is below the required +3 points. Raw F1 did not drop (+2.38). The rule was first applied with `large_full`'s RTX 4050 predictions (`results/kaggle_1p5b_large/vs_large_full_t4_preview.json`: masked +2.70, raw +2.31). That gave the same outcome, so the hardware difference does not change the decision. The default model stays `large_full`; `configs/export.yaml` and the plugin are unchanged.

**Cost on CPU.** Both models were exported with `make gguf` (llama.cpp b12651, Q8_0). They were benchmarked with `make bench-cpu` on the same 100 raw MVP test functions (`fixed_sample(test.jsonl, 100, seed=1234)`), on an AMD Ryzen 7 7735HS with nothing else running. Sources: `results/agent-b/gguf_export_{large_full,kaggle_1p5b_large}.json`, `results/agent-b/cpu_bench_{large_full,kaggle_1p5b_large}.json`.

| | `large_full` (0.5B) | `kaggle_1p5b_large` (1.5B) | ratio |
|---|---|---|---|
| Q8_0 GGUF size | 506.5 MiB (531,067,872 bytes) | 1570.3 MiB (1,646,572,704 bytes) | 3.10x |
| F16 GGUF size | 948.1 MiB | 2950.4 MiB | 3.11x |
| s/function, 4 threads: mean / p50 / p95 | 2.68 / 1.96 / 5.92 | 8.34 / 6.09 / 18.15 | 3.12x (mean) |
| s/function, 1 thread: mean / p50 / p95 | 7.08 / 5.10 / 15.66 | 23.67 / 17.09 / 49.60 | 3.34x (mean) |
| model load (4 threads) | 0.55 s | 1.44 s | |

The 1.5B Q8_0 is within 3 KB of the size predicted before training (DECISIONS #88). For a 1000-function binary at 4 threads, the measured means come to about 2.3 h with the 1.5B model against about 45 min with the 0.5B one. In return, masked F1 rises by 2.7 points.

## How to read these results

The tables above are the source of truth; this is what they show, without repeating the numbers.

- **Raw scores are inflated by strings.** On the MVP test split a large share of functions reference
  a string containing one of their own name tokens (see the leak column). Almost all exact matches
  on the raw set disappear on the masked set, for every method. The masked columns are the fair
  measure of what was learned from code structure.
- **Zero-shot only works by copying.** The untuned 0.5B model scores on the raw set and drops to zero
  on the masked set: its hits come from names that appear verbatim in strings. Otherwise it mostly
  echoes the `FUN_...` placeholder.
- **Fine-tuning helps, modestly.** The fine-tuned model has the best subtoken F1 on both test sets
  and clearly beats BM25 on the masked set, but its masked exact match is close to zero. The `mvp`
  training line is the 30-minute capped run; training without the cap (3 epochs, best epoch kept) gives
  no significant improvement (see "Full local training run" above).
- **The plugin works mechanically, not yet usefully.** It renames functions in headless Ghidra and
  keeps the originals in comments; names that are not already visible in the pseudocode are mostly wrong.
- **The SAE results are weak evidence.** Reconstruction is good on the fit set and noticeably worse
  on held-out projects. Splicing the reconstruction in barely changes name accuracy, but replacing
  the activation with the *mean* activation barely changes it either, so this test does not
  discriminate: at a single token position the later layers can still read the prompt through
  attention. The single-feature ablations show no effect beyond the control. The feature table is
  therefore correlational only, and most top features track which project a function comes from
  (`md`, `lua`, `mpack`) rather than what it does.
- **The model copies without its copy-detecting features (preliminary).** On `large_full`, a few SAE features
  predict well whether the name is visible in the prompt, but removing them costs only about 2 of 84 F1
  points on those functions. See [Copying features in `large_full`](INTERPRETABILITY.md#copying-features-in-large_full-sae-study-preliminary).

## Limitations in full

- **Scale.** The MVP corpus is 30 small-to-medium C projects. Published work in this area trains on
  thousands of binaries. The test split is a handful of projects, so the scores have high variance
  and depend heavily on which projects landed in test.
- **Small model.** A 0.5B-parameter model. Training for 3 full epochs instead of 30 minutes did not improve test
  F1 significantly. Training on the 200-project corpus improved raw exact match on unseen projects but left masked
  scores unchanged; string dropout during training raised masked F1 on unseen projects by about 1 point, short of the
  2 points set in advance (see "String dropout"). The 1.5B model raised masked F1 by 2.7 points, short of the
  3 points set in advance, with both models evaluated on the same Kaggle T4 (see "Scaling to 1.5B"). The smoke config trains for about a minute and its model numbers
  are labelled `smoke run`; they only demonstrate that the code path works.
- **Sampled evaluation.** The zero-shot model (and, in the smoke config, the fine-tuned model) is scored
  on a fixed random sample of the test set; the `n` column gives the size.
- **Validation loss is much higher than training loss** in every config, and in the full run it rises
  from the first epoch on: the model fits train-project naming conventions that do not transfer to unseen
  projects. The full run keeps the epoch with the best validation masked F1; no other tuning was done.
- **The exported model differs from the evaluated one.** The adapter is trained on a 4-bit base; the GGUF
  merges it into the unquantised base. Individual names change; test F1 changes little.
- **Confident renames are mostly lookups.** At the tuned plugin threshold, names that are not already visible in the
  pseudocode are still mostly wrong (see "Plugin rename threshold").
- **Per-function decompiler timeout** (30 s in `mvp`) can drop very large functions, and under heavy
  load could drop a different set between runs. The smoke config uses 120 s.
- **Narrow setting.** x86-64 Linux ELF, C only, gcc and clang at O0 and O2 (O1/O3 are behind a config
  flag and were not run). No C++, no other architectures, no obfuscation, no static linking, no LTO.
- **Exact names are a harsh target.** Project-specific prefixes (`cJSON_`, `mp_`) cannot be guessed
  for an unseen project, which caps exact match; subtoken F1 is the more informative number.
- **Interpretability is preliminary.** The SAE covers one layer and one token position. Its feature labels are
  correlational, and its ablation covers five features. Activation patching does not touch string positions
  (raw and masked strings differ in length). The first copy-head rule (DECISIONS #94) did not pass because the
  random-head controls varied too much. A second rule, designed after that failure (#96, 50 layer-matched random
  sets), passed. It rests on one set of draws, and its p of 1/51 is the smallest 50 draws can give. See
  [Where copying happens](INTERPRETABILITY.md#where-copying-happens-large_full-preliminary).
- **Validation leaks fewer names than unseen test.** 6.3% of val functions are `name_visible`, against 18.6% of
  unseen-project test functions (`results/large_full/sae_copy.json`). The plugin threshold was tuned on val, so its
  precision depends on how many names a binary prints, and the val figure does not transfer to a binary that
  leaks more or fewer names.
- **GPU reruns are not bit-identical.** Rerunning `large_full` on the same functions with a different batch
  composition reproduces the stored predictions for 90-97% of functions (`clean_matches_stored_eval_predictions` in
  `results/large_full/sae_copy.json`). Every intervention here is therefore paired against a clean rerun in the same
  script. Across GPUs the aggregate scores agree closely: `large_full` on the Kaggle T4 and on the RTX 4050
  is within 0.1 F1 points on the full test set, but 14-16% of its predictions differ (DECISIONS #91).
- **Not done:** cloud-LLM baseline (skipped by choice), O1/O3 builds.

## Next steps

1. String dropout (p = 0.5) gave +1 masked F1 point on unseen projects, below the adoption bar. Untested variants:
   other p values, masking identifiers beyond string literals, or a 2-epoch schedule.
2. Calibrate confidence separately for functions whose name is not visible, or show the two kinds differently in Ghidra.
3. Enable O1/O3 (`build.extra_opt_levels: [O1, O3]`) and report per-level results; add a cloud-LLM reference.
4. Copy mechanism: patch the layer-16 heads one by one, repeat the #96 test with more random sets (so p can go below
   1/51) and a second sample, and fit an SAE at layer 16-20 where the copied name arrives.

## All make targets

Every pipeline target takes `CONFIG=configs/smoke.yaml` (default), `CONFIG=configs/mvp.yaml` or
`CONFIG=configs/mvp_full.yaml` (full training run on the MVP split).

| command | what it does | main outputs |
|---|---|---|
| `make data` | fetch pinned sources, build the matrix, strip, decompile with Ghidra, label, clean, dedupe, split, validate | `data/<cfg>/dataset/*.jsonl`, `results/<cfg>/dataset_stats.json`, `validation.json` |
| `make baselines` | most-frequent name, BM25 nearest neighbour, zero-shot base model | `results/<cfg>/baselines.json` |
| `make train` | QLoRA fine-tune | `models/<cfg>/adapter`, `results/<cfg>/train.json` |
| `make eval` | fine-tuned model on raw and masked test sets | `results/<cfg>/eval.json` |
| `make plugin-test` | start the server, run the Ghidra script headless on a held-out stripped binary, score against its symbols | `results/<cfg>/plugin_test.json` |
| `make interp` | cache activations, train the TopK SAE, splice-in and ablation tests | `results/<cfg>/interp.json` |
| `make sae-copy` | `name_visible` labels, SAE on `large_full`, copy-feature selection, ablation, transfer to `large_dropout` (preliminary) | `results/large_full/sae_copy.json` |
| `make report` | regenerate the marked sections of `README.md`, `docs/RESULTS.md` and `FINAL_REPORT.md` | |
| `make test` | pytest unit tests | |
| `make e2e` | all of the above in order, plus validation and tests | |
| `make eval-full ADAPTER=<dir> TAG=<name> [COMPARE_TO=<pred dir>]` | any adapter on the MVP test sets with 95% bootstrap CIs, overall and per compiler x opt; paired comparison | `results/agent-a/eval_<name>.json` |
| `make full-vs-capped` | best full-run adapter next to the 30-min run | `results/agent-a/full_vs_capped.json` |
| `make cpu-deps gguf` | install llama-cpp-python; merge adapter, convert to GGUF, quantise (Q8_0, Q4_K_M) | `models/agent-b/<tag>/*.gguf`, `results/agent-b/gguf_export_<tag>.json` |
| `make download-model [HF_REPO=<user>/<repo>]` | fetch the published Q8_0 GGUF and check its sha256 (repo id in `configs/export.yaml`, a placeholder until published) | `models/agent-b/large_full/*.gguf` |
| `make serve-cpu` / `make bench-cpu` | llama.cpp server on the CPU / CPU speed benchmark | `results/agent-b/cpu_bench_<tag>.json` |
| `make gguf-eval` / `gguf-parity` / `gguf-plugin-test` | GGUF accuracy on the test sets / agreement with transformers / headless Ghidra test | `results/agent-b/*_<tag>.json` |
| `make data-large` / `validate-large` / `baselines-large` | 200-project corpus, its validation and cheap baselines | `data_large/`, `results/agent-c/` |
| `make package-kaggle` / `kaggle-dryrun` | dataset zip for Kaggle / CPU dry run of the notebook | `data/kaggle_upload/`, `results/agent-d/` |
| `make clean` | remove generated data, builds, models, activations | |

### Using the plugin interactively

```bash
make serve-cpu                                                    # llama.cpp backend on the CPU (GGUF, Q8_0)
.venv/bin/python -m server.app --config configs/mvp.yaml --port 8000   # original transformers + LoRA backend
```

In Ghidra, add `plugin/` to the Script Manager's script directories and run `RenameFunctions.java`.
It sends every `FUN_*` function to `POST /predict` (`{pseudocode, imports, strings}` ->
`{name, confidence}`), renames functions whose confidence (mean token log-probability) is above the
threshold, and stores the original `FUN_*` name in a plate comment. The threshold is the script's second argument; the
default, -0.778, is tuned for the default model on the llama.cpp backend.

## Training the 1.5B model on Kaggle (MVP dataset, summary)

The 1.5B model (Qwen2.5-Coder-1.5B-Instruct, QLoRA) trains on a free Kaggle GPU with
`notebooks/train_kaggle.ipynb` and `configs/kaggle_1p5b.yaml`; step-by-step instructions are in
[KAGGLE.md](KAGGLE.md). In short: `make package-kaggle` writes `data/kaggle_upload/snr-dataset-mvp.zip`
(byte-reproducible, sha256 printed); upload it as a private Kaggle dataset, import the notebook, set
Accelerator = GPU T4 x2 and Internet = on, then Save & Run All. Download `snr_kaggle_1p5b_results.zip`, unzip it
into the repo, and `python -m namerec.cli rescore --config configs/kaggle_1p5b.yaml` re-checks its numbers from
the stored predictions.

- fp16 with loss scaling (the T4 has no native bf16), 4-bit NF4 base, gradient checkpointing, batch 4 x 2.
- A checkpoint every 100 steps and a 540-minute training cap per session (Kaggle stops sessions at 12 h). A run
  that hits the cap continues in a new notebook version that takes the previous version's output as input.
- The notebook verifies the dataset checksums and uses the repo's own training, evaluation and metric code.
- `make kaggle-dryrun` executes the notebook on CPU with the smoke data, including a resume across two sessions
  (`results/agent-d/dryrun.json`: 9/9 checks passed). The real run of this MVP-dataset
  config has not been executed; the large-corpus run has (see "Scaling to 1.5B").

## Repository layout

```
configs/          smoke.yaml, mvp.yaml, mvp_full.yaml, projects.yaml (catalog with pinned commits),
                  export.yaml (GGUF / llama.cpp), large.yaml + projects_large.yaml (200-project corpus),
                  kaggle_1p5b.yaml, kaggle_1p5b_large.yaml, kaggle_smoke.yaml (Kaggle runs and dry run)
src/namerec/      corpus, build, decompile, label, clean, split, baselines, train, evaluate, interp, ...
src/namerec/export/  GGUF export, llama.cpp backend, GGUF eval / parity / plugin test
ghidra_scripts/   ExportFunctions.java (dataset export)
plugin/           RenameFunctions.java (Ghidra script that talks to the server)
server/           FastAPI app (llama.cpp or transformers backend)
scripts/          validate_dataset.py, compare_runs.py, install_ghidra.sh, export_gguf.sh, bench_cpu.py,
                  agent_a_*.py (adapter eval with CIs, run comparison), package_kaggle.py, kaggle_dryrun.py
mk/               make targets added by the parallel agents (included by the Makefile)
notes/            the parallel agents' working notes (decisions and logs folded into DECISIONS/PROGRESS)
docs/             RESULTS.md (this file), INTERPRETABILITY.md (copying studies), KAGGLE.md (1.5B training on Kaggle)
tests/            pytest unit tests
notebooks/        train_kaggle.ipynb
results/          generated JSON (the only source of numbers in the docs)
splits/           frozen project-level splits
samples/          a few pseudocode samples from MIT/BSD-licensed projects
```

Other documents: [FINAL_REPORT.md](../FINAL_REPORT.md) (what was built, what is missing),
[TESTING.md](../TESTING.md) (test and reproducibility log), [DECISIONS.md](../DECISIONS.md),
[PROGRESS.md](../PROGRESS.md).
