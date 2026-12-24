---
license: apache-2.0
base_model: Qwen/Qwen2.5-Coder-0.5B-Instruct
base_model_relation: finetune
pipeline_tag: text-generation
tags:
- reverse-engineering
- decompilation
- ghidra
- binary-analysis
- gguf
- lora
---

# Function names for stripped binaries (0.5B)

Given the Ghidra pseudocode of one function from a stripped binary, plus the imports it calls and the strings it
references, this model proposes a `snake_case` name for the function. It is a LoRA fine-tune of
[Qwen/Qwen2.5-Coder-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct) and runs on a laptop CPU.

**Read this first: most of its score is copying.** It is good at finding a function's name when an assert or log
string still contains it, and usually wrong when nothing in the code gives the name away.

Code, Ghidra plugin and all measurements:
[github.com/Pranav-fscty/stripped-binary-name-recovery](https://github.com/Pranav-fscty/stripped-binary-name-recovery)

| file | what it is |
|---|---|
| `namerec-large_full-q8_0.gguf` | merged model, Q8_0, 506 MiB, for llama.cpp |
| `adapter/` | the LoRA adapter (PEFT), for the base model above |
| `export_config.yaml` | prompt limits, decoding settings and plugin threshold |

## Intended use

Suggesting names in Ghidra while reverse engineering C programs built for x86-64 Linux: triage, malware analysis,
vulnerability research, firmware audits. Treat every name as a suggestion to check. It is not a general code assistant,
and its names are not evidence of what a function does.

In a clone of the GitHub repository:

```bash
make download-model HF_REPO=YOUR_HF_USERNAME/stripped-binary-name-recovery-0.5b   # fetches the GGUF, checks sha256
make serve-cpu                                                                    # http://127.0.0.1:8000
```

Then add `plugin/` to the script directories of Ghidra's Script Manager and run `RenameFunctions.java`. It renames
functions whose confidence reaches the threshold and keeps the old name in a plate comment.

To use the model without the repository, apply the chat template with this system message:

```text
You are a reverse-engineering assistant. You are given the decompiled pseudocode of one function from a
stripped binary. Names like FUN_00101234 are meaningless placeholders. Reply with only a short descriptive
snake_case name that says what the function does. Never answer with a FUN_ placeholder.
```

and this user message (`none` if there are no imports or strings; the prompt limits are in `export_config.yaml`):

```text
Imports called: malloc, strlen
Strings: 'first string', 'second string'
Pseudocode:
<the function's pseudocode>

Function name:
```

Decode greedily with repetition penalty 1.05.

## Results on unseen projects

Each test function is scored twice: **raw**, as Ghidra shows it, and **masked**, with every string that contains a word
of the function's own name replaced by `<masked>`. Masked scores are the fairer measure of reading code. F1 is the
overlap between predicted and true name words, averaged over functions.

| method | raw F1 | masked F1 | raw exact match | masked exact match |
|---|---|---|---|---|
| most frequent name (`main`) | 0.3 [0.1, 0.4] | 0.3 [0.1, 0.4] | 0.1 [0.1, 0.3] | 0.1 [0.1, 0.3] |
| BM25 nearest neighbour | 1.6 [1.2, 2.4] | 1.5 [1.2, 2.1] | 0.2 [0.1, 0.4] | 0.2 [0.0, 0.3] |
| **fine-tuned 0.5B (`large_full`)** | 21.5 [9.8, 33.3] | 5.2 [3.4, 6.9] | 13.5 [4.3, 23.0] | 0.2 [0.0, 0.5] |

Percent, on 9176 functions from 27 projects that were not used for training. Brackets are 95% intervals that resample
whole projects. `large_full` is this model. These scores come from the adapter on the 4-bit base model on a GPU. The
GGUF was compared with it on a smaller test set (815 functions, 4 projects; intervals over functions):

| | raw F1 | masked F1 |
|---|---|---|
| adapter on the 4-bit base, GPU | 27.5 [24.8, 30.1] | 8.8 [7.5, 10.1] |
| Q8_0 GGUF, CPU | 27.5 [24.8, 30.1] | 9.2 [7.8, 10.6] |

On 4 threads of an AMD Ryzen 7 7735HS, the GGUF takes 2.68 s per function on average (95th percentile 5.92 s).

**What the masked score is made of.** 39.6% of the masked F1 comes from the 20 words the model predicts most often,
almost all of it from generic verbs such as `is`, `get` and `init`. It also tends to emit prefixes of its training
projects (`brotli`, `b2`, `lua`) where they are wrong.

## What the confidence threshold means

Confidence is the mean log-probability of the name's tokens. The plugin's default threshold, **-0.778**, is the lowest
at which half of the proposed words were right on validation (with the Q8_0 GGUF). It renamed 11.9% of the validation
functions. The average hides two very different cases:

| renamed at -0.778 | validation precision [95% CI] | small test set precision [95% CI] |
|---|---|---|
| all renamed functions | 50.0% [46.3, 53.7] | 89.5% [85.0, 93.7] |
| name visible in the pseudocode (a lookup) | 95.7% [93.7, 97.5] | 97.8% [95.7, 99.4] |
| name not visible (a prediction) | 16.2% [13.3, 19.5] | 34.8% [18.9, 51.5] |

High confidence mostly means "I found the name in the text". On a binary that does not print its function names, expect
precision near the last row. The threshold applies to this GGUF on llama.cpp; other quantisations or backends need their
own.

## Limitations

- With names masked, exact match on unseen projects is 0.2%.
- C only, x86-64 Linux ELF, gcc and clang at O0 and O2. Not tested on C++, other architectures, O1/O3, obfuscated or
  statically linked code, or other decompilers.
- Results vary a lot between projects, as the wide intervals show.
- A binary's strings can steer the output: the model copies names from text, including misleading text placed there on
  purpose.
- Pseudocode beyond 1024 tokens is cut.

## Training

- **Data:** 44022 functions from 140 open-source C projects under permissive licences or in the public domain, built
  with gcc and clang at O0 and O2, stripped, and decompiled with Ghidra 12.2. Labels come from the unstripped builds.
  Train, validation and test sets are split by project. The projects, commits and licences are listed in
  `configs/projects_large.yaml` in the GitHub repository.
- **Method:** QLoRA on the 4-bit NF4 base model. LoRA rank 16, alpha 32, dropout 0.05, on the attention projections
  (`q_proj`, `k_proj`, `v_proj`, `o_proj`). Effective batch size 8, learning rate 2e-4. The loss covers only the name.
- **Run:** 2 epochs (544 minutes on an RTX 4050 laptop GPU with 6 GB). The adapter from epoch 1 is published, chosen by
  validation masked F1.
- **Export:** the adapter was merged into the unquantised base model, converted with llama.cpp `b12651` and quantised to
  Q8_0.

## Licence

The LoRA adapter and the GGUF are released under Apache-2.0, the licence of the base model
[Qwen/Qwen2.5-Coder-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct) (Copyright 2024 Alibaba Cloud;
see `LICENSE`). Changes from the base model: the weights were fine-tuned as described above, and the GGUF was merged and
quantised. The code in the GitHub repository is MIT.
