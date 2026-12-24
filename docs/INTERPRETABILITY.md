# Interpretability: how the model copies names

Two preliminary studies of `large_full`, the 0.5B model the plugin uses. A short version is in the
[README](../README.md#where-copying-happens-preliminary). The earlier SAE results on the `mvp` and `smoke` models are
in the generated tables of [RESULTS.md](RESULTS.md#generated-tables-per-config), with notes on reading them in
[How to read these results](RESULTS.md#how-to-read-these-results). File paths in backticks are relative to the
repository root.

- [Copying features in `large_full` (SAE study, preliminary)](#copying-features-in-large_full-sae-study-preliminary)
- [Where copying happens (`large_full`, preliminary)](#where-copying-happens-large_full-preliminary)
  - [1. Activation patching](#1-activation-patching)
  - [2. Copy heads](#2-copy-heads)
  - [2b. Second copy-head test (DECISIONS #96, designed after #94's control failed)](#2b-second-copy-head-test-decisions-96-designed-after-94s-control-failed)
  - [Within-layer control (descriptive, no pre-registered rule)](#within-layer-control-descriptive-no-pre-registered-rule)
  - [Two methods agree on layer 16](#two-methods-agree-on-layer-16)
  - [3. SAE reconstruction](#3-sae-reconstruction)

## Copying features in `large_full` (SAE study, preliminary)

**Preliminary.** Source: `results/large_full/sae_copy.json` (`make sae-copy`, `scripts/sae_copy.py`). One layer (block 12 output), one token position (the last prompt token), one SAE.

*Label.* A function is `name_visible` if every normalised subtoken of its name occurs among the subtokens of the words in its raw pseudocode or strings. Per-function labels: `results/large_full/sae_copy/name_visible.jsonl`. 18.6% of the 9176 unseen-project test functions are visible (val: 6.3%). After string masking only 0.23% of them still are, so the name mostly comes from strings.

*SAE.* The old SAE was fitted on the MVP model, so a new TopK SAE (width 4096, k 32, 40 epochs) was fitted on `large_full` activations. The fit set is 16000 train functions, half of them string-masked with the training dropout draw, so the dictionary covers both kinds of input. Fraction of variance explained: 0.91 on the fit set, 0.82 on unseen test (raw and masked).

*Features most predictive of `name_visible`.* Selected on val (raw prompts) by the MCC of "feature fires" among the 977 features that fire on at least 20 val functions, then scored on unseen test:

| feature | val precision | val recall | val MCC | test precision | test recall | test MCC | test AUROC |
|---|---|---|---|---|---|---|---|
| 247 | 66.7 | 84.5 | 0.73 | 81.4 | 92.0 | 0.83 | 0.95 |
| 144 | 69.3 | 66.7 | 0.66 | 78.3 | 74.7 | 0.71 | 0.86 |
| 1281 | 81.7 | 53.5 | 0.64 | 90.6 | 37.5 | 0.53 | 0.68 |
| 3744 | 91.9 | 33.3 | 0.54 | 79.3 | 11.9 | 0.26 | 0.56 |
| 2146 | 97.8 | 26.0 | 0.49 | 95.8 | 13.5 | 0.33 | 0.57 |

The top test examples of every feature are functions whose name prefix is spelled out in the code (`qrcodegen_*`, `mi_*`, `vec_*`, `hoedown_*`). The top 20 are in the JSON.

*Ablation.* At inference, the decoder contributions of the 5 features were subtracted from the block 12 output; the SAE error term was kept. There were two modes: at the last prompt token only, or at every generated token as well. The control is 5 random alive features with matching val firing counts (3816, 2153, 493, 9, 728). The sample is 1000 visible plus 1000 not-visible unseen test functions, run raw and masked; masked functions are grouped by their raw label. F1 is in percent; the differences are in points, paired against the clean run on the same functions, with function / project CIs.

| names | group | clean F1 | top 5, prompt | control 5, prompt | top 5, every step | control 5, every step |
|---|---|---|---|---|---|---|
| raw | visible | 83.6 | -1.46 [-2.13, -0.84] / [-1.84, -0.21] | -0.08 [-0.26, +0.02] / [-0.11, 0.00] | -2.15 [-2.94, -1.42] / [-2.51, -0.44] | -0.03 [-0.23, +0.14] / [-0.11, +0.41] |
| raw | not visible | 7.6 | -0.12 [-0.27, 0.00] / [-0.23, 0.00] | -0.06 [-0.24, 0.00] / [-0.25, 0.00] | -0.17 [-0.42, +0.07] / [-0.32, +0.01] | -0.02 [-0.18, +0.12] / [-0.24, +0.10] |
| masked | visible | 4.2 | -0.17 [-0.36, 0.00] / [-0.27, +0.33] | +0.01 [0.00, +0.02] / [0.00, +0.01] | +0.10 [-0.16, +0.39] / [-0.09, +1.11] | +0.01 [0.00, +0.02] / [0.00, +0.01] |
| masked | not visible | 5.7 | -0.00 [-0.01, 0.00] / [-0.01, 0.00] | -0.06 [-0.24, 0.00] / [-0.25, 0.00] | -0.05 [-0.22, +0.11] / [-0.21, +0.10] | -0.10 [-0.28, 0.00] / [-0.42, 0.00] |

Removing the top 5 lowers raw F1 on visible functions by 1.5 points (2.1 points when also applied during generation), and both project CIs exclude 0. The control changes nothing measurable. It is a small effect next to a clean F1 of 83.6: these features detect that the name is visible, but the model still copies without them, at least at this layer and position. On not-visible and masked functions, both sets change F1 by at most 0.2 points, with CIs that reach 0. The clean runs reproduce the stored `large_full` predictions for 90-97% of functions (batch composition differs); every difference above is paired against the clean run of the same script.

*`large_dropout`.* Its activations were encoded with the `large_full` SAE and normalisation (same base model and layer, different LoRA). Unseen test, raw prompts, % of functions on which the feature fires:

| feature | `large_full` visible | `large_full` not visible | `large_dropout` visible | `large_dropout` not visible | MCC `large_full` -> `large_dropout` |
|---|---|---|---|---|---|
| 247 | 92.0 | 4.8 | 90.6 | 13.5 | 0.83 -> 0.67 |
| 144 | 74.7 | 4.7 | 9.6 | 0.7 | 0.71 -> 0.23 |
| 1281 | 37.5 | 0.9 | 2.2 | 0.0 | 0.53 -> 0.13 |
| 3744 | 11.9 | 0.7 | 0.4 | 0.0 | 0.26 -> 0.04 |
| 2146 | 13.5 | 0.1 | 0.0 | 0.0 | 0.33 -> 0.00 |

Feature 247 stays active on `large_dropout` at nearly the same rate on visible functions, with a similar mean activation (1.06 vs 1.10), but also fires on more not-visible ones. The other four are almost silent. This should not be read as "dropout removed the copy features": the dictionary transfers badly (fraction of variance explained -0.02 raw / -0.07 masked, against 0.82 on `large_full`; mean cosine 0.976), and 3 of the 5 control features go silent too (2153: 3.9% -> 0.02%, 9: 2.3% -> 0%, 728: 1.7% -> 0.04%). A fair comparison needs an SAE fitted on `large_dropout` or on both models.

## Where copying happens (`large_full`, preliminary)

**Preliminary.** Source: `results/large_full/copy_mechanism/{locate,heads,ablation,control50,sae_splice}.json` (`make copy-mech`, `scripts/copy_mech.py`; hooks in `src/namerec/copymech.py`, unit-tested in `tests/test_copy_mech.py`). Unseen-project functions of the large test set, `name_visible` labels from the SAE study above. The gold name is teacher-forced after the prompt, so token positions line up between runs. "Gold-name log-prob" is the sum of the log-probs of its tokens. Every result is paired against a clean rerun in the same script. CIs are 95%; the second interval resamples whole projects.

### 1. Activation patching

The sample is 300 `name_visible` functions from 15 projects (367 screened). In each, the raw prompt predicts the gold first token and the masked prompt does not. The masked prompt is rerun with raw-run activations patched in at the last prompt token and the gold-name positions, aligned from the end. **String positions are not patched:** masked strings have a different length than the raw ones, so they have no position-by-position counterpart. One component of one layer is patched at a time. recovery = (patched - masked) / (raw - masked) in gold-name log-prob, averaged per function. The raw-minus-masked gap averages 33.3 nats. Mean recovery per layer [project CI]:

| layer | attention output | MLP output | residual stream |
|---|---|---|---|
| 0-15 | -0.03 to 0.06 | -0.02 to 0.01 | -0.02 to 0.06 |
| 16 | **0.48** [0.42, 0.52] | 0.04 [0.03, 0.05] | 0.66 [0.56, 0.72] |
| 17 | 0.02 [0.01, 0.02] | 0.03 [0.02, 0.05] | 0.67 [0.56, 0.73] |
| 18 | -0.01 [-0.02, 0.02] | 0.06 [0.02, 0.07] | 0.70 [0.58, 0.75] |
| 19 | -0.02 [-0.03, -0.01] | 0.14 [0.10, 0.16] | 0.75 [0.62, 0.80] |
| 20 | 0.29 [0.27, 0.35] | 0.18 [0.16, 0.20] | 0.90 [0.85, 0.93] |
| 21 | 0.34 [0.32, 0.37] | 0.05 [-0.08, 0.08] | 0.96 [0.94, 0.98] |
| 22 | 0.28 [0.23, 0.30] | 0.19 [0.08, 0.22] | 0.995 [0.989, 0.999] |
| 23 | 0.08 [0.05, 0.13] | -0.27 [-0.45, -0.22] | 1.00 [1.00, 1.00] |

Up to layer 15, the name information is not yet at the patched positions: patching the residual stream there recovers almost nothing. Then it arrives in one step. The attention output of layer 16 alone recovers about half of the log-prob gap, and the residual stream after layer 16 about two thirds. Attention in layers 20-22 adds the rest. The MLPs contribute less, and the last MLP works against the copied name.

### 2. Copy heads

Each of the 336 heads was scored on 500 other `name_visible` functions (none in the evaluation sample). The score is its attention from the positions that predict a gold token to user-message tokens whose text equals one of the gold name's token texts. A function has a median of 16 such tokens. The 5 top heads are all in layer 16: (16, 7) 0.78, (16, 3) 0.77, (16, 0) 0.71, (16, 12) 0.70, (16, 2) 0.70. The median head scores 0.07. The rest of the top 10 are (13, 13), (9, 13), (17, 8), (15, 13) and (3, 0). Heads were mean-ablated: each head's output was replaced by its mean over 300 val functions, at every position and generated token. The evaluation sample is the SAE study's 1000 + 1000. Raw F1 in percent, differences in points:

| group | heads ablated | F1 [project CI] | F1 difference [function CI] / [project CI] | gold-name log-prob difference [project CI] |
|---|---|---|---|---|
| name visible | none (clean) | 83.6 [80.8, 93.9] | | |
| name visible | top 3 | 81.7 | -1.93 [-3.31, -0.55] / [-5.33, -1.09] | -0.16 [-0.28, -0.13] |
| name visible | top 5 | 72.7 | -10.92 [-12.92, -8.97] / [-24.47, -8.18] | -1.01 [-1.56, -0.58] |
| name visible | top 10 | 48.7 | **-34.95** [-37.32, -32.53] / [-39.28, -18.49] | -3.66 [-4.22, -1.67] |
| name visible | 5 random draws of 10 | | -4.23, -2.11, -1.39, +1.06, +3.33 | -0.23 to +0.21 |
| not visible | none (clean) | 7.6 [4.4, 10.2] | | |
| not visible | top 10 | 7.0 | -0.54 [-1.29, +0.22] / [-1.66, +0.43] | +0.12 [-0.13, +0.35] |
| not visible | 5 random draws of 10 | | -1.79 to -0.43 | -0.43 to +1.23 |

Random draws of 3 and 5 heads changed F1 on visible names by -1.52 to +2.11 and -2.68 to +1.77 points.

**Pre-registered rule (DECISIONS #94): not passed.** Ablating the top 10 heads lowers F1 on visible names by 34.95 points (project CI excludes 0), and the not-visible group changes by -0.54. Both conditions are met. But the random control is not: 3 of the 5 random 10-head draws move F1 on visible names by more than 2 points (-4.23, -2.11, +3.33). So, by the rule set in advance, "copy heads found" is not claimed. The top-10 effect is about 8 times the largest random effect, and it is specific to visible names. The failing condition is the spread of the control itself: mean-ablating any 10 heads changes 18-25% of the predictions on visible names.

### 2b. Second copy-head test (DECISIONS #96, designed after #94's control failed)

Source: `results/large_full/copy_mechanism/control50.json` (`make copy-mech STEP=control`). #94's result above stands. This is a separate test: its rule was written after #94's control failed and before the test was run. It uses the same top-10 heads, head means, 1000 + 1000 sample and metric. The control is 50 distinct random 10-head sets matched by layer. Each top-10 head is replaced by a random head of the same layer that is not in the top 10. So every set has 5 layer-16 heads and one head each from layers 3, 9, 13, 15 and 17, and all 50 sets were fully matched. A second, within-layer control compares the top 5 heads (all in layer 16) with 50 random 5-head sets drawn from the other 9 heads of layer 16. The new clean rerun and the top-10 and top-5 ablations reproduce the values in the table above exactly. drop = clean minus ablated raw F1, in points (a negative drop means F1 went up):

| ablated | group | drop | random sets: median [5th, 95th percentile] | random sets: min to max | gold-name log-prob difference (random median) |
|---|---|---|---|---|---|
| top 10 vs 50 layer-matched 10-head sets | name visible | **34.95** | 4.40 [0.10, 10.29] | -0.66 to 11.58 | -3.66 (-0.29) |
| top 10 vs 50 layer-matched 10-head sets | not visible | 0.54 | 0.68 [0.18, 1.35] | -0.05 to 1.80 | +0.12 (+0.12) |
| top 5 vs 50 sets of 5 other layer-16 heads | name visible | **10.92** | 2.97 [0.18, 5.65] | -0.37 to 6.20 | -1.01 (-0.20) |
| top 5 vs 50 sets of 5 other layer-16 heads | not visible | -0.04 | 0.62 [0.22, 0.96] | 0.04 to 1.11 | +0.14 (+0.18) |

**Pre-registered rule (DECISIONS #96): passed.** All three conditions hold:
- The top-10 drop on visible names (34.95) is larger than all 50 random drops. The largest random drop is 11.58, so the empirical p is 1/51 = 0.0196, below the required 0.02.
- The top-10 drop is 7.95 times the median random drop (4.40). The rule required at least 5 times.
- The top-10 change on not-visible names (-0.54 F1) lies within the random sets' 5th-95th percentile (-1.35 to -0.18).

By this second rule, the top 10 heads count as confirmed copy heads. The result is still preliminary: one model, one set of random draws, and point estimates on one sample. Also, 1/51 is the smallest p that 50 draws can give, so the test shows the top-10 effect is beyond every draw but not how far into the tail it lies.

### Within-layer control (descriptive, no pre-registered rule)

Every layer-matched set contains 5 layer-16 heads, so the test above partly compares layer 16 with itself. Comparing only within layer 16 isolates the top heads. The top 5 still lower F1 on visible names more than every random layer-16 set: 10.92 points against at most 6.20 (p = 1/51). But that is only 3.7 times the median random drop (2.97), below the 5x used in #96. The other layer-16 heads are not inert: 5 of them cost a median 2.97 points, more than #94's random 10-head draws from outside the top 10 (median drop 1.39). The top 5 leave not-visible names unchanged (-0.04), while random layer-16 sets lower F1 on them by 0.22-0.96 points (5th-95th percentile). So the top-5 effect is specific to visible names, and the effect of the other layer-16 heads is less so.

### Two methods agree on layer 16

Patching (part 1) uses no head-level information: the attention output of layer 16 alone recovers 0.48 of the log-prob gap, the largest attention-output recovery of any layer. Head ranking (part 2) uses only attention weights: all 5 top heads are in layer 16. The two used different methods on different samples, although the samples overlap: 92 of the 300 patching functions are also among the 500 ranking functions. The ablations add that the top layer-16 heads matter more than the other heads of the same layer.

### 3. SAE reconstruction

The SAE study's layer-12 SAE (width 4096, k 32) is tested in the model itself. Its reconstruction replaces the block-12 output at the last prompt token, in the prompt pass, and the SAE error term is dropped. Same 1000 + 1000 sample, paired against a clean rerun:

| names | group | clean F1 | F1 with the SAE reconstruction | difference [function CI] / [project CI] | predictions changed |
|---|---|---|---|---|---|
| raw | name visible | 83.6 | 82.8 | -0.85 [-1.53, -0.21] / [-1.15, +0.39] | 5.3% |
| raw | not visible | 7.6 | 7.2 | -0.39 [-0.76, -0.05] / [-0.90, +0.05] | 11.7% |
| masked | name visible | 4.2 | 4.0 | -0.18 [-0.44, +0.06] / [-0.30, +0.22] | 13.3% |
| masked | not visible | 5.7 | 5.6 | -0.18 [-0.51, +0.12] / [-0.53, +0.12] | 12.9% |

The reconstruction costs at most 0.85 F1 points, and every project CI includes 0. So the SAE ablation results above are measured on a model that still works normally with the SAE in place. Layer 12 at the last prompt token also comes before the layer-16 step found by patching. That fits the small effect of the SAE feature ablation (-1.5 points): at that point the copied name has not yet reached the position that was ablated.
