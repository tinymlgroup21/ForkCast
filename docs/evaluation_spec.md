# ForkCast evaluation spec

| Item | Value |
|---|---|
| Status | Draft 1, 26 November 2026 |
| Scope | Benchmark methods, shared data loading, splits, metrics and tables. The ForkCast model appears only as a prediction file interface |
| Dataset | `data/forkcast_db`, label version v2 only |
| Registry revision | `splits/units.jsonl` SHA256 `7f9eee2e…13479c`, `splits/nodes.jsonl` SHA256 `595702d8…5082d0`. These are the hashes of the entry of 23 November 2026 (test_F) in `splits/CHANGES.md` |
| Environment | Conda environment `forkworld`, Python 3.11. Every package is installed there and nowhere else |
| Audience | A coding model that builds the evaluation code from this document alone |

Every number in this document was recomputed from the files on 26 November 2026. The procedure is in Appendix A.

## 0. Verification of the brief and open questions

This section uses the terms of section 1.4, the numbered loader rules of section 2.3 and the metric names of section 8. Read those three sections first.

### 0.1 Mismatches between the brief and the data

The brief that preceded this spec listed expected counts. All of them reproduce, with the following clarifications. None changes a design decision. Effects and errors are in nats per token.

| Quantity in the brief | Brief | Data | Explanation |
|---|---|---|---|
| Continue-training nodes | 130, all with children | 111 original folders and 19 replicate folders, 130 in all. Every original has at least one child | 130 equals the 111 originals plus the 19 replicate folders |
| Labelled train and val units that pass through a continue-training node | 376 | 376 when the endpoint itself counts, 265 when it does not | Continue training is always the first action. 111 units end at the continue-training node, 265 continue past it |
| Program-mean MAE on held-out seed 6 | 0.262 | 0.262 pooled over units, 0.259 per parent then averaged | 0.262 equals the pooled mean over all 720 seed-6 units including cpt. The per-parent value on the same 720 units is 0.259 and is a regression test (Appendix A.3). The main table scores the 672 main units of section 4.3 and shows 0.261 (541 covered) |
| Lookup MAE on held-out seed 6 | 0.067, 55 percent coverage | 0.067 pooled, 0.065 per parent, coverage 396 of 720 units (55 percent) | 0.067 equals the pooled mean over all 720 seed-6 units. Per parent on the same 720 units the value is 0.065 with 396 covered. On the 672 main units the table shows 0.065 with 358 of 672 covered (53 percent) |
| Parent-copy MAE on held-out seed 6 | 0.398 | 0.398 both ways | Equal because every seed-6 parent has 40 units |
| Mean absolute replicate difference | 0.012 | 0.0122 over all 1,120 replicate pairs. 0.0123 over the 1,095 pairs whose twin is not sealed | The spec's noise floor uses the 1,095 pairs (rule 4 and section 5.1) |
| Train and val units without labels | about 1,480 | 1,477 | All 1,477 contain a magnitude-pruning step. Magnitude pruning was registered on 23 November for label version v3 and has no v2 labels. Every unit without a magnitude step on the 111 training parents is labelled |

Every other count in the brief reproduces exactly. The counts are listed in Appendix A.1 to A.3.

### 0.2 Facts the brief did not state

| Fact | Consequence for the spec |
|---|---|
| The registry (`units.jsonl`) is at its v3-era state: 330 parents, 25,865 units, 35,565 nodes, eight splits (`train`, `val`, `test_A` to `test_F`). Only 165 parents have v2 folders | The loader restricts the unit table to parents with a v2 folder and records the registry revision |
| 195 labelled train or val units pass through one of the 106 sealed nodes (all are `test_A` endpoints) without ending there | For these units the `last_step_measured` mode is unavailable (rule 4). Rollout from the root is unaffected |
| 1,731 node folders are internal nodes that are not the endpoint of any registered unit. They carry NLL and state but no downstream accuracy | They are transition rows, never scored units |
| `downstream` is present on every root, on every registered unit endpoint and on the replicate folders of those endpoints (165 roots, 4,422 endpoints, 802 replicates, 5,389 folders). It is absent on the 1,731 internal nodes | The downstream fields have an availability flag like every other field |
| The `nll_rows_*.npy` files are aligned across the nodes of one parent (same documents, same order). The paired standard error of an effect on `heldout_c4` has median 0.003 nats per token (mean 0.013, and 0.001 for effects below 0.05). The unpaired standard error has median 0.038 | The unit table stores a paired standard error for every effect |
| 12 anchor programs appear on all 111 training parents (1,332 units) | The lookup method covers at least the anchors on every parent |
| Node ids and unit ids are unique across the whole registry | `unit_id` is the 16-character node id of the endpoint |
| `node.json` on training nodes records `eta0` and `eta0_source`. Pythia and SmolLM2 are `published`, Qwen3-0.6B is `assumed: Pythia size-LR relation` | The feature `eta0` carries a source flag |
| `pythia-410m-seed1@step143000` has 232 registered train and val units (171 labelled) and 235 replicate folders. Every other Pythia parent has 40 to 55 registered train and val units. The other 17 Pythia seed-1 parents have 42 to 54 replicate folders, and SmolLM2-135M has 49. Qwen3-0.6B and SmolLM2-360M also have about 230 units | Per-parent averaging (rule 6) keeps this parent from dominating. The noise floor is also averaged per parent first |
| Root NLL differs across seeds for the 410M parents at late stages. `pythia-410m-seed4@step143000` has a C4 NLL of 3.494 nats per token, and `pythia-410m-seed3` has 3.222, 3.156 and 3.132 at steps 100k, 120k and 143k, against 2.998 to 3.027 for the other seeds at those stages | Effects are always computed against the unit's own root, never a per-stage mean |
| Training nodes record `final_loss`, the training loss at the last step | Stored in the transition table as within-tree history. Not a feature by default |
| 6-bit quantization exists only for GPTQ. RTN has 4 and 8 bit | Candidate sets with `final_bits` 6 contain GPTQ units only |
| 16 visible registered nodes on v2 parents have no folder, and at least one unit through each of them has no magnitude step. Every other visible node without a folder lies only on magnitude-pruning units | Logged by the loader, not an error |
| The protocol's auxiliary split files `splits/dev.json`, `splits/strata.jsonl`, `splits/SHA256.aux` and `splits/exposed.jsonl` (`CHANGES.md` entries #22, #36, #40) are not in the visible copy | The code defines its own splits (section 4) and its own seen and new stratum (`program_seen_any`, section 3.1). None of the four files is read |
| Root C4 NLL separates stages 4k and 16k from every other stage within a size with no overlap across seeds 1 to 6. Stages 64k, 100k, 120k and 143k overlap at 70M and 160M | The Markov tests report per-stage strata and the recoverability of history from state (section 9.4) |

### 0.3 Open questions

Each question names the default the spec uses until the question is answered.

| Number | Question | Default in this spec |
|---|---|---|
| Q1 | Held-out stage: are steps 100k and 120k in training? The project plan was written when only four stages existed | Default follows the project plan: train on steps 4k, 16k and 64k. The variant with 100k and 120k in training is run and reported as a second row (section 4.3) |
| Q2 | Which labelled units are training targets inside a tree when a node is passed through by both training-side and score-side units | A node is a training target if at least one training-side unit passes through it and it is not the endpoint of a score-side unit (section 4.1) |
| Q3 | Minimum candidate set size for ranking metrics | 3 (section 8.3). Sets of size 2 are reported in a separate row |
| Q4 | Tie threshold for ranking metrics: one global noise floor or one per size and stage stratum | Per stratum for Pythia, the SmolLM2-135M value for SmolLM2-360M and Qwen3-0.6B (section 5.6) |
| Q5 | Continue-training units: include or exclude by default | Included in the unit table, tagged `cpt`, excluded from the main rows of every table, reported in their own row (section 3.5) |
| Q6 | Tokens seen for SmolLM2 and Qwen3-0.6B are not in the dataset. The model cards give totals | Stored as unavailable. A config switch `history.published_totals` can fill them from the values in section 3.4 with the source flag `published_total` |
| Q7 | Scaling laws for recovery and continued training alone have no published form in `docs/related_work.md` section 3 | The scaling-law method covers single-action prune and quantize programs, prune-then-quantize pairs and prune-then-train pairs. Other programs are unavailable for this method (section 6.5) |
| Q8 | The proposal's fourth baseline group includes a "pruning agent" next to the few-shot LLM | Not specified here. Listed as deferred |
| Q9 | Intervals: native per method only, or a shared conformal adjustment from the inner out-of-fold scores | Native by default. A shared conformal step is specified as an optional variant (section 7.3) |
| Q10 | Should `test_F` (AWQ, all held out) be part of the held-out tiers | No. Its labels are v3 only |
| Q11 | The new-family split has three score parents. Bootstrap confidence intervals over three parents are meaningless | No interval below 6 parents (section 8.1). The per-parent values are written to the per-parent CSV of every table |
| Q12 | The 80 state fields are the only full-state targets. Should the four NLL fields and the six downstream accuracies be predicted as part of the full state | Yes. The full-state table has field groups for them (section 9.7) |
| Q13 | Should the GBDT use the parent's downstream accuracy as a feature. It is measured on every root but not on internal nodes | Yes for one-shot from the root. Marked unavailable on internal sources for rollout |
| Q14 | The scaling-law method fits published functional forms to data the papers did not cover (unstructured pruning, small models, LoRA recovery). Appendix C lists every deviation | Fit anyway and report the fits as benchmark rows with their coverage |
| Q15 | The dataset's own development splits (`protocol.md` section 5, items #20 and #21) differ from the project plan in three ways. The stage split scores seeds 1 to 5 at step 143k only. Training rows never include val endpoints. Ten percent of each training parent's train units are held out as a calibration set | Default follows the course plan and the brief (section 4.3). The protocol's development splits are not run. If they are wanted, they are added as splits `protocol_stage` and `protocol_calib` without changing the existing ones |

## 1. Purpose and scope

### 1.1 Purpose

ForkCast predicts how a program of compression and recovery actions changes an LLM checkpoint. The benchmark methods in this spec exist so that every results table has a reference row before the ForkCast MVP exists. The code built from this spec loads the dataset and builds the unit and transition tables. It estimates the noise floor. It runs every benchmark method on every development split and writes prediction files in one shared format. It scores them and fills the tables of section 9.

### 1.2 In scope

- Data contract, loader, unit table, transition table (sections 2 and 3).
- Development splits inside the visible data, leave-one-seed-out folds, and held-out tiers behind an unseal switch (section 4).
- Noise floor from replicate pairs (section 5).
- Eight benchmark methods (section 6).
- The prediction file format that every method writes and that ForkCast will write later (section 7).
- Metrics (section 8) and the nine tables of section 9 in build order.
- Placeholder policy, synthetic fixture, repo layout, reproducibility, compute tags, test plan (sections 10 to 14).

### 1.3 Deferred to the ForkCast MVP

- The fine-tuned LLM itself, its prompt encoding, training and decoding.
- Its prediction files. They use the format of section 7 and the method name `forkcast`.
- Any table row for `forkcast`. The table code treats it as one more method name.
- The pruning agent baseline (Q8).

### 1.4 Terms

| Term | Meaning |
|---|---|
| LLM | A large language model. Here either a checkpoint being compressed or a model used as a predictor |
| ForkCast | The project's own predictor, a fine-tuned LLM that reads a state and an action as text. Out of scope here |
| MVP | The first working version of ForkCast, built after this spec |
| Parent | A released checkpoint, identified by `plan/parents.json` `id`, for example `pythia-70m-seed1@step4000` |
| Root | The folder `v2/nodes/<parent>/root/` holding the labels of the parent checkpoint itself |
| Node | A checkpoint produced by applying one action to its parent node or to the root. Identified by a 16-character hexadecimal id |
| Action | One compression or recovery step: a dictionary with `op` in `prune`, `quant`, `train` |
| cpt | Continued pretraining, the training action with `kind` equal to `cpt` |
| Program | An ordered list of one to four actions |
| Unit | One (parent, program) pair, registered in `splits/units.jsonl`. Its endpoint is the node reached by the full program. `unit_id` equals the endpoint node id |
| Path | The list of node ids from the first action to the endpoint |
| Edge or transition | One (source node, action, destination node) step. The source of the first edge is the root |
| Label | A measured quantity on a node: NLL per text set, state fields, downstream accuracy, GPU seconds |
| Text set | One of four held-out text collections. Short names and file keys: `c4` is `heldout_c4`, `fwe` is `heldout_fwe`, `wiki26` is `heldout_wiki26`, `wikitext` is `wikitext_val`. Column names use the short names. File keys (`nll.<key>`, `nll_rows_<key>.npy`, `gpu_seconds.nll_<key>`) use the long names |
| NLL | Mean next-token negative log likelihood in nats per token on a text set |
| Effect | d = NLL(node) minus NLL(root of the same parent), on one text set, in nats per token |
| Main label | The effect on `heldout_c4`, called `d_c4` |
| State | The 80 summary fields under `state` in `labels.json` |
| Full state | The 80 state fields, the four NLL values and the six downstream accuracies of a node |
| Replicate | A second measurement of a node with a different calibration sample and training data slots, produced from the replicate of its source node. Folder name is the node id followed by `r` |
| Sealed | A unit whose split is not `train` or `val`, or a node with `visible` false. Sealed labels live in `data/forkcast_db_sealed`, except for 131 folders that are still in the visible copy |
| Split | A rule that assigns every labelled unit to a training side, a score side, or neither |
| Fold | One training and score assignment inside a split that has several, such as leave-one-seed-out |
| loso | Leave-one-seed-out, the six-fold split of section 4.4 |
| Candidate set | The labelled units on one parent that reach the same final sparsity and bit width |
| MAE | Mean absolute error |
| Per parent | A metric computed on the units of one parent, then averaged over parents with equal weight. The default aggregation (rule 6) |
| Pooled | A metric computed once over all units, every unit with equal weight. Reported only as a reference |
| Noise floor | The value a metric takes when the replicate measurement is used as the prediction |
| Skill | One minus the ratio of a method's error to the parent-copy error. The noise ratio is a separate metric: the noise floor divided by the method's error (section 8.2) |
| Method | A predictor that writes a prediction file. The benchmark methods are listed in section 6 |
| GBDT | Gradient-boosted decision trees, the method of section 6.4 |
| TabPFN | A pretrained tabular foundation model, the method of section 6.6 |
| Markov hypothesis | The next state depends on the current state and the action only, not on the training history. The Markov tests of sections 8.8 and 9.4 test it |
| History | Quantities about a checkpoint's training that cannot be observed by probing the checkpoint, such as tokens seen (section 3.4) |
| One-shot, rollout, last step from measured state | The three prediction modes of section 6 |
| Available | A value that was measured. Anything else is NaN with an availability flag of false |

## 2. Data contract

### 2.1 Files

All paths are relative to the repo root. The data folders are excluded from git through `.git/info/exclude`.

| Path | Role | Read by |
|---|---|---|
| `data/forkcast_db/plan/parents.json` | One entry per parent | Loader |
| `data/forkcast_db/splits/units.jsonl` | Unit registry: one line per unit | Loader |
| `data/forkcast_db/splits/nodes.jsonl` | Node registry with visibility | Loader |
| `data/forkcast_db/splits/SHA256` | Hashes of the two registry files, one line per file in `sha256sum` format: 64 lower-case hexadecimal characters, two spaces, the file name | Loader, checked at start |
| `data/forkcast_db/splits/CHANGES.md` | History of the registry | Not read by code |
| `data/forkcast_db/splits/dev.json`, `strata.jsonl`, `SHA256.aux`, `exposed.jsonl` | The protocol's development splits and strata. Absent from the visible copy | Not read by code |
| `data/forkcast_db/protocol.md`, `README.md`, `metrics.md` | Dataset documentation. `protocol.md` wins where documents disagree | Not read by code |
| `docs/related_work.md` | Reading list | Not read by code |
| `data/forkcast_db/v2/nodes/<parent>/root/` | Root labels | Loader |
| `data/forkcast_db/v2/nodes/<parent>/<node_id>/` | Node labels | Loader |
| `data/forkcast_db/v2/nodes/<parent>/<node_id>r/` | Replicate labels | Noise floor only |
| `data/forkcast_db/v1/` | Label version v1 | Never |
| `data/forkcast_db_sealed/` | Sealed labels and `manifest.csv` | Only with the unseal switch (section 2.5) |

The loader refuses to start if the SHA256 of `units.jsonl` or `nodes.jsonl` differs from `splits/SHA256`, unless the config sets `registry.allow_hash_mismatch: true`. In that case it logs a warning and records the observed hashes.

### 2.2 Schemas

Field types are as found in the files. Every field listed here was present in every file inspected unless marked optional.

#### Parents file

File: `plan/parents.json`. A JSON list. Fields present on every entry:

| Field | Type | Example | Notes |
|---|---|---|---|
| `id` | string | `pythia-70m-seed1@step4000` | Parent id. Equals the folder name under `v2/nodes` |
| `family` | string | `pythia`, `smollm2`, `qwen3` | 14 families in the registry, 3 with v2 folders |
| `repo` | string | `EleutherAI/pythia-70m-seed1` | Hugging Face repo |
| `revision` | string | `step4000`, `main` | Hugging Face revision |
| `params` | float | `70000000.0` | Nominal parameter count. The exact count is `model.params` in `labels.json` |
| `stage` | string | `step4000`, `final` | Training stage label |
| `stage_frac` | float or null | `0.02797` | Fraction of the training run. Null for the `final` stages of SmolLM2 and Qwen3 |
| `seed` | int, string or null | `1` | Pythia seeds 1 to 9. Null for SmolLM2 and Qwen3. Strings for DataDecide (not in v2) |
| `compress_only` | bool | `false` | True only for Llama-3.1-70B (not in v2) |
| `data_cutoff`, `cutoff_type`, `fineweb_edu`, `c4`, `wikipedia`, `data_sources` | string | | Provenance notes. Stored in the unit table as text, not used as features |

Optional fields on some entries (none on v2 parents): `convert`, `corpus`, `tok_group`, `tokenizer_from`, `training_issues`.

Parents with a v2 folder: Pythia 70M, 160M and 410M at seeds 1 to 9 and stages `step4000`, `step16000`, `step64000`, `step100000`, `step120000`, `step143000` (162 parents), plus `SmolLM2-135M@main`, `SmolLM2-360M@main`, `Qwen3-0.6B-Base@main`. `stage_frac` for Pythia is the step divided by 143,000. `params` is 7.0e7, 1.62e8, 4.05e8 for the three Pythia sizes and 1.35e8, 3.62e8, 6.0e8 for SmolLM2-135M, SmolLM2-360M and Qwen3-0.6B.

#### Unit registry

File: `splits/units.jsonl`. One JSON object per line. 25,865 lines. 12,066 on parents with a v2 folder.

| Field | Type | Notes |
|---|---|---|
| `parent` | string | Parent id |
| `path` | list of string | Node ids from the first action to the endpoint. Length equals the program length |
| `program` | list of action dict | See the action schema below |
| `split` | string | One of `train`, `val`, `test_A`, `test_B`, `test_C`, `test_D`, `test_E`, `test_F` |
| `unit` | string | Equals `path[-1]`. Unique across the registry |

#### Action dictionaries

Three operations. Keys are exactly these.

| Operation | Keys | Values in the registry |
|---|---|---|
| `prune` | `method`, `sparsity` | `method` in `wanda`, `sparsegpt`, `magnitude`. `sparsity` is a float in `0.3`, `0.4`, `0.5`, `0.6` or the string `"2:4"` |
| `quant` | `method`, `bits`, and `act_order` for GPTQ | `method` in `rtn`, `gptq`, `awq`. `bits` in 3, 4, 5, 6, 8. `act_order` is always `true` when present |
| `train` | `kind`, `budget`, plus `rank` for LoRA, plus `r` for full fine-tuning | `kind` in `ft`, `lora`, `cpt`. `budget` in 0.5, 1, 2. `rank` in 8, 16, 32. `r` in 0.1, 0.3 |

Settings with v2 labels against settings that exist in the registry only:

| Operation | Settings with v2 labels | Settings in the registry only |
|---|---|---|
| `prune` | `wanda` and `sparsegpt` at 0.3, 0.5 and 2:4 | `magnitude` at any sparsity. Sparsity 0.4 and 0.6 |
| `quant` | `rtn` at 4 and 8 bits. `gptq` at 4, 6 and 8 bits | `awq`. `gptq` at 3 and 5 bits |
| `train` | `ft` at r 0.1 and 0.3, `lora` at rank 8, 16 and 32, each at budget 0.5 and 1. `cpt` at budget 1 | Budget 2 |

Quantization is always the last action of a program. No registered program has a quantization action before another action.

#### Node registry

File: `splits/nodes.jsonl`. One JSON object per line. 35,565 lines.

| Field | Type | Notes |
|---|---|---|
| `node` | string | Node id, unique |
| `parent` | string | Parent id |
| `visible` | bool | True if a train or val unit passes through the node and the node is not the endpoint of a test unit (entry of 23 November, #37, in `CHANGES.md`) |

#### Node folders

Path: `v2/nodes/<parent>/<folder>/`. Folder names are `root`, a node id, or a node id followed by `r`.

| File | Root | Node, not quantized | Node, quantized |
|---|---|---|---|
| `labels.json` | yes | yes | yes |
| `node.json` | no | yes | yes |
| `nll_rows_heldout_c4.npy` | yes | yes | yes |
| `nll_rows_heldout_fwe.npy` | yes | yes | yes |
| `nll_rows_heldout_wiki26.npy` | yes | yes | yes |
| `nll_rows_wikitext_val.npy` | yes | yes | yes |
| `probe_per_block.json` | yes | yes | no |

Counts: 5,001 folders with `probe_per_block.json` and `node.json`, 2,272 quantized folders without `probe_per_block.json`, 165 roots.

#### Labels file

File: `labels.json` in every folder.

| Key | Type | Present on | Content |
|---|---|---|---|
| `model_dir`, `token_dir` | string | all | Paths on the collection cluster. Ignored |
| `model` | dict | all | `family` (`gpt_neox`, `llama`, `qwen3`), `params` (int, exact), `layers`, `width`, `heads`, `kv_heads`, `mlp_type` (`gelu-plain`, `silu-gated`), `vocab`, `linear_attn_layers` (always 0). Identical on every node of a parent. `model.family` is the architecture name, not the `parents.json` family |
| `state` | dict of 80 floats | roots and non-quantized nodes | See the state schema below |
| `downstream` | dict | roots, registered unit endpoints of any split (every quantized node is one) and the replicate folders of those endpoints: 165 roots, 4,422 endpoints, 802 replicates, 5,389 folders | Keys `arc_easy`, `arc_challenge`, `piqa`, `hellaswag`, `winogrande`, `lambada_openai`, `_versions`. Each task has `acc` and `acc_stderr`. `arc_easy`, `arc_challenge`, `piqa`, `hellaswag` also have `acc_norm` and `acc_norm_stderr`. `lambada_openai` also has `perplexity` |
| `nll` | dict | all | One entry per text set (long names) with `mean` (float, nats per token) and `tokens` (int, predicted tokens). Tokens: 524,032 for the three held-out sets. WikiText: 249,734 for Pythia, 264,063 for SmolLM2, 262,016 for Qwen3 |
| `gpu_seconds` | dict of floats | all | Keys vary by folder type: `load`, `probe`, `downstream`, `save`, `train`, `action`, `nll_<text set>`. `save` is absent on quantized nodes and on the 453 prune folders without `ckpt` |

The 80 state fields, in file order:

- 8 global fields: `probe_nll`, `probe_nll_q0.1`, `probe_nll_q0.5`, `probe_nll_q0.9`, `probe_nll_q0.99`, `logit_entropy`, `logit_margin`, `attn_entropy`.
- 72 block fields named `<slot>.<stat>.<agg>` with `slot` in `attn_in`, `attn_out`, `mlp_in`, `mlp_out`, `stat` in `w_rms`, `w_max_over_rms`, `w_kurtosis`, `w_outlier_frac`, `w_top_sv_ratio`, `sparsity`, `act_rms`, `act_outlier_ch_frac`, `grad_ratio`, and `agg` in `mean`, `sd` (mean and standard deviation over blocks). Order: slot-major, then stat, then `mean` before `sd`.

#### Per-block probe file

File: `probe_per_block.json`. A JSON list with one dict per decoder block (6, 12, 24 blocks for Pythia 70M, 160M, 410M, 30 for SmolLM2-135M, 32 for SmolLM2-360M, 28 for Qwen3-0.6B). Each dict has the 36 keys `<slot>.<stat>`. The `state` block fields are the mean and the population standard deviation (division by the number of blocks, `numpy.std` with `ddof=0`) of these columns over blocks. The loader reads this file only to build the optional per-block feature set (section 3.3) and for the test that `state` equals its mean and standard deviation.

#### Node metadata file

File: `node.json` in every non-root folder.

| Key | Type | Present on | Content |
|---|---|---|---|
| `parent` | string | all | Cluster path of the source checkpoint. For a first action it is the Hugging Face snapshot directory. For later actions on an original node folder it ends in `/nodes_v2/<parent>/<source node id>/ckpt` (4,159 folders). On a replicate folder whose source is not the root it ends in `/nodes_v2/<parent>/<source node id>r/ckpt` (782 folders): the replicate is produced from the replicate of its source. Replicate folders whose source is the root point at the Hugging Face snapshot (338 folders). The loader uses `units.jsonl` paths for the tree and this field only as a consistency check |
| `action` | dict | all | The registry action dict plus run-time settings. Prune: `calib` (replicates only, value `calib2`). Quant: `calib` (replicates only). Train: `slot`, `lr`, `schedule` (`cosine`), `keep_mask`, `micro_batch`, `eta0`, `eta0_source`, and `rank` for LoRA. The `ft` action has no `r` key. `r` equals `lr / eta0` and matches the registry value in every case |
| `check` | dict | all | Prune: `sparsity` (achieved, 0.2988 to 0.3 for a 0.3 target, exactly 0.5 for 0.5 and for 2:4), `nm_ok` for 2:4 (always true). Quant: `sparsity` (zero fraction of the quantized weights, inherited from a preceding prune), `max_levels_in_group`. Train: `zero_fraction`, `zero_fraction_parent`. Because 2:4 and 0.5 both give an achieved sparsity of 0.5, the candidate-set target uses the program's sparsity label, never the achieved value |
| `stored_dtype` | string or null | all | `float16` for Pythia, `bfloat16` for SmolLM2 and Qwen3, null on quantized nodes |
| `ckpt` | string | train nodes (all 2,896) and 1,652 of the 2,105 prune nodes. Absent on 453 prune folders, all unit endpoints, which also have no `gpu_seconds.save` key. Optional | Cluster path |
| `gpu_seconds` | dict | all | As in `labels.json` |
| `steps`, `tokens`, `lr_integral`, `final_loss`, `world_size`, `accum`, `train_kernels`, `train_fast`, `labelled`, `nll` | various | train nodes only | `steps` is 128 for budget 0.5 and 256 for budget 1. `tokens` equals `steps` times 524,288. `lr_integral` is the sum of the per-step learning rate over the run: exactly 0.50195 times `lr` times `steps` for budget 1 and 0.50391 for budget 0.5 (16-step linear warm-up, then cosine decay). `final_loss` is the training loss at the last step. `labelled` is always true and exists only on train nodes, so label presence is decided by the existence of `labels.json`, never by this flag. `nll` duplicates `labels.json` |

Learning rate on training nodes: `lr` equals `eta0` times `r` for `ft`, and equals `eta0` for `lora` and `cpt`. `eta0` is 1.0e-3, 6.0e-4, 3.0e-4 for Pythia 70M, 160M, 410M and 3.0e-3 for SmolLM2 (source `published`), and 3.094e-4 for Qwen3-0.6B (source `assumed: Pythia size-LR relation`).

#### Per-row NLL files

Files: `nll_rows_<text set>.npy`, long names. A float32 vector of per-row mean NLL. 256 rows of 2,048 tokens for the three held-out sets. For `wikitext_val` the row count depends on the tokenizer: 122 for Pythia, 128 for Qwen3, 129 for SmolLM2. `nll.<set>.tokens` equals the row count times 2,047 (predicted tokens per row). Rows are aligned across all folders of one parent (same documents, same order), so the difference of two row vectors gives a paired estimate of an effect. The unweighted mean of the vector, accumulated in float64, equals `nll.<set>.mean` in `labels.json` to within 1e-7. A float32 mean differs by up to 1.1e-6. The test uses an absolute tolerance of 2e-6.

### 2.3 Loader rules (fixed decisions)

These rules come from the brief and are not configurable unless stated.

1. **Label version.** Read `v2/` only. The path `v1/` never appears in code outside a test that asserts it is not read.
2. **Main label.** The effect on `heldout_c4` in nats per token. The other three text sets are secondary targets with the same treatment.
3. **Split assignment.** Every unit takes its split from `units.jsonl`. Folder presence never decides membership in any training set.
4. **Sealed leftovers.** A node whose `visible` is false in `nodes.jsonl` is a sealed node even when a folder exists in the visible copy. Its labels are never read into a label column, never a training target and never scored. A unit whose path passes through a sealed node does not read the measured state of that node as an input. The `last_step_measured` mode is unavailable for such units (195 labelled units). The 25 replicate twins of sealed nodes are not used for the noise floor either.
5. **Replicates.** Folders ending in `r` are read only by the noise-floor module. They never enter a training set, a prediction file, or a score.
6. **Scoring unit.** Every metric is computed per parent and then averaged over parents with equal weight. Confidence intervals come from a bootstrap over parents. Methods are compared on identical unit sets, paired.
7. **Noise floor.** From replicate pairs only. The spread across seeds is a separate reference column.
8. **Missing values.** NaN plus an availability flag. No imputation anywhere in the data path. Features are the only place where NaN is handled. Tabular methods receive it as missing (sections 3.3 and 6.4). The latent world model replaces it by 0 with an indicator column inside its own module (section 6.8), and this never produces a label. Every metric skips unavailable rows and every reported value states its coverage (sections 8 and 10.1).
9. **No tuning on scored units.** Hyperparameters are selected inside the training side of each split (section 4.6).

### 2.4 Tree reconstruction

The tree of one parent is the union of the `path` lists of all its registered units. The root is the implicit source of `path[0]`. The source of `path[k]` is `path[k-1]`. Every node id in a path is in `nodes.jsonl` with the same parent (checked: zero violations). The loader does not read `node.json["parent"]` to build the tree. It checks it on the 6,153 folders of registered nodes: the last path component before `/ckpt` must equal the expected source node id, or the field must point at a Hugging Face snapshot when the source is the root. Violations are logged and counted in the dataset summary (expected zero). Replicate folders are not part of any tree and are not checked here (rule 5).

### 2.5 Held-out data and the unseal switch

- The folder `data/forkcast_db_sealed` is opened only when the environment variable `FORKCAST_UNSEAL=1` is set and the config has `sealed.unseal: true`. Both are required.
- Every unseal writes a line to `<results.root>/logs/unseal.log` with the UTC timestamp, the git commit, the config hash, the value of the environment variable `USER` (or `unknown` when unset), and the list of splits read.
- The default loader never lists the sealed folder. A unit test asserts that no module imports a path under `data/forkcast_db_sealed` without going through `forkcast_eval.sealed`.
- The sealed loader reads the same folder layout plus `manifest.csv`. Its schema is unknown until unsealed. The spec reserves `sealed_manifest` as a table with free columns and a test that checks only that every row names a parent and a node id.

## 3. Unit table and transition table

Both tables are built once per dataset revision by `forkcast-eval build-tables` and written to `results/data/unit_table.parquet` and `results/data/transition_table.parquet`, with CSV copies for inspection. Every other step reads these two files and never the raw folders. Neither file is rewritten after the build.

Column types: `string` columns hold the empty string when a value is absent. `float` columns hold NaN. `bool` columns hold false. Integer columns that can be absent (`seed`, `stage_step`) use the pandas nullable integer type `Int64`.

### 3.1 Unit table

One row per registered unit whose parent has a v2 folder (12,066 rows). Sealed units have every label column unavailable, whatever their folder contains.

**Identity**

| Column | Type | Derivation |
|---|---|---|
| `unit_id` | string | `unit` from the registry |
| `parent` | string | `parent` from the registry |
| `family` | string | `parents.json` `family` |
| `model_family` | string | `labels.json` `model.family` of the root |
| `params_nominal` | float | `parents.json` `params` |
| `params_exact` | Int64 | `labels.json` `model.params` of the root |
| `size_label` | string | A fixed dictionary from `params_nominal`: 7.0e7 is `70m`, 1.62e8 is `160m`, 4.05e8 is `410m`, 1.35e8 is `135m`, 3.62e8 is `360m`, 6.0e8 is `600m`. The synthetic fixture adds 1.0e7 as `10m` and 2.0e7 as `20m`. Any other value is an error |
| `seed` | Int64 | `parents.json` `seed`. Null when null or not an integer |
| `stage` | string | `parents.json` `stage` |
| `stage_frac` | float | `parents.json` `stage_frac` |
| `stage_step` | Int64 | Integer after `step` in `stage`, null for `final` |
| `split` | string | Registry split |
| `is_sealed` | bool | `split` not in `train`, `val` |

**Program**

| Column | Type | Derivation |
|---|---|---|
| `program_json` | string | `json.dumps(program, sort_keys=True)`. The canonical program key |
| `n_actions` | Int64 | Length of the program |
| `path_json` | string | `json.dumps(path)` |
| `a{k}_op`, `a{k}_method`, `a{k}_kind` for k in 1 to 4 | string | Action k. `a{k}_method` for train actions equals `a{k}_kind`. Empty when the program is shorter or the key does not apply |
| `a{k}_sparsity`, `a{k}_bits`, `a{k}_budget`, `a{k}_rank`, `a{k}_r` for k in 1 to 4 | float | Action k. NaN when absent. `a{k}_sparsity` stores 0.5 for `"2:4"` |
| `a{k}_is_nm` for k in 1 to 4 | bool | True when the sparsity is `"2:4"` |
| `last_op` | string | `op` of the last action |
| `last_method` | string | `method` or `kind` of the last action |
| `final_sparsity` | string | Sparsity of the last prune action as written in the registry (`0.3`, `0.5`, `2:4`), or `0` if none |
| `final_bits` | Int64 | `bits` of the last quant action, or 16 if none |
| `target_key` | string | `f"{final_sparsity}|{final_bits}"`. Defines the candidate set with `parent` |
| `is_anchor` | bool | `program_json` is one of the 12 programs present on all 111 training parents (Appendix A.4) |
| `program_seen_any` | bool | `program_json` equals the `program_json` of a labelled `train` unit on at least one other parent with a v2 folder |

**Labels at the endpoint and the root**

For each text set `s` in `c4`, `fwe`, `wiki26`, `wikitext`:

| Column | Type | Derivation |
|---|---|---|
| `y0_{s}` | float | Root `nll.<key>.mean` |
| `y_{s}` | float | Endpoint `nll.<key>.mean`. NaN when the unit is not labelled |
| `d_{s}` | float | `y_{s} - y0_{s}` |
| `d_{s}_se` | float | Standard deviation (one degree of freedom removed) of the endpoint rows minus the root rows, divided by the square root of the row count, from `nll_rows_<key>.npy` |
| `avail_d_{s}` | bool | `labelled` and both means finite |

Downstream, for each task `t` in `arc_easy`, `arc_challenge`, `piqa`, `hellaswag`, `winogrande`, `lambada_openai`:

| Column | Type | Derivation |
|---|---|---|
| `acc0_{t}` | float | Root `downstream.<task>.acc` |
| `acc_{t}` | float | Endpoint `downstream.<task>.acc`. NaN when not labelled |
| `dacc_{t}` | float | `acc_{t} - acc0_{t}` |
| `avail_acc_{t}` | bool | `labelled` and the endpoint has `downstream` |

**State at the root and at the endpoint**

| Column | Type | Derivation |
|---|---|---|
| `s0.<field>` for the 80 state fields | float | Root `state` |
| `sn.<field>` for the 80 state fields | float | Endpoint `state`. NaN when the endpoint is quantized or not labelled |
| `avail_sn` | bool | `labelled` and the endpoint has `state` |
| `rt0.throughput_tok_s`, `rt0.latency_ms_tok`, `rt0.peak_mem_gb`, `rtn.throughput_tok_s`, `rtn.latency_ms_tok`, `rtn.peak_mem_gb` | float, all NaN | Runtime fields, reserved. Not in the dataset |
| `avail_rt0`, `avail_rtn` | bool, all false | Runtime availability |

**History** (section 3.4)

| Column | Type |
|---|---|
| `h.stage_frac` | float. Equals `stage_frac`. NaN for the `final` parents |
| `h.tokens_seen` | float |
| `h.tokens_seen_source` | string: `derived`, `published_total`, `unavailable` |
| `h.current_lr` | float |
| `h.eta0` | float |
| `h.eta0_source` | string |
| `h.steps_since_parent`, `h.tokens_since_parent`, `h.lr_integral_since_parent` | float. Derived from the program (section 3.4). 0 when the program has no training action |
| `h.has_mask` | bool. Any prune action in the program |
| `h.has_quant` | bool. Any quant action in the program |
| `h.cur_sparsity` | string. Equals `final_sparsity` |
| `h.cur_bits` | Int64. Equals `final_bits` |

**Tags and availability**

| Column | Type | Derivation |
|---|---|---|
| `labelled` | bool | `labels.json` exists in the endpoint folder and `visible` is true for the endpoint node in `nodes.jsonl`. Sealed units in the visible copy are not labelled |
| `tag_cpt` | bool | Any action has `kind == "cpt"` |
| `tag_magnitude` | bool | Any action has `method == "magnitude"` (no v2 labels) |
| `n_sealed_on_path` | Int64 | Number of path nodes, excluding the endpoint, with `visible` false |
| `avail_last_step_measured` | bool | `labelled` and `n_sealed_on_path == 0` and the source of the last action has `state` (the root, or a non-quantized labelled node) |
| `has_replicate` | bool | Folder `<unit_id>r` exists and the unit is labelled |
| `d_{s}_rep` | float | Replicate effect per text set. Read by the noise module only, present in the table for convenience, never read by a method |
| `gpu_seconds_path` | float | Sum of every value in `node.json["gpu_seconds"]` over the path nodes that have a folder. NaN if any path node has no folder |
| `avail_gpu_seconds_path` | bool | Every path node has a folder |

### 3.2 Transition table

One row per edge of every reconstructed tree on the 165 v2 parents, including edges whose destination has no folder (registry only). Rows: one per distinct (parent, source, destination) pair.

| Column | Type | Derivation |
|---|---|---|
| `edge_id` | string | `f"{parent}/{src}/{dst}"` with `src` equal to `root` or a node id |
| `parent`, `family`, `size_label`, `seed`, `stage`, `stage_frac` | as in the unit table | |
| `src_node` | string | `root` or node id |
| `dst_node` | string | Node id |
| `k` | Int64 | 1 for the first action |
| `action_json` | string | Canonical action dict from the registry |
| `op`, `method`, `kind` | string | As the `a{k}_*` columns |
| `sparsity`, `bits`, `budget`, `rank`, `r` | float | As the `a{k}_*` columns |
| `is_nm` | bool | Sparsity is `"2:4"` |
| `prefix_json` | string | Canonical program of the path up to and including this edge |
| `src_sealed`, `dst_sealed` | bool | `visible` false (the root is never sealed) |
| `src_labelled`, `dst_labelled` | bool | `labels.json` exists and the node is not sealed |
| `dst_is_endpoint` | bool | `dst_node` is a unit id |
| `dst_unit_split` | string | Split of the unit whose endpoint is `dst_node`, else empty |
| `splits_through_dst` | string | Sorted, pipe-separated set of splits of all units whose path contains `dst_node`, for example `train|val` |
| `y0_{s}` for 4 text sets | float | Root `nll.<key>.mean` |
| `src.<80 state fields>`, `src.nll_{s}` for 4 sets, `src.acc_{t}` for 6 tasks | float | Labels of the source node (root labels for `k == 1`). NaN where unavailable or when the source is sealed |
| `dst.<80 state fields>`, `dst.nll_{s}`, `dst.acc_{t}` | float | Labels of the destination. NaN where unavailable or when the destination is sealed |
| `d_step_{s}` | float | `dst.nll_{s} - src.nll_{s}` |
| `d_cum_{s}` | float | `dst.nll_{s} - y0_{s}` |
| `steps`, `tokens`, `lr_integral`, `lr`, `eta0`, `slot`, `final_loss` | float | From `node.json`. Train edges with a folder only, else NaN |
| `eta0_source` | string | From `node.json`, train edges only |
| `keep_mask` | bool | From `node.json`, train edges only |
| `check_json` | string | `json.dumps(node.json["check"], sort_keys=True)` |
| `gpu_seconds_action` | float | `gpu_seconds.action` or `gpu_seconds.train` of the destination |
| `h.*` | as in the unit table | History at the destination, derived from the prefix |
| `avail_src_state`, `avail_dst_state`, `avail_dst_nll`, `avail_dst_acc` | bool | |
| `tag_cpt_edge` | bool | `kind == "cpt"` |
| `tag_cpt_upstream` | bool | A `cpt` edge precedes this one on the path |

A transition row is a **training transition** in a given split if `dst_labelled`, not `dst_sealed`, not `src_sealed`, and `dst_node` is a training target by the rule of section 4.1. The split module computes this at run time. It is not stored.

### 3.3 Tabular feature vector

The proposal mentions a fixed-width 429-column state vector. It does not exist in the dataset. This spec defines the feature vector below from the fields that exist. The difference is recorded here and in the dataset summary table.

The function `features(source, action_slots, history_mode, state_mode)` returns one fixed-width float vector. Columns, in order:

| Group | Columns | Count |
|---|---|---|
| Model | `log10_params_exact`, `layers`, `width`, `heads`, `kv_heads`, `vocab`, `kv_ratio` (`kv_heads / heads`), one-hot `model_family` in (`gpt_neox`, `llama`, `qwen3`), one-hot `mlp_type` in (`gelu-plain`, `silu-gated`) | 12 |
| Source quality | `src.nll_c4`, `src.nll_fwe`, `src.nll_wiki26`, `src.nll_wikitext`, the 6 `src.acc_*` | 10 |
| Source state | the 80 state fields | 80 |
| Source compression | `cur_sparsity_num` (0, 0.3, 0.5, with 0.5 for 2:4), `cur_is_nm`, `cur_bits` | 3 |
| Action slot j, identity, for j in 1 to 4 | one-hot `op` (3), one-hot `method` in (`wanda`, `sparsegpt`, `magnitude`, `rtn`, `gptq`, `awq`, `ft`, `lora`, `cpt`) (9), `present` | 13 each, 52 |
| Action slot j, settings, for j in 1 to 4 | `sparsity_num`, `is_nm`, `bits`, `budget`, `rank`, `r`, `lr_peak` | 7 each, 28 |
| Program summary | `n_actions`, `n_prune`, `n_quant`, `n_train`, `final_sparsity_num`, `final_is_nm`, `final_bits`, `total_budget` | 8 |
| History (only when `history_mode == "with"`) | `h.tokens_seen` (log10), `h.stage_frac`, `h.current_lr` (log10), `h.eta0` (log10), `h.steps_since_parent`, `h.tokens_since_parent` (log10 of 1 plus value), `h.lr_integral_since_parent`, `h.has_mask`, `h.has_quant` | 9 |

Rules.

- The full set has 193 columns, 202 with history.
- `state_mode == "full"` uses all groups. `state_mode == "reduced"` keeps only `log10_params_exact`, `cur_sparsity_num`, `cur_is_nm`, `cur_bits`, `src.nll_c4`, the action slots and the program summary. This is the reduced state of the proposal: size, sparsity, bit width and loss.
- One-step features fill slot 1 only. One-shot features fill slots 1 to n.
- In an action slot, a numeric column whose key does not apply to the action, or whose slot is empty, is 0. One-hot columns are 0. `lr_peak` is `eta0` times `r` for `ft`, `eta0` for `lora` and `cpt`, 0 otherwise. NaN appears in the feature vector only for measured values that are unavailable: source quality, source state, history.
- `cur_bits` is 16 and `cur_sparsity_num` is 0 when no quant or prune precedes the source.
- For one-step features the program summary describes the single action of slot 1: `n_actions` is 1, the `final_*` columns describe the state after that action, `total_budget` is its budget or 0.
- GBDT handles NaN natively. TabPFN receives NaN as well. The latent world model replaces NaN by 0 and adds an indicator column per feature group, inside its own module only.
- Optional per-block feature set `state_mode == "blocks"`: the 36 per-block columns of `probe_per_block.json` for the first block, the block with index `n_blocks // 2` (0-based) and the last block (108 columns) appended to the full set. Off by default.

### 3.4 History fields

History is what cannot be observed by probing the checkpoint. The spec stores it on every unit and transition row and uses it only in the Markov tests, the lookup method and the error breakdown.

The parent-level derivations apply to families listed in `configs/default.yaml` under `history.schedules` with the constants `tokens_per_step`, `total_steps`, `warmup_steps`, `min_lr_ratio`. Pythia: 2,097,152, 143,000, 1,430, 0.1. The synthetic fixture registers its family `fakeia` with 1,000, 200, 10, 0.1. Families not listed get NaN with source `unavailable`.

| Field | Derivation | Available for |
|---|---|---|
| `h.stage_frac` | `parents.json` | Pythia (step / 143,000). NaN for the three `final` parents |
| `h.tokens_seen` | `stage_step` times `tokens_per_step`. Pythia values: 8.39e9, 3.36e10, 1.34e11, 2.10e11, 2.52e11, 3.00e11 for the six stages | Pythia, source `derived`. SmolLM2 and Qwen3: unavailable by default. With `history.published_totals: true` the loader fills 2.0e12 (SmolLM2-135M), 4.0e12 (SmolLM2-360M), 3.6e13 (Qwen3-0.6B) from the model cards with source `published_total` (Q6) |
| `h.current_lr` | Peak `eta0`, linear warm-up over `warmup_steps`, cosine decay to `min_lr_ratio` times `eta0` at `total_steps`. For a step t at or after warm-up: `min_lr_ratio * eta0 + (1 - min_lr_ratio) * eta0 * (1 + cos(pi * (t - warmup_steps) / (total_steps - warmup_steps))) / 2`. Pythia 70M values at the six stages: 9.99e-4, 9.77e-4, 6.32e-4, 2.90e-4, 1.57e-4, 1.00e-4. 160M and 410M scale by 0.6 and 0.3 | Pythia only. The learning-rate schedules of the three `final` parents are not in the dataset, so the field is unavailable for them |
| `h.eta0`, `h.eta0_source` | `protocol.md` section 4 table, confirmed by the `node.json` of any training node of the parent. Pythia 1.0e-3, 6.0e-4, 3.0e-4. SmolLM2 3.0e-3. Qwen3-0.6B 3.094e-4 assumed | All parents, with the source flag |
| `h.steps_since_parent`, `h.tokens_since_parent`, `h.lr_integral_since_parent` | Derived from the program, summed over its training actions: `steps = 256 * budget`, `tokens = steps * 524288`, `lr_integral = c * lr * steps` with `c` equal to 0.50195 for budget 1, 0.50391 for budget 0.5, and for budget 2 the value computed at build time from the schedule (16-step linear warm-up, then cosine decay to 0). `lr` is `eta0 * r` for `ft` and `eta0` for `lora` and `cpt`. When `node.json` exists the loader asserts equality to six significant figures and logs any mismatch | All units. These values are known to every method that sees the program |
| `h.has_mask`, `h.has_quant` | From the program prefix | All |
| `h.cur_sparsity`, `h.cur_bits` | From the program prefix, equal to `final_sparsity` and `final_bits` at the endpoint | All |

The seed is not a history field. It is an identity used by the splits.

### 3.5 Tags and default exclusions

| Tag | Rule | Default treatment |
|---|---|---|
| `tag_cpt` | Program contains a `cpt` action (always the first action in v2) | Excluded from the main rows of every table. Reported in a separate row named `cpt units` with the same metrics. Config `include_cpt: true` merges them |
| `tag_magnitude` | Program contains magnitude pruning | No v2 labels. Present in the unit table, excluded from every score |
| `is_sealed` | Split is not train or val | Never trained on, never scored, outside the sealed step (section 4.5) |
| `n_sealed_on_path > 0` | Passes through a sealed node | Scored in `one_shot` and `rollout`, unavailable in `last_step_measured` |

The continue-training labels in v2 were produced at the full peak learning rate (`protocol.md` section 4, issue #30), and the protocol describes them as unreliable on annealed checkpoints. This is why they are tagged.

## 4. Splits and folds

A split assigns each labelled, non-sealed, non-magnitude unit to one side: `train`, `score`, or `none`. A method fits on the training side and writes predictions for the score side. Every split is scored separately and fills one column of the main table.

### 4.1 Training targets and training transitions

- **Unit-level methods** (parent copy, program mean, action mean, lookup, scaling laws, one-shot GBDT and TabPFN, few-shot LLM) fit on the training-side units: their `d_*` labels and root states.
- **Transition-level methods** (one-step GBDT, latent world model, rollout modes) fit on training transitions. A transition is a training transition if its destination is labelled, neither end is sealed, and the destination node is a training target.
- **Training target rule (Q2).** A node is a training target in a split if at least one training-side unit passes through it (including as endpoint) and it is not the endpoint of a score-side unit. Internal nodes passed through only by score-side units are not training targets.
- In parent-level splits every node of a score parent is on the score side, so the rule reduces to "train parents only".
- Methods with a `last_step_measured` or full-state mode (`parent_copy`, `action_mean`) also receive the training transitions for those modes.

### 4.2 Score units

Score units are the labelled non-sealed units on the score side. The units that remain after the default exclusions of section 3.5 are the **main units**. Each prediction file must contain one row per score unit per target per mode, with `available` false where the method cannot predict. The score module checks completeness and refuses a file with missing rows.

### 4.3 Development splits

| Split name | Training side | Score side | Score parents | Score units | Of which cpt | Candidate sets of size 3 or more on the main units (section 8.3) |
|---|---|---|---|---|---|---|
| `heldout_seed` | All labelled units on Pythia seeds 1 to 5 (3,223) | All labelled units on Pythia seed 6 (all are val units) | 18 | 720 | 48 | 113 sets, 531 units |
| `new_programs` | All labelled train units on all 111 training parents (3,294) | Labelled val units on Pythia seeds 1 to 5. Two strata: `seen` (`program_seen_any` true) and `new` (false) | 88 | 252 (187 seen, 53 new after the cpt exclusion) | 12 | 3 sets, 10 units |
| `new_programs_other` | Same as `new_programs` | Labelled val units on SmolLM2-135M, SmolLM2-360M, Qwen3-0.6B | 3 | 50 | 1 | 6 sets, 21 units |
| `heldout_stage` | Labelled units on Pythia seeds 1 to 6 at steps 4k, 16k and 64k (1,895) (Q1 default) | Labelled units on Pythia seeds 1 to 6 at step 143k | 18 | 789 | 63 | 105 sets, 581 units |
| `heldout_stage_b` | Same plus steps 100k and 120k (3,154) (Q1 variant) | Same | 18 | 789 | 63 | 105 sets, 581 units |
| `heldout_size` | Labelled units on Pythia 70M and 160M, seeds 1 to 6 (2,540) | Labelled units on Pythia 410M, seeds 1 to 6 | 36 | 1,403 | 129 | 207 sets, 986 units |
| `new_family` | Labelled units on all Pythia training parents, seeds 1 to 6 (3,943) | Labelled units on SmolLM2-135M, SmolLM2-360M, Qwen3-0.6B | 3 | 373 | 39 | 35 sets, 318 units |

Notes.

- "Labelled units" always means train and val units with `labelled` true. Val units on seeds 1 to 5 are part of the training side in parent-level splits, as in the project plan. In `new_programs` they are the score side.
- The seed-6 parents belong to the training side of `heldout_stage`, `heldout_size` and `new_family`. Only `heldout_seed` and the leave-one-seed-out folds hold them out.
- `heldout_stage` includes the seed-6 step-143k parents on the score side and seed-6 earlier stages on the training side. `heldout_stage_b` is reported as a second row block in every table that has a stage column.
- The three score parents of `new_family` and `new_programs_other` fall under the minimum of section 8.1 and get no interval (Q11). Their per-parent values are written to the per-parent CSV that accompanies every table.
- Score units include the cpt units. The main rows of every table exclude them (section 3.5), so the main row of `heldout_seed` rests on 672 units. Main units per split: 672, 240, 49, 726, 726, 1,274, 334. The dataset summary table reports every count.
- `new_programs` has almost no candidate sets of size 3 or more. Its ranking metrics are reported with their set counts and are expected to be empty or near empty.
- These splits follow the project plan and differ from the development splits of `protocol.md` section 5 in three ways (Q15). Seed 6 is on the score side of `heldout_stage` (protocol: seeds 1 to 5 only). Val units on seeds 1 to 5 are training units in parent-level splits (protocol: never). No calibration subset of train units is held out (protocol item #21).
- `new_programs` has 87 parents with main units, 24 of them with a single main unit. The `new` stratum lies on 42 parents.

### 4.4 Leave-one-seed-out folds

Split name `loso`, folds `seed1` to `seed6`. Fold k: the training side is all labelled units on Pythia seeds other than k plus the three non-Pythia parents. The score side is all labelled units on seed k (18 parents, between 602 and 742 units). Each fold writes its own prediction file. The table cell for `loso` is the mean over the six folds of the per-fold value (each fold value is already a per-parent average), with a bootstrap over the 108 score parents pooled across folds. Run for the CPU methods (section 6, methods 1 to 6). Optional for the others.

### 4.5 Held-out tiers

Run once, at the end, behind the switch of section 2.5.

| Split name | Training side | Score side |
|---|---|---|
| `sealed_test_A` | All labelled train and val units on the 111 training parents | `test_A` units on those parents (923 registered, 106 with a folder in the visible copy, the rest in the sealed copy) |
| `sealed_test_B` | Same | `test_B` units on Pythia seeds 7 to 9 (2,883 registered) |
| `sealed_test_E` | Same | `test_E` units (1,395 registered: GPTQ 3 and 5 bit, sparsity 0.4 and 0.6, budget 2) |

`test_F` is excluded (Q10). Label availability inside the held-out copy is unknown until it is opened. Every held-out result states its coverage.

### 4.6 Hyperparameter selection

- Selection never touches the score side.
- Parent-level splits and held-out tiers: inner 5-fold cross-validation grouped by parent. Sort the training-side parent ids, permute them with `numpy.random.default_rng(0).permutation`, and assign the parent at position i to fold `i % 5`. Select the configuration with the lowest mean per-parent `d_c4` effect MAE across the inner folds. Refit on the full training side.
- `new_programs` and `new_programs_other`: the inner folds are built from the training-side train units only and never contain a val unit. Sort the training-side unit ids, permute them with `numpy.random.default_rng(0).permutation`, and assign the unit at position i to inner fold `i % 5`. The inner score set of a fold is its held-out units on every training parent. A val unit never shares a program with a train unit on the same parent, so these folds reproduce the seen and new strata of the outer split without touching the score side. The inner `d_c4` MAE per stratum goes into the sidecar.
- `loso`: the inner folds are the five training seeds. The three non-Pythia parents are in every inner training set and never in an inner score set.
- The inner folds are also used, for every method, to compute out-of-fold residuals for interval construction (section 6, common rules, residual percentiles) and, when enabled, for conformal calibration (section 7.3).
- The selected configuration is written to the prediction file metadata.
- Methods 1 to 3 have no hyperparameters. Method 5 has none beyond the fit itself.

### 4.7 Split manifest

`forkcast-eval build-splits` writes `results/data/splits.json`: for each split and fold the sorted lists of training unit ids, score unit ids, training-target node ids, and the counts. `splits_manifest_hash` is the SHA256 of `json.dumps(manifest, sort_keys=True, separators=(",", ":"))` encoded as UTF-8. It is recorded in every prediction file and table.

## 5. Noise floor

### 5.1 Replicate pairs

A replicate pair is a folder `<node_id>r` and its twin `<node_id>` under the same parent, both with `labels.json`, with the twin not sealed. 1,120 replicate folders exist, 25 are twins of sealed nodes, leaving 1,095 usable pairs. Replicates exist for the full trees of the 18 Pythia seed-1 parents and SmolLM2-135M. They differ from the original in the calibration sample (`calib2`) and the training data slots (3 or 4, against 0 or 1 on the originals). A replicate of a node at depth k is produced from the replicate of its source, so a replicate pair at depth k compares two independent runs of the whole k-step program from the same root. The noise floor is therefore the re-run noise of the whole program, which is the quantity the `d_<s>` targets measure. It is not the re-run noise of the last action alone.

Replicate pairs are read by `forkcast_eval.noise` only.

### 5.2 Effect noise floor

For a text set s and a pair (node, replicate): `delta = |y_rep - y_node|`. This equals `|d_rep - d_node|` because both share the root.

| Statistic | Definition |
|---|---|
| `nf_mae` | Mean of `delta` over pairs, computed per parent then averaged over the 19 replicate parents |
| `nf_mae_pooled` | Mean over all pairs |
| `nf_median` | Median over all pairs |
| `nf_sd` | `sqrt(mean(delta^2) / 2)`, the standard deviation of one measurement |
| Strata | The same statistics by `size_label`, by `stage`, by `(size_label, stage)`, by `last_op`, by `last_method`, by `n_actions`, and by effect-magnitude decile of the original. Every stratum statistic is computed per parent over the pairs in that stratum, then averaged over the parents that have at least one pair there. The pooled version is reported alongside |

Reference values on `d_c4` over the 1,095 usable pairs, in nats per token. Pooled: `nf_mae_pooled` 0.0123, `nf_median` 0.0017, `nf_sd` 0.0212. Per parent: `nf_mae` 0.0128. Pooled by stage: 0.0009 (4k), 0.0018 (16k), 0.0047 (64k), 0.0232 (100k), 0.0234 (120k), 0.0154 (143k), 0.0096 (SmolLM2-135M). Pooled by last op: prune 0.0214, quant 0.0095, train 0.0082. Pooled on the other text sets: fwe 0.0120, wiki26 0.0148, wikitext 0.0234.

### 5.3 Ranking-metric noise floor

On the replicate parents every candidate set is duplicated. The ranking metrics of section 8 are sibling MAE, Kendall tau, top-1, regret at 1 and regret at 3. For each, the replicate effects are the prediction and the original effects are the truth. The metric runs over the candidate sets of the replicate parents that meet the minimum size. This is the noise floor row of the ranking table. It is computed on the candidate sets of the 19 replicate parents, not on the split's score sets, and reports its own `n_sets` and `n_parents`. For `heldout_size` only the 410M replicate parents are used and for `heldout_stage` only the 143k replicate parents, to match the score stratum. For `new_programs` and `new_programs_other` the row is `n/a` with status `no_data`.

### 5.4 Full-state noise floor

For each of the 80 state fields f, the four NLL fields and the six downstream accuracies: `sigma_f = sqrt(mean over pairs of (f_rep - f_node)^2 / 2)`, over non-quantized pairs for state fields. Written to `results/noise/field_noise.csv` with the number of pairs per field. Used to scale the full-state error (section 8.7). A field with fewer than 20 pairs is marked unavailable.

### 5.5 Seed spread, reference only

For each (program, size, stage) with labelled units on at least 3 of Pythia seeds 1 to 6: the standard deviation of `d_c4` across seeds. Reported as the mean over such groups, overall and by stage and size, in the dataset summary table next to the noise floor. Never used as a tie threshold or a floor. The proposal (section 3.3) names the seed spread as the noise floor. This spec uses replicate pairs (rule 7) and reports the seed spread as a reference only.

### 5.6 Tie threshold and per-parent noise floor

Every Pythia `(size_label, stage)` stratum holds exactly one replicate parent, the seed-1 parent, with 42 to 228 pairs. `tau_tie(parent, s)` for a Pythia parent is the per-parent `nf_mae` on text set s of the seed-1 parent of its size and stage, transferred to seeds 2 to 9 under the assumption that replicate noise depends on size and stage but not on seed. This assumption cannot be checked on v2 data. The v3 replicates on seed 6 (`protocol.md`, entry of 23 November) will be the first check. A stratum with fewer than 10 pairs (only in the synthetic fixture) falls back to the global `nf_mae`. For SmolLM2-360M and Qwen3-0.6B, the SmolLM2-135M value is used (Q4).

The noise module writes `results/noise/tau_tie.csv`, one row per parent and text set, with the columns:

| Column | Definition |
|---|---|
| `parent`, `text_set` | Keys |
| `tau_tie` | As above |
| `n_pairs`, `stratum_used` | The pairs behind the value and the stratum they came from |
| `tau_tie_low`, `tau_tie_high` | The 2.5th and 97.5th percentiles of the percentile bootstrap over the stratum's pairs, 2,000 resamples, `numpy.random.default_rng(0)`, `numpy.percentile` with method `linear` |
| `nf_sd` | The `nf_sd` of section 5.2 over the stratum's pairs |
| `tau_90` | The 90th percentile of the absolute replicate difference over the stratum's pairs. The threshold for order effects (section 8.6) |
| `tau_90_triple` | The 90th percentile of the absolute value of `(delta_a + delta_b + delta_c) / sqrt(2)` over 20,000 triples of pairs drawn with replacement from the stratum with `numpy.random.default_rng(0)`, where each `delta` is a signed replicate difference. The threshold for sibling interactions (section 8.6). By construction 10 percent of pure-noise order effects exceed `tau_90` and 10 percent of pure-noise interactions exceed `tau_90_triple`, without a Gaussian assumption |

The score module joins this file at run time.

`tau_tie` has two uses. It is the tie threshold of the ranking metrics (section 8.4). It is also the noise floor of a split: the noise-floor cell of any table on a split is the unweighted mean of `tau_tie(parent, s)` over the split's score parents. Its interval is the mean of `tau_tie_low` and the mean of `tau_tie_high` over the same parents. This is a pair bootstrap inside the seed-1 parent, not a parent bootstrap, and it does not cover the seed-transfer assumption. Tables label it so. This rule is needed because replicates exist only on seed-1 parents and SmolLM2-135M, so most score parents have no replicate pairs of their own. The dataset summary states how many replicate pairs lie on the score parents of each split.

Reference `tau_tie` values on `d_c4` for Pythia, in nats per token, for the stages 4k, 16k, 64k, 100k, 120k, 143k. 70M: 0.0011, 0.0012, 0.0063, 0.0416, 0.0366, 0.0210. 160M: 0.0008, 0.0013, 0.0051, 0.0260, 0.0262, 0.0405. 410M: 0.0009, 0.0030, 0.0029, 0.0056, 0.0059, 0.0084. SmolLM2-135M: 0.0096.

## 6. Benchmark methods

Every method is a class with the interface below. The scoring code never imports a method. It reads prediction files.

```python
class Method:
    name: str                      # method name used in file paths and tables
    targets: list[str]             # target names it can predict, see section 7.1
    modes: list[str]               # subset of ["one_shot", "rollout", "last_step_measured"]
    compute: str                   # "cpu" or "gpu"
    def fit(self, train_units, train_transitions, config, rng) -> None
    def predict(self, score_units, transitions, mode) -> PredictionFrame
```

`PredictionFrame` is a pandas DataFrame with the columns of section 7.2. `fit` receives only the training side of the split. `predict` receives the score units and, for the `last_step_measured` mode, the transitions whose source state it may read (never a sealed source). Every method sets `available` false for rows it cannot predict instead of inventing a value.

Common rules.

- **Targets.** Every method predicts `d_c4`, `d_fwe`, `d_wiki26`, `d_wikitext` in `one_shot` mode. Methods marked "full state" also predict `state.<field>`, `nll.<set>`, `acc.<task>` and, when the fields become available, `runtime.<field>`.
- **Meaning of a row in every mode.** A `d_<s>` row is the predicted effect of the whole program relative to the root, comparable with the unit table's `d_<s>`. A `nll.<s>` row is the predicted absolute NLL at the endpoint. A `state.<field>` or `acc.<task>` row is the predicted absolute value at the endpoint. Step effects are never written to a prediction file.
- **One-shot.** The method maps the root state and the whole program to the endpoint.
- **Rollout.** The method predicts the full state after each action and feeds its own prediction into the next step. Quantization is always last, so no rollout step starts from a quantized state. The reported effect is the predicted `nll.c4` at the endpoint minus the measured root NLL.
- **Last step from measured state.** The method receives the measured state of the node before the last action and predicts the last step only. The reported effect is the measured `d` at that node plus the predicted step effect. Unavailable when `avail_last_step_measured` is false.
- **Intervals.** Every row carries `q10` and `q90`. The method of producing them is stated per method. The common widening rule of section 7.2 applies to every method.
- **Determinism.** Every method takes a `seed` from the config, uses one `numpy.random.Generator` built from it, and sets any library seed from it. Two runs with the same config and data produce byte-identical prediction files (section 7.2 fixes the file format), except for the few-shot LLM when a remote API is used.
- **Run time** is for one split on an Apple M3 Max with 16 cores and 64 GB, unless marked GPU.
- **Label firewall.** `predictions.py` exposes `predict_view(unit_table, transition_table, split, fold, mode)`, which builds the two frames passed to `predict`. Methods receive frames only: no method opens `results/data/*.parquet` or any folder under `data/`. The `score_units` frame keeps exactly the identity and program columns of section 3.1, `y0_{s}`, `acc0_{t}`, `s0.*`, `rt0.*`, `avail_rt0`, every `h.*` column, `labelled`, `tag_cpt`, `tag_magnitude`, `n_sealed_on_path` and `avail_last_step_measured`. It drops `y_{s}`, `d_{s}`, `d_{s}_se`, `avail_d_{s}`, `acc_{t}`, `dacc_{t}`, `avail_acc_{t}`, `sn.*`, `avail_sn`, `rtn.*`, `avail_rtn`, `has_replicate`, `d_{s}_rep`, `gpu_seconds_path` and `avail_gpu_seconds_path`. The `transitions` frame is empty for `one_shot` and `rollout`. For `last_step_measured` it holds one row per score unit with `avail_last_step_measured` true: the last edge of its path (`k == n_actions`), keeping the identity columns, `edge_id`, `src_node`, `dst_node`, `k`, `action_json`, `op`, `method`, `kind`, `sparsity`, `bits`, `budget`, `rank`, `r`, `is_nm`, `prefix_json`, `y0_{s}`, `src.*`, `avail_src_state`, `h.*`, `steps`, `tokens`, `lr_integral`, `lr`, `eta0`, `eta0_source`, `keep_mask`, `slot`, `tag_cpt_edge` and `tag_cpt_upstream`. It drops `dst.*`, `d_step_{s}`, `d_cum_{s}`, `avail_dst_state`, `avail_dst_nll`, `avail_dst_acc`, `dst_labelled`, `final_loss`, `gpu_seconds_action` and `check_json`. The measured `d` at the node before the last action is `src.nll_{s} - y0_{s}` of that edge. The frames passed to `fit` never contain `d_{s}_rep` or `has_replicate`.
- **Residual percentiles.** Several methods fall back to "the global residual percentiles". These are the 10th and 90th percentiles of the out-of-fold residuals `d - pred` computed with the inner folds of section 4.6 on the training side, over units where the method is available out of fold. They are computed once per method, split, fold and target and recorded in the sidecar as `residual_q10` and `residual_q90`.

### 6.1 Parent copy

| Item | Specification |
|---|---|
| Code name | Method 1, `parent_copy` |
| Question | The error of predicting no change. This sets the difficulty of every split |
| Inputs | None |
| Prediction | `pred = 0` for every effect target. Full state: `pred = s0` for every state field, `nll.<set> = y0_<set>`, `acc.<task> = acc0_<task>` |
| Intervals | Empirical 10th and 90th percentiles of the training-side effects, one constant interval per target. For state fields: `s0` plus the empirical 10th and 90th percentiles of (`sn - s0`) over training transitions with available state |
| Modes | `one_shot`, `rollout` (identical), `last_step_measured` (the predicted step effect is 0, so the row equals the measured `d` at the node before the last action) |
| Hyperparameters | None |
| Compute | CPU, under 1 second |

### 6.2 Program mean and action mean

| Item | Specification |
|---|---|
| Code names | Method 2, `program_mean` and `action_mean` |
| Question | The error of the mean effect of the same program, or of the same last action, on other parents |
| Training data | Training-side units with available target |
| `program_mean` | `pred` is the mean of `d` over training units with the same `program_json`. Unavailable if none (reported as coverage). Every unit has equal weight. Targets: the four effects plus full state (mean of `sn - s0` over matched training units, added to the unit's `s0`, and the same rule for `nll` and `acc`). Modes: `one_shot` only |
| `action_mean` | `pred` is the mean of `d` over training units with the same last action (canonical JSON of the last action dict). Always available in the development splits. Targets: the four effects plus full state (mean of `dst - src` over training transitions with the same canonical action, added to `s0` in `one_shot` or to the measured source value in `last_step_measured`). Modes: `one_shot` and `last_step_measured` |
| Intervals | Empirical 10th and 90th percentiles of the matched training values when at least 8 match. Otherwise `pred` plus the global residual percentiles. In `last_step_measured`, the percentiles of the matched step deltas with the same 8-match rule, shifted by the measured source value |
| Compute | CPU, seconds |

### 6.3 Lookup

| Item | Specification |
|---|---|
| Code name | Method 3, `lookup` |
| Question | How much is known from history alone. This is the history-only predictor reused in the Markov tests |
| Training data | Training-side units with available target |
| Prediction | `pred` is the mean of `d` over training units with the same `program_json`, the same `size_label` and the same `stage` (other seeds of the same checkpoint configuration). Unavailable when no such unit exists |
| Coverage | Reported in every table cell as `n_available / n_score`. On `heldout_seed` the coverage is 358 of the 672 main units (53 percent) in the table cell, and 396 of all 720 score units (55 percent) including cpt (Appendix A.3). On `heldout_size`, `new_family` and `heldout_stage` the coverage is zero by construction and the cell shows `0 of n` |
| Intervals | Empirical 10th and 90th percentiles of the matched values when at least 4 match, else `pred` plus the global residual percentiles |
| Full state | Same rule on (`sn - s0`), added to `s0` |
| Modes | `one_shot` |
| Compute | CPU, seconds |

The three methods above are implemented in one module `methods/trivial.py`.

### 6.4 Gradient-boosted trees

| Item | Specification |
|---|---|
| Code name | Method 4, `gbdt`. Variants `gbdt:reduced`, `gbdt:with_history`, `gbdt:reduced:with_history` |
| Question | Whether trees on the state and the action encoding reach the accuracy of an LLM |
| Library | LightGBM (`lightgbm` package, installed into `forkworld` from conda-forge so that the OpenMP runtime comes with it) on CPU. Fallback when LightGBM is not installable: scikit-learn `HistGradientBoostingRegressor` with the parameter mapping below. The config key `gbdt.backend` is `lightgbm` or `sklearn`. Results state the backend |
| Features | Section 3.3 feature vector. `state_mode` and `history_mode` from the config. Default `full` and `without`. The variant suffixes set them |
| Targets, one-shot | One model per target. `d_c4`, `d_fwe`, `d_wiki26`, `d_wikitext` trained on training-side units with features from the root and all program slots |
| Targets, full state | One model per state field, NLL field and accuracy field. The target is the delta `sn.<field> - s0.<field>` (and `y - y0`, `acc - acc0`). The prediction is `s0.<field>` plus the predicted delta. Trained on training units with `avail_sn` for state fields, all labelled training units for NLL, endpoint units for accuracy |
| Targets, one-step (for rollout and last step) | One model per field trained on training transitions. Features from the source node, slot 1 only. The target is the step delta |
| Rollout | Apply the one-step models action by action, starting from the measured root, feeding the predicted state into the next step. Unpredicted fields (model fields, sparsity, bits) are filled by rule: model fields copied, `cur_sparsity`, `cur_bits` from the program prefix. After a quantization step the state fields are set unavailable and only `nll` and `acc` are predicted |
| Point loss | L1, LightGBM `objective: "regression_l1"` |
| Intervals, one-shot and one-step | Two more models per target with `objective: "quantile"` and `alpha` 0.1 and 0.9 |
| Intervals, rollout | At each step k the step quantile models give `q10_k` and `q90_k` for the `nll.c4` step delta from the current predicted state. The endpoint interval is `pred` plus and minus `sqrt(sum_k ((q90_k - q10_k) / 2)^2)`, that is independent step half widths added in quadrature |
| Intervals, last step from measured state | The step quantile models applied to the measured source state, shifted by the measured `d` at the node before the last action |
| Fixed parameters | `boosting_type: gbdt`, `num_threads: 8`, `deterministic: true`, `force_row_wise: true`, `verbosity: -1`, `feature_fraction: 0.8`, `seed` from the config (LightGBM derives `feature_fraction_seed`, `bagging_seed`, `data_random_seed` from it) |
| Tuned parameters | `num_leaves` in (7, 15, 31). `learning_rate` in (0.03, 0.1). `min_child_samples` in (5, 20). `lambda_l2` in (0, 1) |
| Grid size | 24 combinations. One inner 5-fold run each, selected on `d_c4` only and reused for every other one-shot and full-state target. The one-step models run their own inner 5-fold selection on training transitions with the same parent grouping, selected on the per-parent MAE of the `nll.c4` step delta, and reuse that grid point for every other field. The selected points of both model families are recorded in the sidecar |
| Number of trees | Early stopping on the inner score fold after 50 rounds without improvement, maximum 2,000 rounds. Inner folds record `best_iteration`. The refit on the full training side uses `n_estimators = round(mean of best_iteration over the 5 inner folds)`. The two quantile models run their own early stopping on their own objective in the inner folds, with the same grid point as the point model, and refit with the mean of their own best iterations |
| Missing values | Passed as NaN. LightGBM routes missing values natively |
| Categorical encoding | One-hot as in section 3.3. No LightGBM categorical columns, to keep the sklearn fallback identical |
| Compute | CPU. Effect targets: about 1 minute per split including the grid. Full state: 90 targets times 3 models, about 10 to 20 minutes per split. Rollout prediction: seconds |

Parameter mapping for the scikit-learn fallback: `regression_l1` becomes `loss="absolute_error"`. `quantile` with `alpha` becomes `loss="quantile", quantile=alpha`. `num_leaves` becomes `max_leaf_nodes`. `min_child_samples` becomes `min_samples_leaf`. `lambda_l2` becomes `l2_regularization`. `learning_rate` is the same. `n_estimators` becomes `max_iter`. `feature_fraction` becomes `max_features` when the installed version has it, else 1.0 with `feature_fraction_unsupported` recorded in the sidecar. Early stopping in the fallback uses `early_stopping=True` with the inner score fold passed as the validation data through a manual split, and `n_iter_no_change=50`.

### 6.5 Scaling laws

| Item | Specification |
|---|---|
| Code name | Method 5, `scaling_law` |
| Question | What single-action practice achieves. Each law is fitted per method and setting on training-side units |
| Training data | Training-side units with `avail_d_{s}` true for the target text set and `h.tokens_seen` available |
| Covered programs | By `op` sequence: `[quant]` (law Q), `[prune]` (law P), `[prune, quant]` (law PQ), `[prune, train]` with `kind` in `ft`, `lora` (law PR). Every other program is `available = false` (Q7) |
| Intervals | `pred` times `exp(z * s_log)` and `pred` times `exp(-z * s_log)`, where `s_log` is the standard deviation of the log residuals of the fit on the training side and `z` is 1.2816, the 90th percentile of the standard normal distribution. For law P (fitted in raw units) the interval is `pred` plus and minus `z` times the standard deviation of the raw residuals. Law PR uses the log-space rule with `s_log` from its own fit. Law PQ adds the two half widths in quadrature |
| Full state | Not supported. Only the four effect targets |
| Modes | `one_shot` |
| Hyperparameters | None. Parameter bounds are fixed below |
| Compute | CPU, seconds |

The functional forms follow the papers in `docs/related_work.md` section 3. Appendix C records the published form of each law, the form used here and the reason for every difference (Q14).

**Variables.** `N` is `params_exact`. `D` is `h.tokens_seen` (unavailable on SmolLM2 and Qwen3 unless Q6 is switched on, in which case those units become covered). `P` is bits. `s` is sparsity as a number (2:4 is 0.5) and `nm` is 1 for 2:4, else 0. `L0` is the root `nll.c4`. `D_post` is the tokens of the recovery action (`h.tokens_since_parent`). `d` is the effect on the text set.

**Law Q, quantization alone.** Following Kumar et al. (precision scaling laws): `d_Q(N, D, P) = C * D^a / N^b * exp(-P / g)` with `C, a, b, g > 0`. One fit per quantization method (`rtn`, `gptq`), pooling all bit widths of that method. Fitted by least squares on `log d` over units with `d > 0` using `scipy.optimize.curve_fit` with bounds `C` in [1e-12, 1e6], `a, b` in [0, 5], `g` in [0.1, 20]. Units with `d <= 0` are dropped from the fit and counted.

**Law P, pruning alone.** Following Cheng et al. (capability scaling-down laws): `d_P = A(x) * (s / 0.3)^gamma * (1 + k_nm * nm)`. The amplitude is `A(x) = beta_0 + beta_1 z(ln N) + beta_2 z(L0) + beta_3 z(ln D)`. Here `z` standardizes each input by its mean and standard deviation over the training side. One fit per pruning method (`wanda`, `sparsegpt`). `gamma` is chosen from the grid 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0 and `k_nm` from the grid -0.5, -0.25, 0, 0.25, 0.5, 1, 2, 4. For each grid point the four `beta` are fitted by ridge regression with penalty 1e-3 in raw units. The grid point with the lowest training MAE is kept. Parameters: 6.

**Law PR, pruning then recovery.** Following the P^2 law of Chen et al.: `d_PR = d_P * (1 + D_post / B)^(-m)`. `B` is 134,217,728 tokens (the budget-1 run). `m >= 0` is fitted by least squares on `log d` over prune-then-train units, given the fitted `d_P`. `D_post` takes only two values in the data (budget 0.5 and 1), so the scale constant is fixed and only `m` is fitted. One fit per (pruning method, recovery kind). Parameters: 1 per fit. Units with `d <= 0` are dropped from the PR fit and counted, as for law Q. Units whose fitted `d_P` on the training side is not positive are also dropped and counted. If fewer than 10 units remain, the fallback below applies to that (pruning method, recovery kind). At prediction time, when the fitted `d_P <= 0`, the recovery factor is not applied: `pred = d_P` with the law P raw-residual interval, and the row is counted in the sidecar.

**Law PQ, pruning then quantization.** `d_PQ = d_P + d_Q(N, D, P)` with both laws fitted as above and no new parameters. This is the additive null model that the sibling-interaction analysis (section 9.5) tests.

When a fit does not converge or has fewer than 10 training units, the law falls back to the per-setting training mean and the sidecar records `fallback: true` for that law. The sidecar records for every law and fit: the fitted parameters, the number of training units used, the number dropped for `d <= 0`, the number dropped for `d_P <= 0`, the number of score rows predicted without the recovery factor, and the number of distinct `N`, `D`, `P` and `s` values on the training side. On `heldout_size` N has two levels and on `heldout_stage` D has three, so those fits are extrapolations from two or three points.

### 6.6 TabPFN

| Item | Specification |
|---|---|
| Code name | Method 6, `tabpfn` |
| Question | Whether a pretrained tabular foundation model beats trees on the same features |
| Library | `tabpfn` package, pinned at version 10.3.0, class `TabPFNRegressor`, with the TabPFN v2 regressor checkpoint `tabpfn-v2-regressor.ckpt` (the model of the Nature 2025 paper). The weights download from Hugging Face on first use without an account. The config records the package version and the checkpoint name |
| Features | Identical to GBDT (section 3.3), same `state_mode` and `history_mode` |
| Targets | The four effect targets in `one_shot` mode. Full state is not run with TabPFN by default (90 targets would take hours on CPU). Config `tabpfn.full_state: true` enables it |
| Limits | TabPFN v2 is trained for up to 10,000 rows and 500 features. The largest training side is 4,316 units (held-out tiers), 3,943 among the development splits, and the full feature set has 193 columns (202 with history), inside the limits. The package caps CPU runs at 1,000 training rows unless `ignore_pretraining_limits=True` is passed, so the method always passes it. If a future training side exceeds 10,000 rows, the method subsamples to 10,000 with the config seed and reports it |
| Prediction | `predict(X, output_type="quantiles", quantiles=[0.1, 0.5, 0.9])` returns one array per quantile. `pred` is the median, `q10` and `q90` the other two |
| Hyperparameters | `n_estimators` (number of ensemble configurations) in (4, 8), selected by inner cross-validation on `d_c4`. All else default |
| Missing values | Passed as NaN |
| Determinism | `random_state` from the config seed. CPU results are deterministic. GPU results may differ in the last digits |
| Compute | CPU: about 45 seconds per predict call at 4,000 rows and 150 features with one estimator, so about 6 minutes with 8 estimators, per target and fold. GPU: seconds |

### 6.7 Few-shot LLM

| Item | Specification |
|---|---|
| Code name | Method 7, `fewshot_llm` |
| Question | Whether fine-tuning matters. A prompted model with retrieved examples and no gradient updates |
| Model | Config `fewshot.model`: an open model served locally (default `Qwen/Qwen3-8B` through the vLLM or Hugging Face `transformers` libraries) or an API model. The model id, revision and sampling settings go into the prediction file metadata |
| Retrieval of examples | For each score unit, `k = 16` training-side units. Each candidate gets a tier: 1 if it has the same `program_json`, 2 if it has the same last action and the same `size_label`, 3 if it has the same last action, 4 otherwise. Sort candidates by (tier, 0 if the candidate is on the same parent as the score unit else 1, absolute difference of `stage_frac` with NaN treated as 1.0, `unit_id`) and take the first 16. Candidates are training-side units only, so a score unit never appears in a prompt. In `new_programs` and `new_programs_other` the training units on the score unit's own parent are candidates like any other |
| Task statement | "You predict how a program of compression and recovery actions changes the held-out next-token loss of a language model checkpoint. Effects are in nats per token, positive means worse. Answer with one JSON object and nothing else." |
| Output | One JSON object `{"d_c4": float, "d_fwe": float, "d_wiki26": float, "d_wikitext": float, "q10_c4": float, "q90_c4": float}`. Parsed strictly. A parse failure after one retry sets `available` false |
| Intervals | `q10` and `q90` from the model's own answer for `d_c4`. For the other text sets, `pred` plus the global residual percentiles |
| Decoding | Temperature 0, at most 200 new tokens. Variant `fewshot.samples: 10` at temperature 0.7 takes the median and the 10th and 90th percentiles of the samples |
| History | `history_mode` controls whether the stage fraction and tokens seen appear in the prompt |
| Modes | `one_shot` |
| Compute | GPU (one 24 GB GPU for an 8B model) or API. About 4,000 prompts of about 3,000 tokens across the seven development splits (49 to 1,274 per split, 4,021 in all on the main units). The prompt builder and parser are built and tested now against the synthetic fixture. The model is run after the CPU methods |

Prompt layout, in order:

1. System message: the task statement.
2. The model card: the `model` dict as named fields, one per line.
3. The parent record: family, size, stage, stage fraction when history is on, root NLL on the four text sets, then the 8 global and 72 block state fields at 4 significant digits, one per line.
4. The k examples, one line each in the form `program: <program as text>, effect on C4: x.xxx, on FineWeb-Edu: x.xxx, on Wiki26: x.xxx, on WikiText: x.xxx`.
5. The query program as text.
6. The required output format.

Program text: actions joined by " then ", each action as `op method setting` (for example `prune wanda 0.5`, `quant gptq 4 bit`, `train lora rank 16 budget 1`).

The prompt builder writes every prompt to `results/prompts/<split>/<method>/<fold or all>/<unit_id>.txt` so prompts can be reviewed without running the model.

### 6.8 Latent world model

| Item | Specification |
|---|---|
| Code name | Method 8, `latent_wm` |
| Question | Whether LLM pretraining matters. A small transition model trained from scratch on state vectors |
| Architecture | Encoder: MLP from the standardized source feature vector (model, quality, state, compression groups of section 3.3, 105 columns) to a latent of size 64. Action embedding: MLP from the 20-column action encoding (identity and settings of one slot) to 32. Transition: MLP from (latent, action embedding) to the next latent, residual. Decoder: MLP from latent to the 90 standardized state, NLL and accuracy fields with a Gaussian head (mean and log variance per field). Two hidden layers of 256 units, GELU, dropout 0.1 |
| Training | On training transitions. Loss: Gaussian negative log likelihood on available target fields, masked by availability. Multi-step consistency: with probability 0.5 a training example is a two-step sequence and the second step is predicted from the predicted latent. AdamW, learning rate 1e-3, weight decay 1e-4, batch 256, 200 epochs, early stopping on the inner fold loss after 20 epochs without improvement |
| Standardization | Per field, from the training side only. Missing inputs set to 0 after standardization with an indicator per feature group |
| Intervals | Ensemble of 5 members. Member i uses `seed + i` for i in 0 to 4 for `torch.manual_seed` and its numpy generator. `pred` is the ensemble mean of the decoded mean. `q10` and `q90` come from a Gaussian with the mixture variance (mean of variances plus variance of means) |
| Modes | `one_shot` (rollout from the root through the latent), `rollout` (same), `last_step_measured` |
| Hyperparameters | Latent size in (32, 64), hidden in (128, 256), selected on the inner fold `d_c4` MAE |
| Framework | PyTorch, CPU or GPU. The dataset is small (about 4,000 transitions) |
| Compute | CPU: 5 ensemble members times about 3 minutes. GPU: under 1 minute |

This is a simplified offline latent world model. It is deterministic in the latent (no stochastic state), unlike the Dreamer family of latent world models cited in `docs/related_work.md` section 5. The spec names it as such in the tables.

### 6.9 The ForkCast interface

ForkCast is not specified here. It writes prediction files in the format of section 7 under the method name `forkcast`, for any subset of splits, targets and modes. The table code picks them up like any other method. Nothing else is required.

## 7. Prediction file format

### 7.1 Names

| Name space | Values |
|---|---|
| Split | `heldout_seed`, `new_programs`, `new_programs_other`, `heldout_stage`, `heldout_stage_b`, `heldout_size`, `new_family`, `loso`, `sealed_test_A`, `sealed_test_B`, `sealed_test_E` |
| Fold | `all` for single-fold splits. `seed1` to `seed6` for `loso` |
| Method | `parent_copy`, `program_mean`, `action_mean`, `lookup`, `gbdt`, `scaling_law`, `tabpfn`, `fewshot_llm`, `latent_wm`, `forkcast`. Variants append a suffix after a colon, for example `gbdt:reduced`, `gbdt:with_history`, `gbdt:reduced:with_history`, and `<method>:conformal` |
| Target | `d_c4`, `d_fwe`, `d_wiki26`, `d_wikitext`, `state.<field>` for the 80 fields, `nll.c4`, `nll.fwe`, `nll.wiki26`, `nll.wikitext`, `acc.<task>` for the 6 tasks, `runtime.throughput_tok_s`, `runtime.latency_ms_tok`, `runtime.peak_mem_gb` |
| Mode | `one_shot`, `rollout`, `last_step_measured` |

### 7.2 File

Path: `results/predictions/<split>/<method with colons replaced by double underscores>/<fold>.csv`. UTF-8, header row, comma separated, line ending `\n`, NaN written as empty. One row per (unit, target, mode). Rows sorted by (`unit_id`, `target`, `mode`) ascending as strings. Columns in the order below. Floats written with Python `repr` (shortest round-trip form). Booleans written as `true` or `false`.

| Column | Type | Rule |
|---|---|---|
| `unit_id` | string | Score unit id |
| `parent` | string | Parent id |
| `split` | string | Split name |
| `fold` | string | Fold name |
| `method` | string | Method name including variant suffix |
| `target` | string | Target name |
| `mode` | string | Mode name |
| `pred` | float | Point prediction. Empty when `available` is false |
| `q10` | float | 10th percentile. Empty when unavailable |
| `q90` | float | 90th percentile. Empty when unavailable |
| `available` | bool | `true` only if `pred`, `q10` and `q90` are all finite |
| `n_train` | int | Number of training rows the prediction rests on. For lookup and program mean the number of matched units. Zero when not meaningful |

Widening rule, applied by every method before writing: `q10 = min(q10, pred)` and `q90 = max(q90, pred)`. The number of widened rows per target goes into the sidecar under `widened`. A row is unavailable only when `pred` is not finite or no interval can be formed.

Sidecar `<fold>.meta.json` has these keys. Provenance: `method`, `split`, `fold`, `config` (the resolved method config), `config_hash`, `label_version`, `registry_sha256` (both files), `splits_manifest_hash`, `unit_table_hash`, `git_commit`, `package_versions`, `seed`. Run: `started_utc`, `finished_utc`, `wall_seconds`, `compute` (`cpu` or `gpu` with the device name). Method state: `selected_hyperparameters`, `residual_q10`, `residual_q90`, `widened`, `coverage` (rows available by target and mode).

`unit_table_hash` is the SHA256 of the CSV copy of the unit table written with rows sorted by `unit_id`, columns in the order of section 3.1 and floats by `repr`. `config_hash` is the SHA256 of the resolved config serialized as in section 4.7.

Prediction files live at these fixed paths. The config hash is recorded in the sidecar, not in the path. A method rerun with a different config overwrites the file and the sidecar. Tables read whatever file is present and record the sidecar's `config_hash` in the table CSV.

### 7.3 Validation and optional conformal adjustment

The score module validates every file before use. The (unit, target, mode) rows must cover exactly the score units of the split for every target and mode the method declares, with no duplicates and no unknown ids. A failed validation is an error, not a warning.

Optional conformal adjustment (Q9, config `intervals.conformal: true`, off by default). The calibration scores are computed on the training side with the inner folds of section 4.6. For every inner fold, the method is fitted on the other inner folds with the selected configuration and predicts the held-out inner fold. This gives out-of-fold `pred`, `q10` and `q90` for every training-side unit where the method is available. The nonconformity score of a unit is `max(q10 - d, d - q90)`. No parent is removed from the final refit, so the raw and the adjusted files have identical `pred` and `n_train`. With n scores sorted as `s_(1) <= ... <= s_(n)`, the adjustment is `s_(ceil(0.8 * (n + 1)))`, or `s_(n)` when the index exceeds n. Then `q10 := q10 - s` and `q90 := q90 + s` on every score-side row, followed by the widening rule of section 7.2. The adjustment is computed once per method, split, fold, target and mode. Fewer than 4 scores skips the adjustment, recorded in the sidecar as `conformal_skipped`. The sidecar records `conformal_s` and `conformal_n`. The coverage guarantee is marginal over calibration units and is not a per-parent guarantee. Both the raw and the adjusted files are kept, with the suffix `:conformal` on the method name.

## 8. Metrics

All metrics are defined for one target (default `d_c4`) and one mode (default `one_shot`). `mu_i` is the prediction for unit i, `d_i` the measured effect, `lo_i` and `hi_i` the interval. Unavailable rows are skipped. Every reported metric states `n_units`, `n_parents` and, for ranking metrics, `n_sets`.

### 8.1 Per-parent aggregation and intervals

For a metric M defined on a set of units, compute M on the units of each parent, then take the unweighted mean over parents. The 95 percent confidence interval is the percentile bootstrap over parents. With `rng = numpy.random.default_rng(0)` and parents in sorted id order, draw `idx = rng.integers(0, n_parents, size=(2000, n_parents))`. Recompute the mean for each row of `idx`. Take the 2.5th and 97.5th percentiles with `numpy.percentile(..., method="linear")`. Paired comparison between two methods: the same bootstrap of the per-parent difference on the same units, reported as the interval of the difference. A parent with no unit that has both an available prediction and a measured value contributes no value to that cell. `n_parents` counts the parents that do and may differ across cells of one row. A bootstrap interval is reported only when the cell has at least 6 parents with a value. Otherwise `ci_low` and `ci_high` are left empty and the cell's `status` is `too_few_parents`.

### 8.2 Error metrics

| Metric | Formula per parent | Notes |
|---|---|---|
| Effect MAE | `mean_i |mu_i - d_i|` | Main metric. Nats per token |
| Effect RMSE | `sqrt(mean_i (mu_i - d_i)^2)` | Secondary |
| Skill versus parent copy | `1 - MAE_method / MAE_parent_copy` on the same units | Dimensionless. 1 is perfect, 0 is no better than copying, negative is worse |
| Noise ratio | `nf / MAE_method`, where `nf` is the mean of `tau_tie(parent, s)` over the same parents | `nf` is the error of a replicate measurement used as the prediction. A ratio of 1 means the method is as accurate as a second measurement. The ratio can exceed 1, because a predictor of the true expected effect has an error below `nf` |

### 8.3 Candidate sets and ranking metrics

A candidate set is the set of main score units on one parent with the same `target_key` (final sparsity and final bits). Candidate sets are formed once per table on the main score units, independent of any method. A full-coverage method is scored on every set. A partial-coverage method is scored on the subset of each set where it is available. The set is kept for that method only if the subset still has 3 or more units, and its two cells (the method, and `parent_copy` on the same subsets) report the resulting `n_sets`. Paired comparisons between two methods use the sets where both are available with 3 or more units and report that `n_sets`. Sets with fewer than 3 units are dropped (Q3) and counted in `n_sets_dropped`. Reason for the minimum: with 2 units Kendall tau is either 1 or -1 and top-1 is correct with probability one half under a random prediction, so the metrics carry almost no information and inflate the variance. With 3 or more units every metric has a non-trivial range. The dropped sets of size 2 are reported in a separate row. Each cell reports `n_sets`.

Per set, with `mu` and `d` restricted to the set and `n` its size:

| Metric | Formula | Notes |
|---|---|---|
| Sibling MAE | `mean_i |(mu_i - mean(mu)) - (d_i - mean(d))|` | Offset-invariant error |
| Kendall tau | Kendall tau-b, the tie-corrected rank correlation, over the `n (n - 1) / 2` pairs: `(P - Q) / sqrt((P + Q + T) (P + Q + U))` with P concordant pairs, Q discordant pairs, T pairs tied only in the measured values, U pairs tied only in the predictions. Measured pairs with `|d_i - d_j| < tau_tie(parent, s)` count as tied. Predicted pairs are tied only if equal | Undefined (NaN, skipped) when all measured pairs are tied or all predictions are equal |
| Top-1 | 1 if `d(argmin mu) <= min(d) + tau_tie(parent, s)`, else 0. If m units share the minimum `mu`, top-1 is the fraction of those m units whose `d` is within `tau_tie` of `min(d)` | A predicted best within the noise of the measured best counts |
| Regret at 1 | `d(argmin mu) - min(d)`. With m tied minima, the mean of their regrets | Nats per token. Zero when the best is picked |
| Regret at k (k = 3) | `min over the k units with the lowest mu of d` minus `min(d)`. Ties at the k-th position are resolved by the expectation over a uniform choice among the tied units | Only for sets with `n > k`. Sets with `n <= k` are skipped for this metric and counted |
| 80 percent coverage | `mean_i 1[lo_i <= d_i <= hi_i]` | Over all main score units of the parent with an available prediction, whether or not they belong to a candidate set |
| Mean interval width | `mean_i (hi_i - lo_i)` | Nats per token, same units as coverage. Reported next to coverage, never alone |

Per parent: mean over the parent's sets (coverage and width over units). Then the per-parent average of section 8.1.

### 8.4 Ties

`tau_tie(parent, s)` comes from section 5.6, for the text set of the target under evaluation. It applies to Kendall tau and top-1 only.

### 8.5 Tail strata

Effects are heavy-tailed: the largest 10 percent of |d_c4| carry 44 percent of the total. Every error metric is also reported by stratum of the measured effect. Strata on `|d|` are left-closed and right-open: `[0, 0.05)`, `[0.05, 0.2)`, `[0.2, 0.5)`, `[0.5, 1)`, `[1, inf)` nats per token. A further stratum holds the top 10 percent of `|d|`, with the threshold at the 90th percentile of `|d|` over the main score units of the split (pooled over folds for `loso`), computed once and recorded in the table CSV. Strata are formed on measured values, so they are the same for every method. The skill score of 8.2 is reported per stratum.

### 8.6 Order effect and sibling interaction

| Quantity | Formula | Availability |
|---|---|---|
| Order effect `Omega_{A,B}` | `d(A then B) - d(B then A)` on the same parent, both units labelled | 59 pairs on 20 parents. 57 are prune and train, 2 are three-action programs with the same action multiset |
| Sibling interaction `I_{A,B}` | `d(A then B) - d(A) - d(B)` on the same parent, all three units labelled | Triples by (first op, second op): prune then quant 172, prune then train 242, train then quant 208, train then prune 143, plus 153 with a cpt action |

A pair is two labelled units on one parent whose programs have the same multiset of canonical action JSON strings in a different order. `A then B` is the unit with the lexicographically smaller `program_json`, except in the row "prune then train versus train then prune", where Omega is oriented as `d(prune first) - d(train first)`.

Measured values are summarized by mean, median, mean absolute value, the share above noise, and by stage and size. The share above noise is the share with `|Omega| > tau_90(parent, s)` for order effects and `|I| > tau_90_triple(parent, s)` for interactions (section 5.6), reported next to the 10 percent share expected under pure noise. Omega is a difference of two independent measurements of the same root, so its noise has the distribution of a replicate difference. I combines three independent measurements, so its null is the resampled triple of section 5.6. The share above noise replaces a t-test because the noise distribution is measured directly. Predicted versions use a method's predictions for every term and report the MAE against the measured quantity and the sign agreement rate.

### 8.7 Full-state error

For a field f with replicate noise `sigma_f` (section 5.4), unit i with available prediction and measurement:

- Standardized error: `e_{f,i} = |mu_{f,i} - s_{f,i}| / sigma_f`.
- Per field, per parent: `mean_i e_{f,i}`, then averaged over parents.
- Field groups: `quality` (8 global state fields), `weights` (`w_*` block fields, 40), `activations` (`act_*`, 16), `gradients` (`grad_ratio`, 8), `sparsity` (`sparsity.*`, 8), `nll` (4), `downstream` (6), `runtime` (3, unavailable).
- Group error: median over the fields of the group of the per-field averaged error.
- Skill versus parent copy per group: `1 - group_error_method / group_error_parent_copy`.
- A field with unavailable `sigma_f` is skipped and counted.

### 8.8 Markov test statistics

Auxiliary LightGBM models in this section use the fixed parameters of section 6.4 with `num_leaves 15`, `learning_rate 0.05`, `min_child_samples 20`, `n_estimators 300` and no early stopping. The out-of-fold coefficient of determination is `R^2 = 1 - sum (r - r_hat)^2 / sum (r - mean(r))^2` over predictions for each fold made by the model fitted on the other folds. The MAE reduction is `mean |r| - mean |r - r_hat|`.

| Test | Statistic |
|---|---|
| History ablation | Effect MAE of `gbdt` with versus without history features, same units, paired bootstrap of the difference (section 9.4 gives the reading rule) |
| Reduced state | The same 2 by 2 with `state_mode: reduced` |
| Residual test | On score units: residual `r_i = mu_i - d_i` of the history-free model. Fit an auxiliary model from the history fields (`h.stage_frac`, `h.tokens_seen`, `h.current_lr`) to `r_i` under 5-fold cross-validation grouped by parent (the fold rule of section 4.6). Report the out-of-fold R^2 and the MAE reduction, against the noise floor |
| Matched states | Pairs of transitions with the same canonical action and different source nodes (different parents allowed). The full-state distance uses the 80 state fields and the 4 NLL fields. Downstream accuracies are excluded because they are absent on internal nodes. Standardize each field by its mean and standard deviation over all transitions in the test. A field that is NaN on either side is excluded from that pair's distance, and the distance is divided by the number of fields used. A pair with fewer than 60 usable fields is dropped and counted. Matched pairs are the lowest 5 percent of distances among all pairs with that action. Report mean `|d_step_i - d_step_j|` for matched pairs against `sqrt(2)` times the split noise floor and against the mean over 10,000 random pairs with the same action drawn with `numpy.random.default_rng(0)`. Computed for the full state and, separately, the reduced state |
| History from state | Auxiliary models to `h.stage_frac`, log10 `h.tokens_seen` and log10 `h.current_lr`, 5-fold grouped by parent, Pythia only. Fitted first from the root state only (the state the one-shot models of T4a read) and, as a second row, from roots and nodes. Computed from the full state and, separately, from the reduced state of section 3.3. Report out-of-fold R^2 and MAE against predicting the mean |

## 9. Tables, in build order

Every table is produced by one command (section 12) from the prediction files and the unit table. Each table is written as `results/tables/<file name>.csv` (long format: one row per cell with `value`, `ci_low`, `ci_high`, `n_units`, `n_parents`, `n_sets`, `coverage`, `config_hash`, `status`) and `results/tables/<file name>.md` (the rendered shell below). Each table CSV has a sidecar `<file name>.meta.json` with the provenance keys of section 7.2 plus `label_version` and the list of prediction-file `config_hash` values it read. Cells that no method or data can fill today are rendered as `n/a` with the reason in `status` (`ok`, `no_method_output`, `no_data`, `insufficient_sets`, `too_few_parents`, `sealed`).

Build order, dependencies and file names:

| Step | Table | File name | Needs |
|---|---|---|---|
| 0 | Unit table and transition table | `results/data/unit_table`, `results/data/transition_table` | Loader |
| 1 | T1 dataset summary, T1b noise floor | `T1_dataset_summary`, `T1b_noise_floor` | Step 0 |
| 2 | T2 label accuracy (main result) | `T2_label_accuracy` | Steps 0, 1 and the prediction files |
| 3 | T3 program ranking | `T3_ranking` | Step 2 |
| 4 | T4 Markov tests | `T4a_history_ablation`, `T4b_residual`, `T4c_matched_states`, `T4d_history_from_state` | Step 2, the `gbdt` variants |
| 5 | T5 order effects, T5b sibling interactions | `T5_order_effects`, `T5b_interactions` | Step 0, then step 2 for the predicted columns |
| 6 | T6 rollout versus one-shot | `T6_rollout` | Step 2, the one-step `gbdt` models |
| 7 | T7 full-state prediction | `T7_full_state` | Step 2, the full-state `gbdt` |
| 8 | T8 error breakdown | `T8_breakdown` | Steps 2 and 3 |

Two rules apply to every table that compares methods.

- **Full-coverage methods** are `parent_copy`, `action_mean`, `gbdt`, `tabpfn`, `latent_wm` and `forkcast`. Their cells are computed on all main score units of the split. Every row of their files must be available. A file with any unavailable main-unit row is reported with its coverage and excluded from paired comparisons.
- **Partial-coverage methods** are `program_mean`, `lookup`, `scaling_law` and `fewshot_llm`. Each gets two cells: its metric on its covered units with the coverage `n_available / n_score`, and `parent_copy` on the same covered units for reference.

### 9.0 Step 0. Unit table and transition table

Purpose: the single source of every later step. Schemas in section 3. Command `forkcast-eval build-tables`. Output `results/data/unit_table.parquet`, `results/data/transition_table.parquet`, CSV copies, and `results/data/build_report.json` with every integer count of Appendix A.1 and A.2 recomputed. The split counts of Appendix A.2b are checked by `forkcast-eval build-splits`. The build fails if any of those counts differs from Appendix A unless the config sets `registry.allow_count_drift: true`. The values of Appendix A.3 and A.5 are checked by the real-data tests of section 14 only. Filled today: everything except the runtime columns. CPU, under 2 minutes.

### 9.1 Step 1. Dataset summary and noise floor

**T1 dataset summary.** Purpose: state what the evaluation rests on. One row per split and fold. Columns: training units, score units, main units, cpt units excluded, units without labels, candidate sets of size 3 or more, units in those sets, swapped-order pairs, sibling triples, units with `last_step_measured` unavailable, replicate pairs on the score parents, noise floor of the split (section 5.6). A header block precedes the rows. It holds the registry hashes, the label version, the parents with folders, the labelled units by split, the program length histogram, the last-action histogram and the state field count. It also notes that runtime fields are absent and the 429-column vector does not exist, and lists the unavailable fields with their counts.

**T1b noise floor.** Purpose: the reference that every error is compared with.

| Stratum | Pairs | Mean absolute difference, per parent | Mean absolute difference, pooled | Median absolute difference | Measurement standard deviation | Seed spread (reference) |
|---|---|---|---|---|---|---|
| All | | | | | | |
| By size: 70m, 160m, 410m, 135m | | | | | | |
| By stage: 4k, 16k, 64k, 100k, 120k, 143k, final | | | | | | |
| By last op: prune, quant, train | | | | | | |
| By last method | | | | | | |
| By length 1 to 4 | | | | | | |
| By effect decile | | | | | | |

The four statistic columns are `nf_mae`, `nf_mae_pooled`, `nf_median` and `nf_sd` of section 5.2. Procedure: section 5. One table per text set, `d_c4` first. Filled today. CPU, seconds.

### 9.2 Step 2. Label accuracy

Purpose: how well each method predicts the effect of a program on held-out parents and programs. This is the main result.

| Method | Held-out seed | Leave one seed out | New programs, seen | New programs, new | Held-out stage | Held-out size | New family |
|---|---|---|---|---|---|---|---|
| noise floor | | | | | | | |
| parent_copy | | | | | | | |
| program_mean | | | | | | | |
| action_mean | | | | | | | |
| lookup (coverage) | | | | | | | |
| gbdt (own and parent_copy on lookup units) | | | | | | | | | | | | | | |
| scaling_law (coverage) | | | | | | | |
| tabpfn | | | | | | | |
| fewshot_llm | | | | | | | |
| latent_wm | | | | | | | |
| forkcast | | | | | | | |

Each partial-coverage row (`program_mean`, `lookup`, `scaling_law`, `fewshot_llm`) is followed by a row `parent_copy on <method> units` as required by the coverage rules above. The columns are the splits `heldout_seed`, `loso`, `new_programs` (two strata), `heldout_stage`, `heldout_size` and `new_family`. Cell: per-parent effect MAE on `d_c4`, `one_shot` mode, with the 95 percent bootstrap interval, on the main units. The noise floor row is the split noise floor of section 5.6. Its interval is the pair bootstrap of section 5.6, labelled as such.

Procedure.

1. For each split, load every prediction file present under `results/predictions/<split>/`.
2. Validate (section 7.3). Restrict to `target == d_c4`, `mode == one_shot`, main units.
3. Compute the per-parent MAE and bootstrap (sections 8.1 and 8.2), with the coverage rules at the top of section 9.
4. For `loso`, average the six folds, bootstrap over the 108 pooled parents.
5. Write a second block for the other three text sets, a third for the cpt units, a fourth for `heldout_stage_b` and `new_programs_other`, and a fifth with the skill versus parent copy.

Fill order: the held-out seed column with methods 1 to 5 first. Then `loso`, then the other columns. Methods 6 to 8 and `forkcast` later. CPU for methods 1 to 6.

### 9.3 Step 3. Program ranking

Purpose: whether a method chooses the best program for a compression target.

| Method | Sibling MAE | Kendall tau | Top-1 | Regret at 1 | Regret at 3 | 80 percent coverage | Interval width |
|---|---|---|---|---|---|---|---|
| noise floor | | | | | | n/a | n/a |
| chance (`parent_copy`) | `mean_i |d_i - mean(d)|` per set | n/a (all predictions equal) | fraction of the set with `d <= min(d) + tau_tie` (equals 1/n only when no other unit is within `tau_tie` of `min(d)`) | `mean(d) - min(d)` | expectation of `min(d)` over a uniform random k-subset, minus `min(d)` | from the 6.1 intervals | from the 6.1 intervals |
| every method of section 6 | | | | | | | |

One table per split. Cells follow section 8.3. Each cell states `n_sets`. A sensitivity block repeats Kendall tau and top-1 for every method with `tau_tie_low` and `tau_tie_high` in place of `tau_tie`, and reports the share of within-set measured pairs counted as tied under each threshold. The chance row is `parent_copy`. It predicts the same value for every candidate. Its sibling MAE therefore equals the mean absolute deviation of the measured effects within the set, `mean_i |d_i - mean(d)|`, its Kendall tau is undefined, and its top-1 and regret are the expectation under the tie rule of section 8.3. Regret at k is reported only over sets with more than k units, with the count. Filled today for methods 1 to 5 once step 2 files exist. The `new_programs` table has at most 3 sets and is reported for completeness.

### 9.4 Step 4. Markov tests

Purpose: whether the checkpoint-only state carries what the next state depends on.

**T4a history ablation, 2 by 2.** Method `gbdt`, split `heldout_seed` (and `loso`), target `d_c4`.

| State | Without history | With history | Gap, with minus without, paired confidence interval |
|---|---|---|---|
| Full state | `gbdt` | `gbdt:with_history` | |
| Reduced state | `gbdt:reduced` | `gbdt:reduced:with_history` | |
| Noise floor | | | |
| Lookup (history only) | n/a | `lookup` on its covered units | |

Reading rule. A gap above its paired bootstrap interval is evidence against the Markov hypothesis for the state in that row. A gap inside the interval is evidence for it only where T4d shows that the history fields are not recoverable from that state. In this data the parent-level history fields are functions of (size, stage) (section 3.4), and `params_exact` with the root C4 NLL identifies stages 4k and 16k at every size with no overlap across seeds 1 to 6, while 64k and later overlap at 70M and 160M (section 0.2). Every T4a and T4b cell is therefore reported twice: pooled, and per `stage` stratum of the score parents, next to the T4d out-of-fold MAE of `stage_frac` on the roots of the same stratum. Strata whose T4d MAE is below half the spacing to the nearest stage (0.042 in `stage_frac` for 4k to 16k) are marked `history recoverable` and do not count as evidence for the hypothesis. The gap is judged by its paired bootstrap interval (section 8.1). The noise floor row is shown for scale only and is not a threshold for the gap. The `heldout_stage`, `heldout_size` and `new_family` splits are added as further blocks, to check whether the gap changes when the history values of the score parents lie outside the training range.

**T4b residual test.** Out-of-fold R^2 and MAE reduction when history predicts the residuals of the history-free `gbdt` (section 8.8), on `heldout_seed` and `loso` score units, for full and reduced state.

**T4c matched states.** Mean `|d_step_i - d_step_j|` for matched pairs against random pairs and `sqrt(2)` times the split noise floor, by action type, for full and reduced state distances. Uses transitions on all labelled training-side and score-side units of `heldout_seed`. Reports the number of matched pairs.

**T4d history from state.** Out-of-fold R^2 and MAE for predicting `stage_frac`, log tokens seen and log current learning rate from the full state and from the reduced state, Pythia parents only, grouped by parent.

Filled today: all four, since they need only `gbdt` and the unit and transition tables. CPU, about 10 minutes.

### 9.5 Step 5. Order effects and sibling interactions

**T5 order effects, measured.**

| Pair of action types | Pairs | Mean Omega | Median | Mean absolute | Share above noise | Share where the milder step first is better |
|---|---|---|---|---|---|---|
| prune then train versus train then prune | 57 | | | | | |
| prune then quant versus quant then prune | 0 | empty by construction: no program quantizes before another action | | | | |
| other (same multiset, three actions) | 2 | | | | | |

"Milder step first" is defined by the single-action effects on the same parent when both exist: the action with the smaller single-action `d_c4` is the milder one. Rows are added by stage and by size. The same table is produced from the predictions of the best benchmark method, with the MAE of the predicted Omega and the sign agreement rate. The best method is the full-coverage method with the lowest `loso` MAE, and it is reported on `heldout_seed`. If `loso` is unavailable, the selection split is named in the table and the selection is noted as made on the scored split.

**T5b sibling interactions, measured.**

| First action type | Second action type | Triples | Mean I | Median | Mean absolute | Share above noise |
|---|---|---|---|---|---|---|
| prune | quant | 172 | | | | |
| prune | train | 242 | | | | |
| train | quant | 208 | | | | |
| train | prune | 143 | | | | |
| cpt rows | | 153 | separate block | | | |

Then the same from the best benchmark's predictions, and the additive null model `d(A) + d(B)` as a reference predictor of `d(A then B)`. Rows by method pair (for example Wanda 50 then GPTQ 4). Filled today for the measured columns. Predicted columns after step 2.

### 9.6 Step 6. Rollout versus one-shot

Purpose: whether predicting step by step beats predicting the endpoint directly, and how much is lost by not knowing the intermediate state. Method `gbdt`, split `heldout_seed` (then `loso`), target `d_c4`.

| Program length | Units | One-shot | Rollout | Last step from measured state | Noise floor |
|---|---|---|---|---|---|
| 1 | | one-shot model | one-step model, equals the last-step cell | equals the rollout cell | |
| 2 | | | | | |
| 3 | | | | | |
| 4 | | | | | |

Cell: per-parent MAE with the bootstrap interval. The noise floor column is the split noise floor over the parents in the row. The last-step column uses only units with `avail_last_step_measured` true and reports the count. For length 1 the three modes read the same feature vector (root state, slot 1, one-action program summary). The one-shot model is fitted on training-side units of every length. The one-step model is fitted on training transitions, including edges into internal nodes and edges from measured sources at depth 2 or more. The one-shot cell therefore differs from the other two. Rollout and last step from measured state apply the same one-step model to the same measured root and give identical rows for length 1. The one-shot minus rollout difference at length 1 is reported as the cost of the step-wise parametrization. For `parent_copy` the three cells are identical. A further block reports the cumulative state error after each rollout step (standardized full-state error of section 8.7 at steps 1 to 3, non-quantized nodes). Filled today. CPU, minutes.

### 9.7 Step 7. Full-state prediction

Purpose: how well the full next state is predicted, in addition to the loss. Method `gbdt`, mode `one_shot` from the root, split `heldout_seed`, non-quantized endpoints for state fields.

| Field group | Fields | Parent copy error | Gradient-boosted trees error | Skill versus copy | Fields skipped |
|---|---|---|---|---|---|
| quality | 8 | | | | |
| weights | 40 | | | | |
| activations | 16 | | | | |
| gradients | 8 | | | | |
| sparsity | 8 | | | | |
| nll | 4 | | | | |
| downstream | 6 | | | | |
| runtime | 3 | n/a | n/a | n/a | 3, no data |

Errors are standardized by replicate noise (section 8.7). A per-field CSV accompanies the group table. The sparsity group is deterministic given the program for pruned nodes, so a method that fills it by rule scores near zero error. Filled today except the runtime row. CPU, 20 minutes for the full-state models.

### 9.8 Step 8. Error breakdown

Purpose: the error of each method by stratum. For each method with a held-out seed file and for `loso`:

| Stratum | Units | Noise floor | parent_copy | program_mean | lookup | gbdt | other methods |
|---|---|---|---|---|---|---|---|
| Last action type: prune, quant, train | | | | | | | |
| Last method: wanda, sparsegpt, rtn, gptq, ft, lora | | | | | | | |
| Size: 70m, 160m, 410m | | | | | | | |
| Stage: 4k to 143k | | | | | | | |
| Length: 1 to 4 | | | | | | | |
| Effect stratum (section 8.5) | | | | | | | |
| Top 10 percent of effects | | | | | | | |

Two versions: effect MAE, and skill versus parent copy. Per-parent averaging within each stratum, so a stratum with one unit per parent is still a mean over parents. On `heldout_seed` the stage strata hold 3 parents and the size strata 6, so stage rows carry no interval in that column. The `loso` version has 18 parents per stage and is the column to read intervals from. The noise floor column is the mean of `tau_tie` over the parents present in the stratum. Filled today for methods 1 to 5.

## 10. Placeholder policy and synthetic fixture

### 10.1 Placeholder policy

- Unavailable values are NaN. Every value column has a companion `avail_*` boolean or is covered by a group flag named in section 3.
- No module fills a gap with a constant, a mean, or an interpolation. The one exception is inside the latent world model's input standardization, where a missing feature becomes 0 with an indicator column, and this never produces a label.
- Every metric skips unavailable rows and reports `n_units`, `n_parents`, `n_sets` and `coverage` for the cell.
- The gaps known today and their handling:

| Gap | Handling |
|---|---|
| No runtime fields | Columns exist, all NaN, flags false. The runtime row of T7 shows `n/a`. When the fields arrive, the loader maps them to `rt0.*` and `rtn.*` and nothing else changes |
| No state on quantized nodes | `avail_sn` false. T7 uses non-quantized endpoints. Rollout stops predicting state after quantization |
| No quantize-before-prune programs | T5 has the row with zero pairs and the reason |
| Continue-training labels run at the full peak learning rate | Tagged `cpt`, separate row, switch `include_cpt` |
| 1,477 train and val units without labels | Rows present, labels unavailable. They are all magnitude pruning. When v3 labels arrive under another label version, the loader is pointed at that version by `labels.version` and the same code runs |
| Held-out tiers | Behind the unseal switch, sections 2.5 and 4.5 |
| Tokens seen for SmolLM2 and Qwen3 | Unavailable, or published totals with a source flag (Q6) |

### 10.2 Synthetic fixture

Path `tests/fixtures/synthetic/`. Built by `tests/fixtures/make_synthetic.py` with seed 0 and committed, so tests do not depend on the generator. It mirrors the real layout exactly: `plan/parents.json`, `splits/units.jsonl`, `splits/nodes.jsonl`, `splits/SHA256`, `v2/nodes/<parent>/...`, and a `sealed/` folder with the same layout for the unseal tests.

| Element | Specification |
|---|---|
| Parents | 9: a fake family `fakeia` with sizes 10M and 20M, seeds 1 and 2, stages `step100` and `step200` (so size, seed and stage splits all have both sides), plus one `otherfam` parent with stage `final`, `params` 1.0e7 and `size_label` `10m`. The `fakeia` schedule constants are in section 3.4 |
| Programs per parent | The 12 anchor programs of Appendix A.4, plus the programs listed below |
| Extra programs | One quantize-then-prune program (`rtn 4 then wanda 0.5`). One swapped pair (`wanda 0.5 then lora 16` and `lora 16 then wanda 0.5`). One `cpt` program. One magnitude program without labels. One sealed `test_A` program whose endpoint folder exists with `visible` false. One `test_E` program with no folder |
| Replicates | Every node of seed 1 |
| Labels | Every field filled, including `state` on quantized nodes and the three runtime fields on every node, so that the code path for complete data is exercised. Values come from a simple generative rule: `d` is a deterministic function of size, stage, action and a seed-dependent noise, so that `program_mean` and `lookup` have known closed-form outputs that the tests assert |
| `nll_rows` | 8 rows per text set, aligned, whose mean equals the stored mean |
| Edge cases | One unit whose program passes through the sealed node. One parent with a candidate set of size 2 and one of size 4 with a measured tie inside `tau_tie`. The sealed unit's label columns are NaN in the unit table although its folder exists |

The fixture never enters any reported result. Reported results are the files under the default `results.root` of `results/`. The CLI refuses a config whose data root is under `tests/` when `results.root` is the default or any path under the repo `results/` folder. A fixture run must set `results.root` to a directory outside `results/` and `registry.allow_count_drift: true`, because the fixture counts never match Appendix A (section 9.0). The build report of a fixture run records `fixture: true`.

## 11. Repo layout

```
forkcast_eval/                 Python package
  __init__.py
  config.py                    load and validate YAML, resolve defaults, hash the config
  registry.py                  read parents.json, units.jsonl, nodes.jsonl, check SHA256
  loader.py                    read v2 folders, labels.json, node.json, nll_rows, probe_per_block
  sealed.py                    the only module that may touch data/forkcast_db_sealed
  tree.py                      reconstruct trees from unit paths, consistency check with node.json
  tables_build.py              unit table and transition table (section 3)
  history.py                   history fields (section 3.4)
  features.py                  feature vector (section 3.3)
  splits.py                    splits, folds, training-target rule, manifest (section 4)
  noise.py                     noise floor, field noise, tie threshold (section 5)
  predictions.py               PredictionFrame, file IO, validation, conformal option (section 7)
  metrics.py                   every metric of section 8
  bootstrap.py                 per-parent aggregation and bootstrap
  methods/
    base.py                    Method interface
    trivial.py                 parent_copy, program_mean, action_mean, lookup
    gbdt.py
    scaling_law.py
    tabpfn_method.py
    fewshot_llm.py             prompt builder, parser, model client
    latent_wm.py
  analyses/
    markov.py                  residual test, matched states, history from state
    order_effects.py
    interactions.py
    rollout.py
    full_state.py
    breakdown.py
  tables/
    t1_summary.py ... t8_breakdown.py
    render.py                  CSV and Markdown writers
  cli.py                       forkcast-eval entry point
configs/
  default.yaml                 data root, results.root, label version, seeds, exclusions, history schedules
  splits.yaml                  split definitions as data, including the Q1 variant
  methods/<name>.yaml          one per method, with the grid
  tables.yaml                  which methods and splits each table includes
scripts/
  00_build_tables.sh ... 08_breakdown.sh    one shell script per step, calling the CLI
  run_cpu_methods.sh           methods 1 to 6 on every development split
  verify_counts.py             prints every row of Appendix A and exits with an error on any difference
tests/
  fixtures/synthetic/          section 10.2
  fixtures/make_synthetic.py
  test_registry.py, test_loader.py, test_tree.py, test_tables_build.py, test_history.py,
  test_features.py, test_splits.py, test_noise.py, test_predictions.py, test_metrics.py,
  test_methods_trivial.py, test_methods_gbdt.py, test_scaling_law.py, test_fewshot_prompt.py,
  test_tables.py, test_sealed.py, test_no_v1.py, test_end_to_end.py
results/                       written by the code, excluded from git except results/tables/*.md
  data/  predictions/  noise/  tables/  prompts/  logs/
docs/
  evaluation_spec.md           this document
  evaluation_build_prompt.md   the prompt that drives the build
```

Dependencies (installed into `forkworld` only): `numpy`, `pandas`, `pyarrow`, `scipy`, `scikit-learn`, `lightgbm` (from conda-forge), `pyyaml`, `pytest`, `tabulate`. Later and optional: `tabpfn` 10.3.0, `torch`, `transformers` or `vllm` or an API client for the few-shot method. `pip freeze` is written to `results/logs/environment.txt` on every run.

## 12. Reproducibility

- Every prediction file and table CSV carries the registry hashes, the label version, the unit table hash, the splits manifest hash, the config hash, the git commit, the package versions, the seed and the wall time. Hash definitions are in sections 4.7 and 7.2.
- Every output path in this document that starts with `results/` is relative to the config key `results.root`. The default is `results/` at the repo root.
- One global seed in `configs/default.yaml` (default 0). Every method derives its own generator from it. The bootstrap uses seed 0 independent of the method.
- Configs are YAML. A run resolves the full config and writes it next to its outputs. A table is regenerated by one command with no arguments other than the config path and the table name:

```
forkcast-eval build-tables   --config configs/default.yaml
forkcast-eval build-splits   --config configs/default.yaml
forkcast-eval noise          --config configs/default.yaml
forkcast-eval fit-predict    --config configs/default.yaml --method gbdt --split heldout_seed
forkcast-eval fit-predict    --config configs/default.yaml --method gbdt:reduced:with_history --split loso
forkcast-eval table          --config configs/default.yaml --table T2
forkcast-eval all-cpu        --config configs/default.yaml
```

- `--method` accepts the full variant name. The suffixes map to the `state_mode` and `history_mode` overrides of section 3.3.
- `all-cpu` runs steps 0 to 8 for methods 1 to 6 on every development split and fold and writes every table. It is the acceptance test of the build.
- Prediction files and tables live at the fixed paths of sections 7.2 and 9. Rerunning overwrites them and their sidecars.
- The data folders are read-only to the code. A test asserts that no module opens any file under `data/` for writing.

## 13. Compute tags and run times

Run times are for an Apple M3 Max with 16 cores and 64 GB and the full visible data. They are estimates to be confirmed by the first run and recorded in `results/logs/timing.csv`.

| Step | Compute | Estimated time |
|---|---|---|
| 0 Build tables (reads 7,438 folders and 29,752 `.npy` files) | CPU | 1 to 2 minutes |
| 1 Noise floor and summary | CPU | under 1 minute |
| 2 Methods 1 to 3, all splits and folds | CPU | under 1 minute |
| 2 Method 4 GBDT, effect targets, all splits and folds, with the grid | CPU | 15 to 30 minutes |
| 2 Method 5 scaling laws | CPU | 1 minute |
| 2 Method 6 TabPFN, effect targets, all splits and folds | CPU 2 to 4 hours, GPU 5 minutes | |
| 2 Method 7 few-shot LLM | GPU or API | About 4,000 prompts across the seven development splits. Several hours on one 24 GB GPU. The time depends on the model |
| 2 Method 8 latent world model | CPU 30 minutes, GPU 5 minutes | per split |
| 3 Ranking table | CPU | seconds |
| 4 Markov tests (4 GBDT variants plus residual and history models) | CPU | 10 to 20 minutes |
| 5 Order and interaction tables | CPU | seconds |
| 6 Rollout (one-step GBDT, 90 fields times 3 quantile models) | CPU | 20 to 40 minutes |
| 7 Full state | CPU | 20 to 40 minutes |
| 8 Breakdown | CPU | seconds |
| All CPU steps, methods 1 to 6 | CPU | 3 to 6 hours |

## 14. Test plan

Tests run with `pytest` in `forkworld`. Every test runs on the synthetic fixture unless marked `@real_data`, which is skipped when the data folder is absent. Every test that runs the CLI or writes output uses a pytest `tmp_path` as `results.root` and sets `registry.allow_count_drift: true`. No test writes under `results/`.

| Area | Tests |
|---|---|
| Registry | Hash check passes on the fixture and fails on a modified copy. Unit equals last path element. Node ids unique. Every path node belongs to the unit's parent |
| Loader | Reads every folder type. Quantized node has no `state` and `avail_sn` false. Replicate folders are not returned by the default loader. `v1` is never opened (a monkeypatched `open` records paths) |
| Sealed | Default loader never lists the sealed folder. With the environment variable but without the config flag, still refused. With both, read, and the unseal log has one line. Sealed units in the fixture have NaN label columns although their folder exists |
| Tree | Rebuilt tree matches the fixture. `node.json` parent paths agree. A deliberately inconsistent fixture copy is reported |
| Unit table | Column set equals section 3.1 exactly. `d_*` equals the difference of means. `d_*_se` equals the paired formula on the `.npy` rows. History fields match hand-computed values for the fixture using the `fakeia` schedule constants. `tag_cpt`, `n_sealed_on_path`, `avail_last_step_measured` correct on the edge-case units |
| Transition table | One row per edge. Edges out of or into a sealed node flagged, with NaN labels. `d_step` plus upstream steps sums to `d_cum` |
| Features | Fixed width for every input (193 and 202 columns). Reduced mode keeps exactly the listed columns. NaN only in measured groups. Zero in empty action slots |
| Splits | Every split's training and score sets are disjoint. No score endpoint is a training target. No sealed unit anywhere. The Q1 variant adds exactly the 100k and 120k parents. `loso` folds partition the seeds. Manifest hash stable across runs |
| Noise | `nf_mae` on the fixture equals the hand-computed value. Twins of sealed nodes excluded. Tie threshold falls back to global below 10 pairs. `tau_tie.csv` has one row per parent and text set |
| Predictions | A file with a missing unit, a duplicate, an unknown target, or `q10 > q90` is rejected with a message naming the row. Round trip write and read is lossless. Two writes of the same frame are byte-identical. The `predict_view` frames contain none of the dropped columns of the label firewall, and replacing every label column of the unit table by NaN before `predict_view` leaves every method's prediction file byte-identical |
| Metrics | Every formula of section 8 against hand-computed values on 3-unit and 4-unit sets, including the tie cases, the tied-prediction expectation, the regret at k skip rule, and the bootstrap with a fixed seed. Kendall tau with the tie threshold equals `scipy.stats.kendalltau` when the threshold is zero |
| Trivial methods | `parent_copy` is all zeros. `program_mean` and `lookup` equal closed-form values on the fixture. Coverage counts correct |
| GBDT | Fits and predicts on the fixture in under 30 seconds. Byte-identical files on two runs. Widening counter works. For length-1 units the `rollout` and `last_step_measured` rows are identical (same model, same measured root). For a length-1 unit the one-step feature vector built from the root equals the one-shot feature vector column by column. Rollout intervals follow the quadrature rule |
| Scaling laws | The fit recovers planted parameters on fixture data generated from the same form. Uncovered programs are unavailable. Covered shapes are exactly the four of section 6.5 |
| Few-shot | The prompt for a fixture unit equals a stored golden file. The parser accepts the valid JSON and rejects two malformed outputs |
| Tables | Every table renders from fixture predictions. `n/a` cells carry a status. The main-table cell for `parent_copy` on the fixture equals the mean absolute effect |
| End to end | `all-cpu` on the fixture with `results.root` set to `tmp_path` and `registry.allow_count_drift: true` completes and writes every table of section 9 under `tmp_path` |
| Real data | `@real_data`: every integer count of Appendix A.1 and A.2 reproduces. The values of A.3 reproduce to 0.0005 and the medians of A.5 to 0.1 seconds. `heldout_seed` `parent_copy` MAE is 0.3979, `program_mean` 0.2594 per parent, `lookup` 0.0653 per parent with 396 of 720 covered, all computed on the 720 score units including cpt |

## 15. Open questions

The list is in section 0.3 so that it is read first. Every item there names its default.

## Appendix A. Verified counts and how to reproduce them

All counts use: label version v2, `units.jsonl` and `nodes.jsonl` at the hashes in the header, "labelled" as defined in section 3.1 (endpoint folder with `labels.json` and `visible` true), and replicate folders excluded unless stated. `scripts/verify_counts.py` prints every row of this appendix and exits with an error on any difference.

### A.1 Registry and folders

| Quantity | Value |
|---|---|
| Parents in `parents.json` | 330 |
| Units in `units.jsonl` by split | train 10,011, val 2,694, test_A 2,157, test_B 4,542, test_C 661, test_D 215, test_E 3,090, test_F 2,495, total 25,865 |
| Nodes in `nodes.jsonl` | 35,565, of which 18,300 visible |
| Parents with a v2 folder | 165 |
| Units on v2 parents by split | train 4,369, val 1,424, test_A 923, test_B 2,883, test_E 1,395, test_F 1,072, total 12,066 |
| Registered nodes on v2 parents | 16,583, of which 8,327 visible, of which 6,047 have a folder |
| v2 folders | 7,438: 165 roots, 6,153 nodes, 1,120 replicates |
| Folders with `state` | 5,166 (165 roots and 5,001 nodes). Quantized folders without state: 2,272 |
| Folders with `downstream` | 5,389 (165 roots, 4,422 endpoints, 802 replicates) |
| Internal nodes that are not a unit endpoint | 1,731 |
| Parents with train or val units | 111 |
| Labelled train and val units | 4,316: train 3,294, val 1,022 |
| Unlabelled train and val units on v2 parents | 1,477, all with a magnitude step |
| Sealed nodes with a folder in the visible copy | 106, all `test_A` endpoints, plus 25 replicate twins |
| Labelled train and val units passing through a sealed node | 195 (178 train, 17 val) |
| Replicate parents | 19: Pythia seed 1 at every size and stage, and SmolLM2-135M |
| Replicate pairs usable for the noise floor | 1,095 (1,120 minus 25 twins of sealed nodes) |

### A.2 Labelled train and val units by group

| Group | Counts |
|---|---|
| By program length | 1: 1,524, 2: 1,568, 3: 874, 4: 350 |
| By last op | prune 852, quant 1,904, train 1,560 |
| By last method | wanda 482, sparsegpt 370, gptq 1,248, rtn 656, ft 543, lora 906, cpt 111 |
| By seed (train, val) | 1: 683, 59. 2: 553, 49. 3: 580, 50. 4: 569, 50. 5: 586, 44. 6: 0, 720. Non-Pythia: 323, 50 |
| By stage, Pythia | 4k 626, 16k 638, 64k 631, 100k 615, 120k 644, 143k 789 |
| By size, Pythia | 70m 1,266, 160m 1,274, 410m 1,403 |
| Non-Pythia parents | SmolLM2-135M 35, SmolLM2-360M 169, Qwen3-0.6B 169 |
| Units with a cpt action | 376 (111 end at the cpt node, 265 continue) |
| Swapped-order pairs | 59 on 20 parents: 39 prune and lora, 18 prune and ft, 2 three-action pairs |
| Sibling triples (first op, second op), without cpt units | prune, quant 172. prune, train 242. train, quant 208. train, prune 143. cpt triples, counted separately: 153 (train, quant 27 and train, prune 126) |
| Candidate sets (parent and target), cpt units included | 1,295. Size histogram 1: 404, 2: 231, 3: 182, 4: 130, 5: 112, 6: 96, 7: 59, 8: 40, 9 or more: 41. Median 3. Sets of size 3 or more: 660 holding 3,450 units |
| Candidate sets after the cpt exclusion (the section 8.3 definition) | 1,267. Size histogram 1: 396, 2: 231, 3: 195, 4: 161, 5: 115, 6: 83, 7: 44, 8: 18, 9 or more: 24. Median 3. Sets of size 3 or more: 640 holding 3,082 units |
| Distinct targets | 16: final sparsity in 0, 0.3, 0.5, 2:4 times final bits in 4, 6, 8, 16 |
| Anchor units | 1,332 (12 programs on 111 parents): 1,116 train, 216 val |

### A.2b Split counts

Checked by `forkcast-eval build-splits`, not by the unit table build.

| Quantity | Value |
|---|---|
| Main units per development split | `heldout_seed` 672, `new_programs` 240, `new_programs_other` 49, `heldout_stage` 726, `heldout_size` 1,274, `new_family` 334 |
| Score units, cpt units and candidate sets per split | The table of section 4.3 |
| `loso` fold sizes | 742, 602, 630, 619, 630, 720 units for seeds 1 to 6 |

### A.3 Reference numbers on the C4 effect

Unit: nats per token.

| Quantity | Value |
|---|---|
| Median effect, labelled train and val | 0.1926. Mean 0.3904, 10th percentile -0.024, 90th 1.093, minimum -0.101, maximum 4.952 |
| Share of effects above zero | 83 percent |
| Top 10 percent of absolute effects, share of total | 44.4 percent (432 units, threshold 1.095) |
| Replicate difference, 1,095 usable pairs, pooled | mean 0.0123, median 0.0017, `nf_sd` 0.0212 |
| Replicate difference, per parent then averaged | 0.0128 |
| Replicate difference by stage, pooled | 4k 0.0009, 16k 0.0018, 64k 0.0047, 100k 0.0232, 120k 0.0234, 143k 0.0154, SmolLM2-135M 0.0096 |
| Replicate difference by last op, pooled | prune 0.0214, quant 0.0095, train 0.0082 |
| Replicate difference, other sets, pooled | fwe 0.0120, wiki26 0.0148, wikitext 0.0234 |
| Replicate difference over all 1,120 pairs, for comparison with the brief | mean 0.0122, median 0.0017 |
| Paired standard error of an effect | median 0.0032, mean 0.0131, 10th percentile 0.0007, 90th 0.0171 |
| Held-out seed 6, parent copy MAE | 0.3979 per parent and pooled |
| Held-out seed 6, program mean MAE | 0.2594 per parent, 0.2618 pooled, 582 of 720 covered |
| Held-out seed 6, lookup MAE | 0.0653 per parent, 0.0667 pooled, 396 of 720 covered |
| Held-out seed 6, last-action mean MAE | 0.3133 per parent |
| Held-out seed 6, main units only (672, cpt excluded) | parent copy 0.3990, program mean 0.2611 per parent (541 of 672 covered), lookup 0.0649 per parent (358 of 672 covered) |
| Effect by last op (median, mean) | prune 0.544, 0.822. quant 0.165, 0.366. train 0.081, 0.184 |

The held-out seed 6 numbers use the training side of section 4.3 (seeds 1 to 5, train and val units), all 720 seed-6 units including cpt, and no tie handling. They are regression tests, not table values.

### A.4 Anchor programs

The 12 programs present on all 111 training parents, as canonical JSON with sorted keys:

```
[{"method": "wanda", "op": "prune", "sparsity": 0.5}]
[{"method": "sparsegpt", "op": "prune", "sparsity": "2:4"}]
[{"bits": 4, "method": "rtn", "op": "quant"}]
[{"act_order": true, "bits": 4, "method": "gptq", "op": "quant"}]
[{"budget": 1, "kind": "lora", "op": "train", "rank": 16}]
[{"budget": 1, "kind": "ft", "op": "train", "r": 0.1}]
[{"budget": 1, "kind": "cpt", "op": "train"}]
[{"method": "sparsegpt", "op": "prune", "sparsity": 0.5}, {"act_order": true, "bits": 4, "method": "gptq", "op": "quant"}]
[{"method": "wanda", "op": "prune", "sparsity": 0.5}, {"budget": 1, "kind": "lora", "op": "train", "rank": 16}]
[{"budget": 1, "kind": "lora", "op": "train", "rank": 16}, {"act_order": true, "bits": 4, "method": "gptq", "op": "quant"}]
[{"budget": 1, "kind": "cpt", "op": "train"}, {"method": "wanda", "op": "prune", "sparsity": 0.5}]
[{"method": "sparsegpt", "op": "prune", "sparsity": 0.5}, {"budget": 1, "kind": "lora", "op": "train", "rank": 16}, {"act_order": true, "bits": 4, "method": "gptq", "op": "quant"}]
```

### A.5 GPU seconds by action

Medians of `node.json` `gpu_seconds.action` (compression) and `gpu_seconds.train` (training at budget 1), in seconds, over all folders including replicates.

| Size | Wanda | SparseGPT | GPTQ | RTN | Full FT | LoRA | CPT |
|---|---|---|---|---|---|---|---|
| Pythia 70M | 1.1 | 2.9 | 3.8 | 0.2 | 263 | 279 | 263 |
| Pythia 160M | 3.1 | 9.0 | 11.7 | 0.2 | 553 | 612 | 554 |
| Pythia 410M | 9.4 | 25.8 | 33.2 | 0.3 | 1,325 | 1,487 | 1,328 |
| SmolLM2-135M | 9.2 | 23.3 | 27.3 | 0.4 | 1,072 | 1,300 | 1,059 |
| SmolLM2-360M | 18.1 | 41.5 | 51.8 | 0.4 | 1,868 | 2,208 | 1,887 |
| Qwen3-0.6B | 23.2 | 50.1 | 60.0 | 0.4 | 3,523 | 3,747 | 3,534 |

These feed the dataset summary and, later, any cost-aware analysis. Downstream evaluation costs a median of 81 (Pythia 70M) to 134 (Qwen3-0.6B) seconds per folder, range 78 to 271 over the 5,389 folders with a downstream run, and dominates the labelling cost on small models.

## Appendix B. Glossary of names used in code

| Name | Meaning |
|---|---|
| `d_c4`, `d_fwe`, `d_wiki26`, `d_wikitext` | Effect targets per text set |
| `s0.*`, `sn.*`, `src.*`, `dst.*` | State at root, endpoint, edge source, edge destination |
| `h.*` | History fields |
| `rt0.*`, `rtn.*` | Runtime fields at root and endpoint (reserved) |
| `avail_*` | Availability flags |
| `tag_*` | Tags that drive default exclusions |
| `target_key` | Final sparsity and bits, defines candidate sets |
| `tau_tie` | Tie threshold and per-parent noise floor |
| `nf_*` | Noise floor statistics |
| `one_shot`, `rollout`, `last_step_measured` | Prediction modes |

## Appendix C. Scaling laws, published forms and forms used here

Each row gives the published form as read from the paper, the form of section 6.5, and the reason for the difference. The papers are those of `docs/related_work.md` section 3.

| Law | Published form and scope | Form used here | Reason for the difference |
|---|---|---|---|
| Q, quantization alone. Kumar et al., "Scaling laws for precision" (arXiv 2411.04330), Eq. 2 | `delta_PTQ(N, D, P) = C_T * D^gamma_D / N^gamma_N * exp(-P / gamma_post)`. N is the non-embedding parameter count, D the pretraining tokens, P the post-training bit width. Fitted on 30M to 220M models trained in BF16 with GPTQ (also RTN and AWQ in an appendix). The constants are stated to be non-transferable | The same form with N equal to `params_exact` (total parameters), fitted per quantization method on the training side in log space | The dataset records total parameters. Non-embedding counts could be derived from the model dict but the ratio is nearly constant within a family, so the exponent absorbs it. The constants are refitted, as the paper advises |
| Q, alternative. Ouyang et al., "Low-bit quantization favors undertrained LLMs" (arXiv 2411.17691), Eq. 8 | `QiD(N, D, P) = k * D^beta / (N^alpha * P^gamma)`, fitted on Pythia GPTQ checkpoints: k 0.017, beta 0.5251, alpha 0.2261, gamma 5.4967. N non-embedding, D up to 2.06e11 tokens | Not fitted. Recorded as a variant `scaling_law:power_bits` that the config can enable | The two papers differ only in the bit-width term (power versus exponential). One form is enough for a benchmark row. Ouyang's constants were fitted on deduped Pythia with WikiText-2 calibration, not on our data |
| P, pruning alone. Cheng et al., "Capability scaling-down laws" (arXiv 2610.02462), Eq. 3 | `Delta L = A(x) * ((1 - d) / 0.3)^gamma` with `A(x) = beta^T [1, z(ln N0), z(L0), z(ln D0)]`, retained density d in 0.6 to 0.9, ridge regression in raw nats, gamma from a grid. Response is per-capability loss on task probes. Methods: magnitude and Wanda. Sizes Pythia 160M to 1.4B | The same form with sparsity `s = 1 - d`, the response `d_c4`, a multiplicative 2:4 indicator, one fit per pruning method | Our response is held-out NLL, not task-probe loss. Sparsity 0.5 lies outside the paper's density range. SparseGPT and 2:4 are not in the paper, so the 2:4 indicator is an addition. Pythia 70M is below the paper's size range |
| PR, pruning then recovery. Chen et al., "P^2 law" (arXiv 2411.10272), Eq. 1 | `L = L0 + (1/rho)^gamma * (1/N0)^delta * (N_C / N0^alpha + D_C / D^beta + E)` with D the post-training tokens (D > 0), 7 constants per family and pruning method, Levenberg-Marquardt in raw loss space. Structured pruning (depth, width) and SparseGPT 2:4 (a 6-constant variant without rho), full-parameter post-training on 0.5 to 1 billion tokens | `d_PR = d_P * (1 + D_post / B)^(-m)` with `d_P` from law P, B fixed to the budget-1 token count, one fitted exponent | The published form diverges at D equal to 0 and needs many post-training token levels. Our data has two levels (budget 0.5 and 1), 67 and 134 million tokens, so a 7-constant fit is not identifiable. The bounded factor keeps the published qualitative shape (loss gap shrinks with post-training tokens) with one parameter. LoRA recovery is not in the paper |
| PQ, pruning then quantization | No published law in `docs/related_work.md` section 3 | `d_PQ = d_P + d_Q` | Additive null model, used as the reference in the sibling-interaction table |
| Not used. Xu et al., "Scaling laws for post-training quantized LLMs" (arXiv 2410.12119) | A random-forest regressor over measured features (RTN loss, signal-to-quantization-noise ratio, local loss slope) and format descriptors. No closed form | Not used | Requires running RTN and forward passes on the target model, which is outside the scope of a predictor that sees only the state record |
| Not used. Catalan-Tatjer et al., "Training dynamics and PTQ robustness" (arXiv 2510.06213) | No quantitative law. Qualitative findings: quantization error depends on the learning-rate schedule (decayed checkpoints quantize worse) and on peak learning rate | Motivates the history field `h.current_lr` (section 3.4) | No form to fit |
