# The ForkCast dataset

Hugging Face Hub: `tinyml111/forkcast_db` (repo type `dataset`).

The dataset holds measured compression programs run on open LLM checkpoints. Each **node** is a checkpoint made by
running a program of actions from a released **parent** checkpoint. Programs share prefixes, so the nodes of one
parent form a tree. Every node carries the labels measured on it. The model weights themselves are not included:
they are derived weights, and some licenses forbid redistributing them.

## Contents

| Path | What it is |
|---|---|
| `plan/parents.json` | Every parent with its exact Hugging Face repo and revision. |
| `splits/units.jsonl`, `splits/nodes.jsonl`, `splits/SHA256`, `splits/CHANGES.md` | Train, val and test units. They were fixed before any label existed and are pinned by hash. The test nodes are not part of this dataset. |
| `v3/nodes/<parent>/root/` | Labels of the released parent checkpoint. |
| `v3/nodes/<parent>/<node>/labels.json` | Held-out NLL, probe state and zero-shot accuracy (see below), and the GPU-seconds of every part. |
| `v3/nodes/<parent>/<node>/node.json` | The action and its checks (measured sparsity, quantization levels). For training actions it also holds the steps, tokens, learning-rate integral and data slot. |
| `v3/nodes/<parent>/<node>/nll_rows_<set>.npy` | Mean NLL per row (256 rows of 2048 tokens). Use it to pair standard errors of effects. |
| `v1/`, `v2/` | Earlier label versions, kept read-only. All results in this repository use v3. |
| `sync/rows_v3.jsonl` | One row per labelled unit, flattened for the predictors (`code/wm/dataset.py`). |
| `sync/text_v3/<view>/{train,calib,score}.jsonl` | ForkCast prompts and targets for each evaluation view ([dataset tutorial, step 5](tutorial_dataset.md#5-train-forkcast)). |
| `protocol.md`, `metrics.md` | Dataset rules and metric definitions. |

The `sync/text_v3/<view>/` folders cover these views:

| View | What it holds out |
|---|---|
| `seed` | held-out seed |
| `stage` | held-out stage |
| `size` | held-out size |
| `size-pythia` | held-out size, Pythia only |
| `family-*` | one new family each (BLOOM, Gemma 3, LLM-jp, OLMo, OPT, Pleias, Qwen, SmolLM2, TinyLlama) |
| `programs-0` to `programs-4` | five folds of new programs |
| `method-*` | one compression method each |
| `settings-interp`, `settings-extrap` | action settings between and beyond the trained ones |
| `val` | the validation units |

Leave the TabPFN-3.5 files out of any model you train or release:

- `sync/text_v3_stack_t35/`
- `sync/text_small_v3_stack_t35/`
- `sync/tabpfn35_oof_*.jsonl`

Their prompts or rows contain TabPFN-3.5 predictions, and the TabPFN-3.5 license does not allow training on them.

## What is in v3

The dataset also has nodes for more families than the main results use. Those families are BLOOM, Gemma 3,
LLM-jp, OLMo, OPT, Pleias and TinyLlama, and they appear in the `family-*` views. The main results use the subset
below.

| Item | Value |
|---|---|
| Families and sizes | Pythia 70M, 160M and 410M (seeds 1 to 6, 9 training stages each); SmolLM2-135M and 360M (4 checkpoints each); Qwen3-0.6B |
| Parent checkpoints | 171 |
| Train and val programs | 8,610 (1 action: 2,762; 2: 3,126; 3: 1,914; 4: 808) |
| Labelled nodes | 12,383, plus replicates of about 20% of them for the noise floor |
| Actions | 25 (see `results/dataset_summary.md`) |

[results/dataset_summary.md](../results/dataset_summary.md) breaks these numbers down further.

## Labels

Each node has three kinds of labels.

- **Held-out NLL** (nats per token) on four text sets:
  - FineWeb-Edu held out from training;
  - C4 validation;
  - WikiText-103 validation;
  - English Wikipedia articles created in 2026, after every parent's training data.

  These use fp32 weights with tf32 matmuls.
- **State** (80 values):
  - the probe NLL and its quantiles, logit entropy and margin, and attention entropy, measured on 64 fixed rows of
    FineWeb-Edu;
  - per-block statistics of the weights (RMS, max over RMS, kurtosis, outlier share, top singular value ratio), the
    activations (RMS, share of outlier channels) and the gradients (gradient over weight norm);
  - the model card.

  `code/wm/labels.py` computes all of these, and `code/wm/forecast.py` reuses it for new checkpoints.
- **Zero-shot accuracy** on program endpoints: ARC-Easy, ARC-Challenge, PIQA, HellaSwag, WinoGrande, LAMBADA, SciQ
  and BLiMP.

## Download

```bash
pip install -U huggingface_hub
# what the evaluation harness needs
hf download tinyml111/forkcast_db --repo-type dataset --local-dir data/forkcast_db_v3 --include "plan/*" "splits/*" "v3/*"
# the ForkCast training text of one view
hf download tinyml111/forkcast_db --repo-type dataset --local-dir data/forkcast_db_v3 --include "sync/text_v3/seed/*"
```

## Rules we kept

- The test units were sealed before training and never opened. Every number in this repository comes from the
  train and val units.
- Every label of a node is measured in the same process that made the node, on the weights a child node would load.
  For a quantized node, these are the exact fake-quantized values.
- The splits are pinned by SHA256. The harness refuses a registry that does not match the hash unless you allow it
  in the config.
