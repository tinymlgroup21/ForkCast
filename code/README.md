# Code

This folder holds the code that builds the dataset and the code for the LLM predictor. The dataset code applies
actions and labels the nodes. The predictor code trains and scores ForkCast.
[The dataset tutorial](../docs/tutorial_dataset.md) and [the ForkCast tutorial](../docs/tutorial_forkcast.md) walk
through it.

Run every module from this folder. For example:

```bash
python -m wm.node ...
torchrun --nproc_per_node N -m wm.predictor train ...
python -m wm.forecast MODEL --target 50%+4bit --predictor CKPT
```

The docstring at the top of each module shows how to call it. Scripts for submitting jobs to a cluster are not
included.

## Settings

| Variable | Meaning | Default |
|---|---|---|
| `LLMWM_DATA` | folder with the dataset (token files, nodes, rows) | `llmwm-data` |
| `HF_HUB_CACHE` | Hugging Face model cache | the library default |
| `LLMWM_PEAK_FLOPS` | dense bf16 peak FLOP/s of your GPU, used only by the cost model | `1e15` |

Python packages: `env/requirements.txt` (exact versions in `env/requirements.lock.txt`; CatBoost and TabPFN in
`env/tabular.lock.txt` and `env/tabpfn.lock.txt`).

## Modules

| Group | Modules |
|---|---|
| Parents, programs, splits | `parents.py` (every parent with its Hugging Face repo and revision), `programs.py` (action menu and program grammar), `splits.py`, `common.py` (paths, token data, model loading) |
| Text data | `data/prepare.py` (token files), `data/build_wiki26.py` (Wikipedia articles created in 2026), `data/prefetch_eval.py`, `data/eval_datasets.json` |
| Actions | `compress.py` (Wanda, SparseGPT, magnitude, RIA pruning; RTN, GPTQ, AWQ, HQQ, NF4 quantization), `train.py` (full fine-tune, continued pretraining, LoRA), `fast.py`, `node.py` (one node: apply an action, then label) |
| Labels and state | `labels.py` (held-out NLL, probe state, zero-shot accuracy), `run_labels.py` |
| Rows | `dataset.py` (labelled nodes into predictor rows and views) |
| Baselines | `baselines.py` (lookup, GBDT and others), `tabular_baseline.py`, `catboost_fit.py`, `tabpfn_baseline.py`, `tabpfn_fit.py`, `laws.py` (scaling-law fits) |
| LLM predictor | `predictor.py` (state and program as text, effects as numbers), `head.py` (the same LLM with a numeric quantile head) |
| Use a trained predictor | `forecast.py` (measure a new checkpoint, rank every recipe that reaches a compression target) |
| Scoring | `metrics.py` (effect MAE, Kendall tau, top-1, regret, coverage), `noise.py` (noise floor from replicates), `clusters.py`, `compare.py`, `cost.py`, `decision.py`, `analysis.py`, `breakdown.py`, `report_v2.py`, `report_v3.py`, `stage1.py`, `composition.py`, `state_sufficiency.py` |
| Checks | `selftest_compress.py`, `method_check.py`, `logit_check.py`, `smoke_check.py`, `rope_check.py`, `bos_check.py`, `kernel_check.py`, `check_precision.py`, `repro_gate.py`, `convert_check.py`, `coverage.py`, `accloss_check.py`, `downstream_check.py`, and the converters `convert_*.py`, `add_tokenizer.py` |

The code also handles the sealed test splits, which are not public. Every result in this repository uses only the
train and val units. The full evaluation rules are in [docs/evaluation_spec.md](../docs/evaluation_spec.md).
