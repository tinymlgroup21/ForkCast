# ForkCast

**Forecast what compression will do to a language model before you run it.**

You have a checkpoint and many ways to compress it: prune it, quantize it, fine-tune it to recover, or some sequence
of these. Trying every sequence costs GPU hours. ForkCast is a fine-tuned LLM that reads a description of the
checkpoint and a candidate sequence. It then predicts how much the model's held-out loss will change, so you only
need to run the most promising sequences.

![ForkCast overview](docs/img/overview.png)

**(a)** Starting from a parent checkpoint, each program of 1 to 4 actions (prune P, quantize Q, recover R) produces a
new checkpoint. We measured thousands of them. **(b)** ForkCast describes the checkpoint as text, which is 105
measured numbers, and predicts the effect of each action on it.

## Results

We tested on eight held-out settings. Each one holds out something the predictor never saw in training: a training
seed, a set of programs, the last training stage, a larger model size, a model family, the action settings (between
and beyond the trained ones), or a compression method.

![Effect MAE on eight held-out settings](docs/img/results_mae.png)

Means over the eight settings and three training seeds, on programs of 1 to 4 actions:

| Method | Kendall τ ↑ | Top-1 ↑ | Regret ↓ | Effect MAE ↓ |
|---|---:|---:|---:|---:|
| **ForkCast**, order-preserving calibration | **0.904** | 0.847 | **0.005** | 0.130 |
| **ForkCast**, calibrated for MAE | 0.898 | **0.848** | **0.005** | **0.124** |
| **ForkCast-Open** (no TabPFN-3.5 anywhere) | 0.898 | 0.833 | 0.006 | 0.131 |
| **ForkCast-Open**, calibrated for MAE | 0.895 | 0.835 | 0.006 | 0.126 |
| Tabular ensemble (GBDT, CatBoost, TabPFN-3.5), calibrated | 0.894 | 0.838 | 0.007 | 0.127 |
| TabPFN-3.5, calibrated | 0.892 | 0.839 | 0.007 | 0.129 |
| TabPFN-3.5 | 0.892 | 0.839 | 0.007 | 0.172 |
| Open tabular ensemble (GBDT, CatBoost, TabICLv2, TabDPT) | 0.884 | 0.819 | 0.007 | 0.153 |
| ForkCast LLM alone (Qwen3.5-9B, direct) | 0.876 | 0.827 | 0.010 | 0.208 |
| GBDT (quantile) | 0.874 | 0.822 | 0.008 | 0.183 |
| TabDPT | 0.866 | 0.818 | 0.007 | 0.197 |
| CatBoost | 0.860 | 0.775 | 0.010 | 0.182 |
| Replicate noise ceiling | 0.978 | 0.948 | 0.001 | 0.017 |

How to read the table:

- **Kendall τ** measures how well a method orders the recipes that reach the same compression target (for example
  50% sparse + 4-bit) on one checkpoint.
- **Top-1** is how often the method picks the best program.
- **Regret** is how much worse the chosen program is than the true best one.
- **MAE** is the error of the predicted change in held-out C4 loss, in nats per token.
- The **noise ceiling** is how well two repeated runs of the same program agree with each other.

ForkCast is a weighted ensemble of two fine-tuned LLM forecasters and TabPFN-3.5. ForkCast-Open replaces TabPFN-3.5
with open-licence tabular models (GBDT, CatBoost, TabICLv2, TabDPT). The LLM forecasters are never trained on
TabPFN-3.5 outputs: TabPFN-3.5 enters only when the finished predictions are averaged.

Note: the table reports means over three training seeds. The figure above, the per-unit prediction CSVs in `results/`
and the tables that `bash reproduce.sh` recomputes from those CSVs come from the initial single-seed snapshot, so
they do not match this table exactly. The single-seed tables, paired confidence intervals and per-length results are
in [results/multi_action_8axis.md](results/multi_action_8axis.md). Single actions are covered in
[results/single_action.md](results/single_action.md).

## What we found

- **Compression steps do not simply add up.** Quantization steps are nearly additive when no recovery follows a
  pruning step (median interaction |I| ≤ 0.002 nats), but recovering after pruning interacts strongly with the steps
  before it (I = −0.82 to −1.07 nats), and pruning before recovering beats the reverse order by 1.055 nats on
  average. Order is also hard to guess: across 408 mirrored prune→quantize and quantize→prune pairs, on the 58 pairs
  whose order clearly matters and whose single steps were measured, the "milder step first" rule picks the better
  order only 25.9% of the time, while always pruning first is right 74.1% of the time.
- **The current checkpoint is almost all you need to know.** An 80-number probe of the intermediate checkpoint cuts
  the error of predicting a recovery step by 58% (MAE 0.347 → 0.146 nats) compared with knowing the full action
  history, and adding the whole earlier path on top of the probe improves it by only 0.003 nats, 8× below the
  replicate noise: multi-step compression is close to Markov.

## Get started

There are two ways to use this repository:

| I want to … | Tutorial |
|---|---|
| **compress my model to a target size with the least quality loss** | [Use ForkCast](docs/tutorial_forkcast.md): pick a target, get every recipe that reaches it ranked by forecast quality loss |
| **use the dataset, or build and evaluate my own predictor** | [Use the dataset](docs/tutorial_dataset.md): download, load as a table, run the benchmark, add a method, train ForkCast |

Forecasting with a trained ForkCast model takes one command. This one ranks every recipe that reaches 50% sparsity
and 4-bit weights:

```bash
cd code
python -m wm.forecast EleutherAI/pythia-160m --target 50%+4bit --predictor PATH/TO/FORKCAST
```

The benchmark runs on a laptop. Here it runs on a small synthetic dataset:

```bash
git clone https://github.com/tinymlgroup21/ForkCast.git && cd ForkCast
pip install -e ".[dev]"
python tests/fixtures/make_synthetic.py data/synthetic
forkcast-eval all-cpu --config configs/synthetic.yaml
bash reproduce.sh                  # check our published numbers (seconds, no download)
```

## Documentation

| | |
|---|---|
| [docs/tutorial_forkcast.md](docs/tutorial_forkcast.md) | Find the best recipe to compress your own model to a target size |
| [docs/tutorial_dataset.md](docs/tutorial_dataset.md) | Load the dataset, run the benchmark, add a predictor, train ForkCast |
| [docs/data.md](docs/data.md) | Every file and field of the dataset |
| [docs/reproduce.md](docs/reproduce.md) | Which command produced each result file |
| [docs/evaluation_spec.md](docs/evaluation_spec.md) | The full evaluation protocol: splits, metrics, baselines |
| [code/README.md](code/README.md) | The dataset builder and the ForkCast model code, module by module |

## Repository layout

```
forkcast_eval/   evaluation harness (pip package, CLI: forkcast-eval): splits, baselines, metrics, tables
configs/         harness configs: v3.yaml (real data), synthetic.yaml (tutorial), methods/
code/wm/         dataset builder, ForkCast model (predictor.py) and the forecast script (forecast.py)
scripts/         one script per evaluation step, plus the GPU baselines
results/         reports, per-unit prediction CSVs and tables behind the numbers above
tests/           unit tests on a synthetic dataset
```

## License

The code is released under the MIT License ([LICENSE](LICENSE)). Models, datasets and libraries used here keep their
own licenses. TabPFN-3.5 is covered by Prior Labs' license, which does not allow training other models on its
outputs. No ForkCast model in this repository is trained on them.
