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

Means over the eight settings, on programs of 1 to 4 actions:

| Method | Kendall τ ↑ | Top-1 ↑ | Regret ↓ | Effect MAE ↓ |
|---|---:|---:|---:|---:|
| **ForkCast `ens-w`** (two ForkCast models + TabPFN-3.5, weighted) | **0.904** | 0.844 | **0.006** | 0.150 |
| **ForkCast `half-cal`** (fixed mix, affine-calibrated) | 0.902 | 0.843 | **0.006** | 0.137 |
| Best tabular ensemble (GBDT, CatBoost, TabPFN-3.5, weighted) | 0.893 | 0.837 | 0.007 | 0.155 |
| GBDT + TabPFN-3.5 (affine-calibrated) | 0.889 | 0.843 | 0.006 | 0.136 |
| TabPFN-3.5 | 0.892 | 0.839 | 0.007 | 0.172 |
| GBDT (quantile) | 0.874 | 0.822 | 0.008 | 0.183 |
| ForkCast LLM alone (Qwen3.5-9B) | 0.872 | 0.813 | 0.010 | 0.210 |
| TabDPT | 0.866 | 0.818 | 0.007 | 0.197 |
| CatBoost | 0.860 | 0.775 | 0.010 | 0.182 |

How to read the table:

- **Kendall τ** measures how well a method orders the recipes that reach the same compression target (for example
  50% sparse + 4-bit) on one checkpoint.
- **Top-1** is how often the method picks the best program.
- **Regret** is how much worse the chosen program is than the true best one.
- **MAE** is the error of the predicted change in held-out C4 loss, in nats per token.

Against TabPFN-3.5, `ens-w` ranks programs significantly better on five of the eight settings and worse on none.
The two ForkCast models in the ensemble are never trained on TabPFN-3.5 outputs: TabPFN-3.5 enters only when the
finished predictions are averaged. Calibration lowers the MAE of tabular methods by a similar amount, so `half-cal`'s advantage is in ranking (+0.013 τ
over the calibrated tabular ensemble), not in MAE. The full tables, paired confidence intervals and per-length results are in
[results/multi_action_8axis.md](results/multi_action_8axis.md). Single actions are covered in
[results/single_action.md](results/single_action.md).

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

## Citation

If you use ForkCast or its dataset, please cite it ([CITATION.cff](CITATION.cff)):

```bibtex
@software{forkcast2026,
  title  = {ForkCast: Learning the Dynamics of LLM Compression},
  author = {Dou, Frank and Sigfstead, Sophie and Hoogenraad, Tim},
  year   = {2026}
}
```

## License

The code is released under the MIT License ([LICENSE](LICENSE)). Models, datasets and libraries used here keep their
own licenses. TabPFN-3.5 is covered by Prior Labs' license, which does not allow training other models on its
outputs. No ForkCast model in this repository is trained on them.
