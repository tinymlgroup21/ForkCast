# Reproducing the results

You can check the results at three levels. Each level costs more and checks more.

## Level 1: recompute the summaries from the published predictions (seconds, CPU)

```bash
bash reproduce.sh              # check the CSV hashes, recompute the tables into reproduced/
bash reproduce.sh --plots      # also draw SVG plots
```

This needs only the Python standard library. The script checks four things:

- it verifies the per-unit prediction CSVs in `results/` against `results/CHECKSUMS.sha256`;
- it recomputes effect MAE, Kendall tau, top-1 and regret per method and view;
- it compares them with `results/single_action.md`;
- it summarizes `by_length.csv`, `stage_shift.csv` and `markov_steps.csv`.

## Level 2: rebuild the harness tables from the dataset (CPU)

First download the data, as in [the dataset tutorial](tutorial_dataset.md#2-download-the-data). Then rebuild the
tables:

```bash
forkcast-eval all-cpu --config configs/v3.yaml        # everything at once, or step by step:
for s in 00_build_tables 00b_build_splits 01_noise 02_trivial_methods 02b_gbdt_scaling_law \
         03_ranking 04_markov 05_order_effects 06_07_rollout_full_state 08_breakdown; do
  CONFIG=configs/v3.yaml bash scripts/$s.sh
done
```

| Table in `results/v3/tables/` | What it shows | Made by |
|---|---|---|
| `T1_dataset_summary`, `T1b_noise_floor` | dataset counts, noise floor from replicates | `01_noise.sh` |
| `T2_label_accuracy` | effect MAE of every method on every split | `02_*.sh` |
| `T3_ranking` | Kendall tau, top-1 and regret within candidate sets | `03_ranking.sh` |
| `T4a`-`T4d` | Markov test: does the history help beyond the current state? | `04_markov.sh` |
| `T5_order_effects`, `T5b_interactions` | does the order of actions matter? | `05_order_effects.sh` |
| `T6_rollout`, `T7_full_state` | step-by-step rollout and full-state prediction | `06_07_rollout_full_state.sh` |
| `T8_breakdown` | errors by action type and program length | `08_breakdown.sh` |
| `T2s_single_action`, `T2t_team_scoring` | the single-action views, scored as in `results/single_action.md` | `scripts/single_action/` with `configs/v3_single_action.yaml` |
| `T2f_fewshot` | the few-shot LLM baseline | `scripts/fewshot/` with `configs/v3_fewshot.yaml` (GPU for the model) |
| `T2l_llm_features` | TabPFN with LLM features | `scripts/tabpfn_llm/` (GPU) |

The committed tables were written on 1 December 2026. Each one records the hashes of its unit table and splits
manifest in its header, so you can confirm you are scoring the same data.

## Level 3: retrain the predictors (GPU)

The reports in `results/*.md` compare ForkCast with the tabular baselines. They come from the predictor runs in
`code/wm/`:

| File | What it shows |
|---|---|
| `single_action.md`, `single_action_ci.md`, `single_action_predictions.csv` | single actions in the five held-out views, all methods, with bootstrap intervals |
| `by_length.md`, `by_length.csv` | the same views on programs of 1 to 4 actions |
| `multi_action_8axis.md` | the main results: every method on programs of 1 to 4 actions in eight held-out settings, with paired intervals (the README chart and table; `scripts/make_readme_figure.py` draws the chart) |
| `multi_action.md` | ForkCast and TabPFN-3.5 on programs of every length |
| `vs_tabpfn.md` | where ForkCast stands against TabPFN-3.5, and why |
| `stage_shift.md`, `stage_shift.csv` | why the held-out stage is hard |
| `markov_test.md`, `markov_steps.csv` | the Markov test on measured steps (no model) |
| `measured.md`, `dataset_summary.md` | measured effects and dataset counts (no model) |
| `figures/` | the figures, drawn from the CSVs above |

These modules produce the reports:

| Module | Role |
|---|---|
| `wm.dataset` | builds the rows |
| `wm.predictor` | the ForkCast arms |
| `wm.tabular_baseline`, `wm.catboost_fit`, `wm.tabpfn_fit` | the tabular baselines |
| `wm.metrics` | the scores |
| `wm.compare` | paired differences with bootstrap intervals |
| `wm.composition`, `wm.breakdown`, `wm.state_sufficiency` | the analyses by length, by action, and of the Markov property |

The docstring at the top of each module shows how to call it. [The dataset tutorial, step 5](tutorial_dataset.md#5-train-forkcast) trains
and scores one ForkCast run. Some numbers in the reports are the mean of three training seeds, and the reports say
where. A single run will come out close to those numbers but not exactly on them.
