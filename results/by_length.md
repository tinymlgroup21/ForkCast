# Results by program length

The same five held-out settings as `single_action.md`, now on every scored program of one to four
actions, for the methods that were scored on the longer programs. Each model reads the parent checkpoint and the whole
program and predicts the change in held-out C4 loss (nats per token) at the end of the program. Labels are v3, train
and val units only. The rows for one action repeat `single_action.md`.

Generated from the training results on 29 Nov 2026. All numbers with 95% intervals: `by_length.csv`. Kendall tau as a
figure: `figures/fig_by_length.png`.

## Effect MAE (nats per token, lower is better)

| Setting | Actions | Units | Parents | Lookup | TabPFN-3.5 | LLM in-context | LLM one-shot | LLM one-shot + TabPFN-3.5 |
|---|---|---|---|---|---|---|---|---|
| Held-out seed | 1 | 486 | 27 | 0.106 | 0.092 | 0.094 | 0.092 | 0.086 |
| Held-out seed | 2 | 516 | 27 | 0.290 | 0.097 | 0.172 | 0.108 | 0.097 |
| Held-out seed | 3 | 324 | 27 | 0.427 | 0.066 | 0.251 | 0.077 | 0.066 |
| Held-out seed | 4 | 135 | 27 | 0.451 | 0.038 | 0.179 | 0.045 | 0.038 |
| Held-out seed | 1 to 4 | 1461 | 27 | 0.274 | 0.083 | 0.164 | 0.090 | 0.081 |
| New programs | 1 | 58 | 58 | 0.640 | 0.016 | 0.024 | 0.015 | 0.015 |
| New programs | 2 | 264 | 133 | 0.657 | 0.048 | 0.391 | 0.105 | 0.073 |
| New programs | 3 | 102 | 75 | 0.581 | 0.032 | 0.228 | 0.039 | 0.027 |
| New programs | 4 | 51 | 39 | 0.433 | 0.013 | 0.250 | 0.035 | 0.021 |
| New programs | 1 to 4 | 475 | 135 | 0.610 | 0.037 | 0.291 | 0.072 | 0.051 |
| Held-out stage | 1 | 279 | 18 | 0.702 | 0.515 | 0.373 | 0.607 | 0.557 |
| Held-out stage | 2 | 372 | 18 | 0.860 | 0.618 | 0.640 | 0.741 | 0.677 |
| Held-out stage | 3 | 240 | 18 | 0.632 | 0.422 | 0.597 | 0.530 | 0.470 |
| Held-out stage | 4 | 99 | 18 | 0.331 | 0.263 | 0.435 | 0.352 | 0.306 |
| Held-out stage | 1 to 4 | 990 | 18 | 0.714 | 0.508 | 0.529 | 0.616 | 0.558 |
| Held-out size | 1 | 779 | 54 | 0.304 | 0.100 | 0.153 | 0.157 | 0.114 |
| Held-out size | 2 | 945 | 54 | 0.371 | 0.114 | 0.263 | 0.182 | 0.137 |
| Held-out size | 3 | 567 | 54 | 0.482 | 0.093 | 0.291 | 0.164 | 0.118 |
| Held-out size | 4 | 237 | 54 | 0.516 | 0.105 | 0.221 | 0.148 | 0.122 |
| Held-out size | 1 to 4 | 2528 | 54 | 0.388 | 0.105 | 0.230 | 0.167 | 0.124 |
| New family | 1 | 54 | 3 | 0.192 | 0.216 | 0.291 | 0.184 | 0.194 |
| New family | 2 | 207 | 3 | 0.541 | 0.516 | 0.629 | 0.514 | 0.501 |
| New family | 3 | 128 | 3 | 0.516 | 0.312 | 0.540 | 0.330 | 0.311 |
| New family | 4 | 73 | 3 | 0.378 | 0.100 | 0.312 | 0.113 | 0.102 |
| New family | 1 to 4 | 462 | 3 | 0.480 | 0.373 | 0.545 | 0.376 | 0.365 |

## Kendall tau per parent (higher is better)

| Setting | Actions | Units | Parents with a tau | Lookup | TabPFN-3.5 | LLM in-context | LLM one-shot | LLM one-shot + TabPFN-3.5 |
|---|---|---|---|---|---|---|---|---|
| Held-out seed | 1 | 486 | 27 | 0.902 | 0.936 | 0.910 | 0.928 | 0.936 |
| Held-out seed | 2 | 516 | 27 | 0.737 | 0.942 | 0.827 | 0.933 | 0.945 |
| Held-out seed | 3 | 324 | 27 | 0.435 | 0.938 | 0.552 | 0.922 | 0.933 |
| Held-out seed | 4 | 135 | 27 | 0.000 | 0.896 | 0.378 | 0.919 | 0.933 |
| Held-out seed | 1 to 4 | 1461 | 27 | 0.690 | 0.941 | 0.791 | 0.935 | 0.943 |
| New programs | 1 | 58 | 0 | - | - | - | - | - |
| New programs | 2 | 264 | 85 | - | 0.988 | 0.516 | 0.952 | 0.972 |
| New programs | 3 | 102 | 20 | - | 0.967 | 0.530 | 0.967 | 1.000 |
| New programs | 4 | 51 | 9 | - | 1.000 | 0.963 | 1.000 | 1.000 |
| New programs | 1 to 4 | 475 | 125 | - | 0.966 | 0.668 | 0.955 | 0.971 |
| Held-out stage | 1 | 279 | 18 | 0.681 | 0.710 | 0.692 | 0.681 | 0.700 |
| Held-out stage | 2 | 372 | 18 | 0.667 | 0.876 | 0.755 | 0.846 | 0.878 |
| Held-out stage | 3 | 240 | 18 | 0.275 | 0.829 | 0.501 | 0.830 | 0.836 |
| Held-out stage | 4 | 99 | 17 | 0.195 | 0.793 | 0.239 | 0.831 | 0.832 |
| Held-out stage | 1 to 4 | 990 | 18 | 0.612 | 0.822 | 0.697 | 0.805 | 0.823 |
| Held-out size | 1 | 779 | 54 | 0.786 | 0.887 | 0.854 | 0.884 | 0.888 |
| Held-out size | 2 | 945 | 54 | 0.771 | 0.915 | 0.731 | 0.898 | 0.906 |
| Held-out size | 3 | 567 | 54 | 0.300 | 0.894 | 0.455 | 0.844 | 0.889 |
| Held-out size | 4 | 237 | 52 | 0.175 | 0.903 | 0.389 | 0.885 | 0.890 |
| Held-out size | 1 to 4 | 2528 | 54 | 0.682 | 0.907 | 0.719 | 0.893 | 0.904 |
| New family | 1 | 54 | 3 | 0.593 | 0.641 | 0.624 | 0.751 | 0.722 |
| New family | 2 | 207 | 3 | 0.786 | 0.837 | 0.723 | 0.823 | 0.831 |
| New family | 3 | 128 | 3 | 0.512 | 0.856 | 0.500 | 0.811 | 0.837 |
| New family | 4 | 73 | 3 | 0.181 | 0.830 | 0.433 | 0.848 | 0.844 |
| New family | 1 to 4 | 462 | 3 | 0.677 | 0.830 | 0.676 | 0.834 | 0.834 |

## Notes

- Programs: one to four actions out of pruning, quantization and training. A program of four actions is, for example,
  train, prune, train, quantize.
- LLM one-shot: the fine-tuned LLM of `single_action.md`. It reads the whole program and writes the final loss change
  in one answer. LLM one-shot + TabPFN-3.5: the mean of the two predictions.
- LLM in-context: the base model of `single_action.md`, not fine-tuned. Its prompt lists the 32 nearest training rows of
  the setting with their measured effects (rows of every program length), then the program to predict.
- The stepwise LLM predicts one action at a time and was scored on single actions only, so it is not in this file.
- Lookup copies the effect of the same program on the training parents; when they do not have the program, it has
  nothing to copy. Its ranking falls with length (held-out seed: 0.902, 0.737, 0.435, 0.000). The in-context LLM falls too
  (0.910, 0.827, 0.552, 0.378): on single actions it ranks about as well as the trained models, on longer programs
  it does not. TabPFN-3.5 and the fine-tuned LLM keep their ranking.
- New programs, one action: every parent has one scored unit, so a ranking within a parent is not defined ("-").
  `single_action.md` ranks these 58 units together instead.
- Kendall tau is computed within each parent, over its scored programs of that length, and averaged over the parents
  that have at least two of them ("Parents with a tau"). Where that number is small the value says little: for new
  programs of four actions, 1.000 rests on 9 parents.
- Runs behind each setting (a run is one training run of a parent model): held-out seed 3, new programs 15, held-out
  stage 18, held-out size 6, new family 3. With 3 runs the intervals in the CSV are a range, not a test.
