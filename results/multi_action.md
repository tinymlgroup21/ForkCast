# Programs of one to four actions against TabPFN-3.5 (3 Dec)

The same five held-out settings as `single_action.md`, now scored on programs of every length (one to four actions,
predicted in one go from the released checkpoint). Each cell is effect MAE / Kendall tau over all lengths (MAE lower is
better, tau higher is better). Differences are paired with TabPFN-3.5 over training runs, with a 95% interval. None of
our predictors uses any output of TabPFN-3.5.

| Setting (runs) | TabPFN-3.5 | Fine-tuned LLM alone | Our best without TabPFN-3.5 | MAE difference to TabPFN-3.5 |
|---|---|---|---|---|
| Held-out stage (18) | 0.508 / 0.822 | 0.460 / 0.786 | 0.426 / 0.814 | -0.082 (-0.106 to -0.060) |
| Held-out size (6) | 0.105 / 0.907 | 0.112 / 0.882 | 0.104 / 0.909 | -0.001 (-0.008 to +0.005) |
| New family (3) | 0.373 / 0.830 | 0.376 / 0.834 | 0.365 / 0.836 | -0.008 (-0.031 to +0.007) |
| Held-out seed (3) | 0.083 / 0.941 | 0.090 / 0.935 | 0.081 / 0.941 | -0.003 (-0.007 to +0.006) |
| New programs (15) | 0.037 / 0.966 | 0.050 / 0.956 | 0.050 / 0.956 | +0.013 (+0.006 to +0.021) |

What the columns are:

- Fine-tuned LLM alone: the LLM that predicts a whole program from one prompt. On held-out stage its prompts use the
  forward format of `single_action.md`; on held-out size they carry the trend line; on new programs they list the
  measured effects of the program's steps on their own on the same checkpoint. Stage, size and new programs are the
  mean of three training seeds.
- Our best without TabPFN-3.5: the equal mean of that LLM and the tabular models GBDT and TabDPT (held-out stage, size
  and seed), of the LLM and TabDPT (new family), or the LLM alone (new programs). These combinations were fixed before
  they were scored.

What it shows:

- Without TabPFN-3.5, we beat it on held-out stage, where the LLM alone already has the lower error (0.460 against
  0.508), and we match it on held-out size, the new family and held-out seed.
- New programs is where TabPFN-3.5 still has the lower error. Most of that gap is in two-step programs that mix a
  training step and a pruning step.
- Held-out seed and the new family have only three training runs each, so their intervals are wide.
