# ForkCast against TabPFN-3.5 on single actions

Single actions on the five held-out settings of `single_action.md`. Each cell is effect MAE / Kendall tau (MAE lower
is better, tau higher is better). Intervals over training runs and paired differences are in `single_action_ci.md`.

## Where we stand

| Setting | TabPFN-3.5 | TabDPT | Best fine-tuned LLM | LLM + GBDT + TabDPT |
|---|---|---|---|---|
| Held-out seed | 0.092 / 0.936 | 0.091 / 0.926 | 0.092 / 0.928 (one-shot) | 0.083 / 0.933 |
| New programs | 0.016 / 0.937 | 0.017 / 0.930 | 0.015 / 0.938 (one-shot) | 0.015 / 0.942 |
| Held-out stage | 0.515 / 0.710 | 0.348 / 0.704 | 0.360 / 0.693 (stepwise, forward format, three seeds) | 0.348 / 0.704 |
| Held-out size | 0.100 / 0.887 | 0.148 / 0.891 | 0.096 / 0.882 (stepwise, trend line, three seeds) | 0.138 / 0.908 |
| New family | 0.216 / 0.641 | 0.198 / 0.632 | 0.149 / 0.747 (stepwise) | 0.149 / 0.747 |

- On its own, the fine-tuned LLM has a lower MAE than TabPFN-3.5 on the new family and, trained in the forward format,
  on the held-out stage (paired over the 18 runs: -0.154, interval -0.191 to -0.114). On the held-out stage it ranks
  the actions a little worse (tau 0.693 against 0.710). It is level on held-out seed and new programs. On held-out
  size, with a trend line in its prompt, it is level with TabPFN-3.5: 0.096 / 0.882 against 0.100 / 0.887.
- TabDPT, a second tabular foundation model, is much better than TabPFN-3.5 on the held-out stage. There the
  forward-format LLM is level with TabDPT.
- With no TabPFN-3.5 inside, the combination of the LLM, GBDT and TabDPT is ahead of TabPFN-3.5 on four of the five
  settings, all but held-out size. The combination with TabPFN-3.5 (also in `single_action.md`) is level with
  TabPFN-3.5 on held-out size because there it mostly is TabPFN-3.5.
- On held-out size, the LLM with the trend line averaged with six other runs of the fine-tuned LLM gets 0.095 / 0.907.
  Its MAE is level with TabPFN-3.5 (paired over the 6 runs: -0.005, interval -0.021 to +0.012), and it ranks better
  (tau +0.020, interval +0.001 to +0.040). No TabPFN-3.5 output goes into it.
- The forward-format row is the mean of three training seeds (0.355, 0.374 and 0.359 on their own), and so is the
  trend-line row (0.107, 0.102 and 0.101). Held-out seed and the new family have only three training runs each, so
  their intervals are wide.

## What we learned from TabPFN-3.5's strengths

- Held-out stage is an extrapolation. The last checkpoint of a run reacts more strongly to compression than the
  training checkpoints do (`stage_shift.md`), and every method predicts too little there. TabPFN-3.5 predicts about
  what the nearest cell of the training table shows: the same action on the nearest training checkpoint.
- Carrying each action's trend forward is what helps. With no model at all, a trend rule (the action's effect at step
  64k, grown at the rate per log step seen in the training rows) gives 0.381, already better than TabPFN-3.5.
- The fine-tuned LLM learns this when its training prompts look like the test. In the forward format, every prompt
  shows the same action only at earlier stages of the same model size, with the gap in log steps and the straight
  line through the last two values. On the same training rows without these lines the LLM gets 0.608 (seed 0), with them 0.355.
- Held-out size. To see where TabPFN-3.5's lead comes from, we left groups of features out and fitted it again.
  - It does not use the model-size columns at all: it still gets 0.100 without them.
  - It needs the probe, logit and attention statistics and the training stage, and it carries their trend past the
    training range. The 410M checkpoints have lower probe loss than any training checkpoint.
  - We gave the LLM that trend as one more line in its prompt: the action's effect fitted on these statistics over the
    training rows of the same action. This takes the LLM from 0.149 to 0.096 (mean of three seeds), most of it on
    pruning.

## Open problems

1. Held-out stage and held-out size: close the small gaps in ranking (tau 0.693 against 0.710 on the stage, 0.882
   against 0.887 on the size), for example by ordering the actions with several models at once.
2. Programs of one to four actions (`multi_action.md`). With the same ideas in the LLM that predicts whole programs,
   and without TabPFN-3.5, we now beat it on held-out stage and match it on held-out size, the new family and held-out
   seed. New programs is left, where TabPFN-3.5 keeps the lower error, mainly on two-step programs that mix training
   and pruning.
3. A few measured actions on the new checkpoint, given to every predictor, TabPFN-3.5 and TabDPT included
   (`stage_shift.md`).
