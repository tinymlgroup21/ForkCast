# Markov test (measured steps, no LLM)

Question: once the state right before an action is known, does the way that state was reached still help to predict
what the action does? If not, a model can go step by step and only needs the current state.

## Reading

- What happened before a step matters. Reading only the action gives an error of 0.321; reading the history as well gives 0.135.
- The state before the step says it better than the history does: 0.102 against 0.135 (difference -0.033 [-0.041, -0.024], in all six seeds left out).
- Once the state is known, the rest adds little. The held-out losses before the step, the released checkpoint and the earlier actions together lower the error from 0.102 to 0.094 (-0.008 [-0.013, -0.004]). For scale: when the same step is measured twice, the two effects differ by 0.024 on average. The earlier actions on their own account for -0.001 [-0.003, +0.000] of it (between -0.001 and -0.003 over the 3 model settings we ran, last table): small, and not zero in every setting.
- Recover steps gain most from the state (0.219 to 0.114). The held-out losses before the step help them further (-0.014 [-0.025, -0.005]).
- Steps that come before any pruning are the exception (n 2,874, of which 2,362 are prune steps): there the state does no better than the history (0.150 against 0.139). The model that reads everything is not better than the history either (0.146), although its columns include every column of the history model. So the gap is not explained by information that the state lacks: on these steps a model that reads more columns does worse, here by about 0.01.
- Quantization steps have small effects (mean absolute effect 0.037) and the models differ by less than 0.01 there.

So on these models the state carries nearly all of what matters for the next step, which supports predicting step by
step. What is left is small: mostly the loss level (the held-out losses of the current node, with the released
checkpoint as a reference) and a little from the path itself.

Limits: the state is measured here, not predicted. One model class (gradient-boosted trees), Pythia 70M to 410M only.
No step follows a quantization in the data (quantization is last), so nothing is said about that case.

## Setup

A step is one action applied to a node. Its effect is the held-out C4 loss after the step minus before it (nats per
token). We score every step of the Pythia train and val programs that has a history, that is the second to fourth
action of a program (7,692 steps; all 10,939 steps are used for fitting; 567 steps are left out because the node or
the node before it has no label). Six gradient-boosted tree models predict the effect. They differ only in what they read:

| Model | Reads | Columns |
|---|---|---|
| Action only | model card, checkpoint position, the action of the step | 20 |
| History only (nothing measured in between) | the above, the earlier actions of the program, and the state and held-out losses of the released checkpoint | 133 |
| State before the step | model card, checkpoint position, the action, and the state measured right before the step (history summary, probe, internal statistics) | 103 |
| State + its held-out losses | the row above, plus the held-out losses measured right before the step | 107 |
| State + losses + released checkpoint | the row above, plus the state and held-out losses of the released checkpoint the program started from | 191 |
| State + losses + released checkpoint + earlier actions | the row above, plus the earlier actions of the program (everything) | 220 |

Six folds: each leaves one Pythia seed out, so every step is predicted by models that never saw its seed (18 training
runs = 3 sizes x 6 seeds). Model settings are fixed in advance and nothing is tuned on the scored steps. Intervals:
95% bootstrap over the 18 runs. p: exact two-sided sign-flip test over runs, not corrected for the number of tests.
With a Holm correction over the six differences on all steps, the first two and the last stay below 0.001 and
"adding the released checkpoint" is at 0.026.
The three runs of a seed are predicted by the same fitted models, so the runs are not fully independent. Each
difference therefore also shows in how many of the six seeds left out the error goes down (k/6). With the seed as
the unit a sign-flip test cannot go below p 0.031, which it reaches when all six agree: on all steps this holds for
5 of the six differences, all but "adding the held-out losses before the step" (4 of 6).

## Error of the predicted effect (MAE, nats per token, lower is better)

![Markov test](figures/fig_markov.png)

| Model | All steps with a history (n 7,692) | Last action: prune (n 2,362) | Last action: recover (n 2,745) | Last action: quantize (n 2,585) |
|---|---|---|---|---|
| Action only | 0.321 [0.306, 0.341] | 0.212 [0.182, 0.245] | 0.707 [0.663, 0.754] | 0.012 [0.010, 0.015] |
| History only (nothing measured in between) | 0.135 [0.122, 0.152] | 0.166 [0.141, 0.198] | 0.219 [0.199, 0.242] | 0.017 [0.014, 0.020] |
| State before the step | 0.102 [0.086, 0.121] | 0.178 [0.154, 0.210] | 0.114 [0.089, 0.143] | 0.020 [0.015, 0.026] |
| State + its held-out losses | 0.098 [0.085, 0.115] | 0.183 [0.159, 0.211] | 0.100 [0.082, 0.124] | 0.019 [0.015, 0.023] |
| State + losses + released checkpoint | 0.095 [0.082, 0.113] | 0.179 [0.155, 0.211] | 0.096 [0.079, 0.120] | 0.017 [0.014, 0.021] |
| State + losses + released checkpoint + earlier actions | 0.094 [0.080, 0.111] | 0.174 [0.151, 0.203] | 0.097 [0.078, 0.121] | 0.018 [0.014, 0.022] |
| Mean absolute effect (the error of predicting no change) | 0.701 | 1.176 | 0.918 | 0.037 |

## What each piece adds (negative = the error goes down)

| Difference in MAE | All steps with a history | Last action: prune | Last action: recover | Last action: quantize |
|---|---|---|---|---|
| History only minus action only | -0.187 [-0.200, -0.174], p < 0.001, 6/6 | -0.046 [-0.068, -0.029], p < 0.001, 6/6 | -0.488 [-0.525, -0.451], p < 0.001, 6/6 | +0.005 [+0.004, +0.006], p < 0.001, 0/6 |
| State minus history only | -0.033 [-0.041, -0.024], p < 0.001, 6/6 | +0.012 [+0.009, +0.015], p < 0.001, 0/6 | -0.105 [-0.128, -0.082], p < 0.001, 6/6 | +0.003 [-0.000, +0.007], p 0.151, 0/6 |
| Adding the held-out losses before the step | -0.004 [-0.009, +0.000], p 0.096, 4/6 | +0.004 [+0.001, +0.008], p 0.039, 2/6 | -0.014 [-0.025, -0.005], p 0.004, 6/6 | -0.001 [-0.005, +0.001], p 0.983, 1/6 |
| Adding the released checkpoint | -0.003 [-0.004, -0.001], p 0.009, 6/6 | -0.003 [-0.007, +0.001], p 0.145, 4/6 | -0.003 [-0.007, -0.001], p 0.039, 4/6 | -0.001 [-0.002, -0.001], p 0.003, 6/6 |
| Adding the earlier actions | -0.001 [-0.003, +0.000], p 0.098, 6/6 | -0.005 [-0.008, -0.002], p 0.015, 5/6 | +0.000 [-0.002, +0.003], p 0.760, 3/6 | +0.000 [-0.000, +0.001], p 0.261, 1/6 |
| All three additions together | -0.008 [-0.013, -0.004], p < 0.001, 6/6 | -0.004 [-0.008, -0.001], p 0.043, 6/6 | -0.017 [-0.028, -0.009], p < 0.001, 6/6 | -0.002 [-0.006, +0.000], p 0.535, 4/6 |

## Before and after a pruning

The steps split by whether an earlier action of the program is a pruning. After a pruning: 4,818 recover and quantize steps.
Before any pruning: 2,874 steps, of which 2,362 are prune steps.

| Model | Steps after a pruning (n 4,818) | Steps before any pruning (n 2,874) |
|---|---|---|
| Action only | 0.408 [0.383, 0.436] | 0.176 [0.152, 0.203] |
| History only (nothing measured in between) | 0.132 [0.121, 0.146] | 0.139 [0.118, 0.165] |
| State before the step | 0.073 [0.058, 0.092] | 0.150 [0.129, 0.175] |
| State + its held-out losses | 0.065 [0.053, 0.080] | 0.153 [0.133, 0.177] |
| State + losses + released checkpoint | 0.063 [0.051, 0.077] | 0.150 [0.130, 0.176] |
| State + losses + released checkpoint + earlier actions | 0.063 [0.051, 0.078] | 0.146 [0.127, 0.170] |
| Mean absolute effect (the error of predicting no change) | 0.538 | 0.975 |

| Difference in MAE | Steps after a pruning | Steps before any pruning |
|---|---|---|
| History only minus action only | -0.276 [-0.298, -0.254], p < 0.001, 6/6 | -0.037 [-0.056, -0.023], p < 0.001, 6/6 |
| State minus history only | -0.059 [-0.072, -0.044], p < 0.001, 6/6 | +0.011 [+0.008, +0.013], p < 0.001, 0/6 |
| Adding the held-out losses before the step | -0.008 [-0.016, -0.003], p 0.009, 6/6 | +0.003 [-0.000, +0.006], p 0.067, 2/6 |
| Adding the released checkpoint | -0.003 [-0.005, -0.001], p 0.011, 6/6 | -0.003 [-0.006, +0.001], p 0.147, 4/6 |
| Adding the earlier actions | +0.000 [-0.001, +0.002], p 0.639, 4/6 | -0.004 [-0.007, -0.001], p 0.015, 5/6 |
| All three additions together | -0.011 [-0.019, -0.005], p < 0.001, 6/6 | -0.004 [-0.007, -0.001], p 0.029, 6/6 |

## By the number of earlier actions

| Model | 1 earlier action (n 4,593) | 2 earlier actions (n 2,389) | 3 earlier actions (n 710) |
|---|---|---|---|
| Action only | 0.306 [0.286, 0.325] | 0.444 [0.404, 0.489] | 0.011 [0.009, 0.013] |
| History only (nothing measured in between) | 0.153 [0.136, 0.173] | 0.137 [0.121, 0.157] | 0.009 [0.006, 0.012] |
| State before the step | 0.130 [0.113, 0.151] | 0.073 [0.056, 0.096] | 0.013 [0.009, 0.020] |
| State + its held-out losses | 0.129 [0.113, 0.148] | 0.065 [0.051, 0.084] | 0.011 [0.008, 0.015] |
| State + losses + released checkpoint | 0.126 [0.109, 0.146] | 0.062 [0.049, 0.081] | 0.011 [0.008, 0.014] |
| State + losses + released checkpoint + earlier actions | 0.123 [0.108, 0.143] | 0.062 [0.049, 0.081] | 0.011 [0.008, 0.015] |
| Mean absolute effect (the error of predicting no change) | 0.875 | 0.566 | 0.027 |

| Difference in MAE | 1 earlier action | 2 earlier actions | 3 earlier actions |
|---|---|---|---|
| History only minus action only | -0.152 [-0.167, -0.136], p < 0.001, 6/6 | -0.308 [-0.338, -0.279], p < 0.001, 6/6 | -0.002 [-0.003, -0.000], p 0.031, 5/6 |
| State minus history only | -0.023 [-0.030, -0.016], p < 0.001, 6/6 | -0.063 [-0.081, -0.044], p < 0.001, 6/6 | +0.004 [+0.002, +0.009], p < 0.001, 0/6 |
| Adding the held-out losses before the step | -0.002 [-0.006, +0.002], p 0.437, 4/6 | -0.009 [-0.016, -0.003], p 0.005, 6/6 | -0.002 [-0.006, +0.000], p 0.200, 4/6 |
| Adding the released checkpoint | -0.003 [-0.005, -0.001], p 0.028, 5/6 | -0.003 [-0.005, -0.000], p 0.055, 5/6 | -0.001 [-0.001, +0.000], p 0.156, 6/6 |
| Adding the earlier actions | -0.002 [-0.004, -0.000], p 0.040, 6/6 | +0.000 [-0.001, +0.001], p 0.883, 2/6 | -0.000 [-0.001, +0.001], p 0.835, 3/6 |
| All three additions together | -0.007 [-0.011, -0.004], p < 0.001, 6/6 | -0.011 [-0.019, -0.005], p < 0.001, 6/6 | -0.003 [-0.007, -0.000], p 0.040, 5/6 |

## The part of the state that the text prompt prints

The LLM's prompt (`code/wm/predictor.py`) prints 40 of the state fields of a node: the probe line and the block means. It leaves out the
sparsity fields, the spread over blocks and how much training happened since the released checkpoint. To see whether
that loses something for a later step, the same tree model was fitted on the printed part alone, and on the printed
part plus the sparsity of the four slots.

| Model | All steps with a history (n 7,692) | Steps after a pruning (n 4,818) | Steps before any pruning (n 2,874) |
|---|---|---|---|
| State as the text prompt prints it | 0.101 [0.086, 0.119] | 0.074 [0.059, 0.092] | 0.147 [0.130, 0.167] |
| The same plus the sparsity of the four slots | 0.102 [0.088, 0.120] | 0.071 [0.056, 0.090] | 0.154 [0.138, 0.174] |
| Full state record (the "State before the step" row above) | 0.102 [0.086, 0.121] | 0.073 [0.058, 0.092] | 0.150 [0.129, 0.175] |

| Difference in MAE | All steps with a history | Steps after a pruning | Steps before any pruning |
|---|---|---|---|
| Full state record minus the printed part | +0.001 [-0.003, +0.005], p 0.761, 3/6 | -0.001 [-0.004, +0.003], p 0.711, 4/6 | +0.003 [-0.006, +0.014], p 0.705, 3/6 |
| Adding the sparsity fields to the printed part | +0.001 [-0.001, +0.003], p 0.301, 2/6 | -0.003 [-0.004, -0.001], p 0.017, 4/6 | +0.007 [+0.003, +0.012], p 0.007, 0/6 |
| Printed part minus history only | -0.034 [-0.043, -0.023], p < 0.001, 6/6 | -0.058 [-0.070, -0.045], p < 0.001, 6/6 | +0.008 [-0.004, +0.017], p 0.174, 1/6 |

| Model | 1 earlier action (n 4,593) | 2 earlier actions (n 2,389) | 3 earlier actions (n 710) |
|---|---|---|---|
| State as the text prompt prints it | 0.128 [0.112, 0.147] | 0.075 [0.058, 0.097] | 0.016 [0.011, 0.022] |
| The same plus the sparsity of the four slots | 0.132 [0.117, 0.150] | 0.071 [0.055, 0.094] | 0.013 [0.009, 0.019] |
| Full state record (the "State before the step" row above) | 0.130 [0.113, 0.151] | 0.073 [0.056, 0.096] | 0.013 [0.009, 0.020] |

| Difference in MAE | 1 earlier action | 2 earlier actions | 3 earlier actions |
|---|---|---|---|
| Full state record minus the printed part | +0.002 [-0.003, +0.009], p 0.574, 3/6 | -0.001 [-0.005, +0.002], p 0.442, 5/6 | -0.002 [-0.003, -0.001], p < 0.001, 6/6 |
| Adding the sparsity fields to the printed part | +0.004 [+0.001, +0.007], p 0.028, 0/6 | -0.003 [-0.006, -0.001], p 0.011, 5/6 | -0.003 [-0.004, -0.001], p 0.002, 5/6 |
| Printed part minus history only | -0.025 [-0.035, -0.015], p < 0.001, 6/6 | -0.062 [-0.078, -0.044], p < 0.001, 6/6 | +0.007 [+0.004, +0.011], p < 0.001, 0/6 |

- Over all steps the printed part does about as well as the full record: +0.001 [-0.003, +0.005] here, between -0.003 and +0.001 over the 3 model settings, never significant.
- After a pruning (4,818 steps; the nodes before them are 30% to 50% sparse), adding the sparsity fields to the printed part lowers the error in every setting: -0.003 [-0.004, -0.001] here (p 0.017, 4 of 6 seeds), between -0.001 and -0.005 over the settings.
- Before any pruning (2,874 steps; every node before them has a sparsity below 0.00001) the same addition changes the error by +0.007 [+0.003, +0.012] here, between -0.002 and +0.007 over the settings. The models are fitted on all steps together, so this is not a clean control: it shows that the addition moves the error where the new columns hardly vary, by about as much as it gains after a pruning, and it does not say why.
- By position, the gap shows most on the last action of a four-action program (n 710, small effects): the full record minus the printed part is -0.002 [-0.003, -0.001] here (p < 0.001, 6 of 6 seeds), between -0.005 and -0.000 over the settings.

So this check does not show that the printed part is enough, and it does not show a clear loss either: the differences
are a few thousandths and change sign between groups and settings. A control with shuffled columns would say how much
of that the fit produces on its own. The sparsity of a node follows from the program, so a prompt can state it at no
cost. Whether the LLM reads it off the other statistics is not tested here.

## Notes

- Replicate noise of a step's effect. 2,900 of the scored steps have a replicate run; the two measured effects of a step differ by mean 0.024, median 0.004, 90th percentile 0.063; mean by last action: prune 0.037, recover 0.033, quantize 0.004. For 2,740 of them the replicate repeats the whole program, so its effect of the step is its own node minus its own node before, and the number also carries the difference between the two nodes before the step (mean 0.024). For the other 160 the replicate starts from the very same node, which is the noise of one step from one fixed node: mean 0.020 (recover 0.025 on 126 steps, quantize 0.001 on 34 steps). The loss after the step alone, measured twice, differs by mean 0.025 (prune 0.041, recover 0.016, quantize 0.020).
- Share of the split gain in the model that reads everything (one fit on all steps): model card and action 45%, state 37%, held-out losses before the step 3%, released checkpoint 11%, earlier actions 4%.
- Settings: LightGBM 4.7.0, L1 objective, 1000 trees, learning rate 0.03, 15 leaves, mean of 3 seeds. Per-step predictions: `markov_steps.csv`.

## Other settings

The main settings were fixed before any result was seen. The same test was then run with two other model settings, to see
that the picture does not hang on them (all steps with a history).

| Settings | State | Everything | State minus history only | All three additions together | Adding the earlier actions |
|---|---|---|---|---|---|
| Main (above) | 0.102 | 0.094 | -0.033 [-0.041, -0.024], p < 0.001 | -0.008 [-0.013, -0.004], p < 0.001 | -0.001 [-0.003, +0.000], p 0.098 |
| Larger trees (2000 trees, 31 leaves, learning rate 0.02) | 0.091 | 0.084 | -0.018 [-0.024, -0.011], p < 0.001 | -0.007 [-0.011, -0.004], p < 0.001 | -0.001 [-0.003, +0.000], p 0.101 |
| Squared-error objective instead of L1 | 0.095 | 0.087 | -0.017 [-0.026, -0.008], p 0.003 | -0.008 [-0.013, -0.004], p < 0.001 | -0.003 [-0.004, -0.001], p 0.001 |
