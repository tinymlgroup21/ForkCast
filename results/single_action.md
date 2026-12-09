# Single-action results

Each model predicts the change in held-out C4 loss (nats per token) caused by one action on a parent
checkpoint. Labels are v3, train and val units only. Each column trains on part of the data and scores units the model
never saw: held-out seed (Pythia seed 6), new programs (10% of the programs of the seed 1-5
parents), held-out stage (train up to step 64k, score step 143k), held-out size (train 70M and 160M, score 410M), new
family (train Pythia, score SmolLM2-135M / 360M and Qwen3-0.6B). "pending" = still running.

Generated from the training results on 01 Dec 2026. Per-unit predictions: `single_action_predictions.csv`.

## Effect MAE (nats per token, lower is better)

| Method | Held-out seed (n 486) | New programs (n 58) | Held-out stage (n 279) | Held-out size (n 779) | New family (n 54) |
|---|---|---|---|---|---|
| Noise floor (replicates) | 0.010 | 0.009 | 0.020 | 0.004 | 0.006 |
| Parent copy | 0.704 | 0.100 | 1.002 | 0.539 | 0.550 |
| Program mean | 0.311 | 0.640 | 0.703 | 0.304 | 0.192 |
| Lookup | 0.106 | 0.640 | 0.702 | 0.304 | 0.192 |
| Trend rule (no model) | - | - | 0.381 | - | - |
| GBDT (quantile) | 0.086 | 0.015 | 0.568 | 0.161 | 0.254 |
| TabPFN-3.5 | 0.092 | 0.016 | 0.515 | 0.100 | 0.216 |
| TabDPT | 0.091 | 0.017 | 0.348 | 0.148 | 0.198 |
| LLM in-context | 0.094 | 0.024 | 0.373 | 0.153 | 0.291 |
| LLM one-shot | 0.092 | 0.015 | 0.607 | 0.157 | 0.184 |
| LLM stepwise | 0.101 | 0.027 | 0.591 | 0.149 | 0.149 |
| LLM stepwise (forward format) | - | - | 0.360 | - | - |
| LLM stepwise (trend line) | - | - | - | 0.096 | - |
| LLM runs + trend line | - | - | - | 0.095 | - |
| LLM + GBDT + TabPFN-3.5 | 0.079 | 0.015 | 0.515 | 0.099 | 0.149 |
| LLM + GBDT + TabDPT | 0.083 | 0.015 | 0.348 | 0.138 | 0.149 |

## Kendall tau per parent (higher is better)

| Method | Held-out seed (n 486) | New programs (n 58) | Held-out stage (n 279) | Held-out size (n 779) | New family (n 54) |
|---|---|---|---|---|---|
| Noise floor (replicates) | 0.959 | 1.000 | 0.944 | 0.982 | 0.995 |
| Parent copy | - | - | - | - | - |
| Program mean | 0.816 | - | 0.695 | 0.786 | 0.593 |
| Lookup | 0.902 | - | 0.681 | 0.786 | 0.593 |
| Trend rule (no model) | - | - | 0.706 | - | - |
| GBDT (quantile) | 0.927 | 0.942 | 0.698 | 0.906 | 0.541 |
| TabPFN-3.5 | 0.936 | 0.937 | 0.710 | 0.887 | 0.641 |
| TabDPT | 0.926 | 0.930 | 0.704 | 0.891 | 0.632 |
| LLM in-context | 0.910 | 0.934 | 0.692 | 0.854 | 0.624 |
| LLM one-shot | 0.928 | 0.938 | 0.681 | 0.884 | 0.751 |
| LLM stepwise | 0.922 | 0.881 | 0.698 | 0.881 | 0.747 |
| LLM stepwise (forward format) | - | - | 0.693 | - | - |
| LLM stepwise (trend line) | - | - | - | 0.882 | - |
| LLM runs + trend line | - | - | - | 0.907 | - |
| LLM + GBDT + TabPFN-3.5 | 0.938 | 0.942 | 0.710 | 0.887 | 0.747 |
| LLM + GBDT + TabDPT | 0.933 | 0.942 | 0.704 | 0.908 | 0.747 |

## Top-1 within the same compression target (higher is better)

| Method | Held-out seed (n 486) | New programs (n 58) | Held-out stage (n 279) | Held-out size (n 779) | New family (n 54) |
|---|---|---|---|---|---|
| Noise floor (replicates) | 0.978 | - | 0.967 | 0.989 | 1.000 |
| Parent copy | 0.388 | - | 0.393 | 0.390 | 0.402 |
| Program mean | 0.913 | - | 0.906 | 0.854 | 0.672 |
| Lookup | 0.927 | - | 0.906 | 0.854 | 0.672 |
| Trend rule (no model) | - | - | 0.881 | - | - |
| GBDT (quantile) | 0.964 | - | 0.917 | 0.945 | 0.672 |
| TabPFN-3.5 | 0.972 | - | 0.917 | 0.951 | 0.672 |
| TabDPT | 0.965 | - | 0.917 | 0.973 | 0.672 |
| LLM in-context | 0.930 | - | 0.822 | 0.842 | 0.550 |
| LLM one-shot | 0.934 | - | 0.838 | 0.908 | 0.733 |
| LLM stepwise | 0.927 | - | 0.911 | 0.909 | 0.678 |
| LLM stepwise (forward format) | - | - | 0.878 | - | - |
| LLM stepwise (trend line) | - | - | - | 0.914 | - |
| LLM runs + trend line | - | - | - | 0.910 | - |
| LLM + GBDT + TabPFN-3.5 | 0.979 | - | 0.917 | 0.931 | 0.678 |
| LLM + GBDT + TabDPT | 0.979 | - | 0.917 | 0.931 | 0.678 |

## Regret within the same compression target (nats per token, lower is better)

| Method | Held-out seed (n 486) | New programs (n 58) | Held-out stage (n 279) | Held-out size (n 779) | New family (n 54) |
|---|---|---|---|---|---|
| Noise floor (replicates) | 0.000 | - | 0.002 | 0.000 | 0.000 |
| Parent copy | 0.461 | - | 0.521 | 0.379 | 0.368 |
| Program mean | 0.020 | - | 0.014 | 0.015 | 0.001 |
| Lookup | 0.009 | - | 0.015 | 0.015 | 0.001 |
| Trend rule (no model) | - | - | 0.026 | - | - |
| GBDT (quantile) | 0.003 | - | 0.018 | 0.005 | 0.001 |
| TabPFN-3.5 | 0.003 | - | 0.018 | 0.001 | 0.001 |
| TabDPT | 0.003 | - | 0.015 | 0.000 | 0.003 |
| LLM in-context | 0.009 | - | 0.030 | 0.033 | 0.012 |
| LLM one-shot | 0.001 | - | 0.025 | 0.008 | 0.001 |
| LLM stepwise | 0.009 | - | 0.015 | 0.003 | 0.001 |
| LLM stepwise (forward format) | - | - | 0.024 | - | - |
| LLM stepwise (trend line) | - | - | - | 0.003 | - |
| LLM runs + trend line | - | - | - | 0.003 | - |
| LLM + GBDT + TabPFN-3.5 | 0.000 | - | 0.018 | 0.001 | 0.001 |
| LLM + GBDT + TabDPT | 0.000 | - | 0.015 | 0.001 | 0.001 |

Notes

- Noise floor: the same program measured twice, on the scored units that have a replicate (n per column: 486, 11, 101, 293, 36).
- Lookup: the same program at the same size and stage, mean over the other seeds. Off the training grid it has no exact match: on a held-out size and on a new family it equals the program mean, on a held-out stage it is the mean over the other stages of the same size.
- LLM one-shot: Qwen3.5-9B fine-tuned on (parent state, program) to the program's effect. LLM stepwise: the same base with LoRA (rank 16) on (state before the step, the step) to that step's effect; its learning rate (1e-4, 2e-4 or 4e-4) and its number of epochs (1 to 7) are chosen on held-in calibration rows, not on the scored units. For one action the two read the same input.
- LLM in-context: the same base model with no fine-tuning at all. Its prompt lists 32 training rows of the column with their measured effects, then the unit to predict. The rows are the nearest ones: the same program first, then the same methods with other settings, then the same last method (rows of the same model family before other families), and within each group the nearest in model size and training stage; the nearest row comes last. The first two characters of the answer (`c4`) are given to the model, the same for every unit, so that it stays in the answer format. 32 answers are sampled and their median is the prediction. The row shows how much of the accuracy comes from reading examples and how much from fine-tuning.
- LLM + GBDT + TabPFN-3.5: a weighted mean of LLM stepwise, GBDT (quantile) and TabPFN-3.5. The three weights (steps of 0.1, adding up to 1) are chosen for each training run on the other runs of the same column, as the weights with the lowest effect MAE there, so no unit helps choose its own weights. Where one weight is 1, the row is that model. Weights chosen: held-out seed: LLM stepwise 0.3 to 0.4, GBDT 0.1 to 0.4, TabPFN-3.5 0.3 to 0.5; new programs: GBDT 1; held-out stage: TabPFN-3.5 1; held-out size: LLM stepwise 0.1 to 0.2, GBDT 0 to 0.1, TabPFN-3.5 0.8 to 0.9; new family: LLM stepwise 1.
- TabDPT: a second tabular foundation model (TabDPT 1.3.2, default settings), given the same training rows and the same features as TabPFN-3.5.
- LLM + GBDT + TabDPT: the rule of the row above with TabDPT in place of TabPFN-3.5, so no TabPFN output goes into it. Weights chosen: held-out seed: LLM stepwise 0.2 to 0.3, GBDT 0.1 to 0.6, TabDPT 0.2 to 0.6; new programs: GBDT 1; held-out stage: TabDPT 1; held-out size: LLM stepwise 0.3 to 0.6, GBDT 0 to 0.2, TabDPT 0.3 to 0.5; new family: LLM stepwise 1.
- Trend rule (held-out stage only, no model): the same action's mean measured effect at step 64k on the same model size (mean over the training runs), carried on to step 143k at a growth rate per log step taken from the training rows (the median over the training rows of the same action, or of the same kind of action when there are fewer than four). Nothing is fitted on the scored units.
- LLM stepwise (forward format), held-out stage only: the LLM stepwise set-up trained only on single actions applied to released checkpoints. Every prompt also lists the same action's mean measured effect at the earlier stages of the same model size, the gap in log steps to the checkpoint, and the straight line through the last two of those values carried on to it. Training, validation and test prompts are built the same way, so the model always looks back at earlier stages, as the test asks it to. The row is the mean of the seeds' predictions. Effect MAE of each seed on its own: seed 0 0.355, seed 1 0.374, seed 2 0.359.
- LLM stepwise (trend line), held-out size only: the LLM stepwise set-up on the same training rows as LLM stepwise. Every prompt of a single action on a released checkpoint also gets one line: the action's effect fitted on the probe statistics and the training stage over the training rows of the same action (a regression on the log of the effect), carried to the checkpoint. Seeds so far: 3; the row is the mean of their predictions.
- LLM runs + trend line, held-out size only: the mean of the row above and of six other runs of the fine-tuned LLM (LLM stepwise, three seeds, and a prompt variant that also lists nearby cells of the training table, three seeds). Nothing from TabPFN-3.5 goes into it.
- Top-1 and regret: when several programs share the lowest predicted effect, the pick counts as a random one among them (the average over the tied programs). Parent copy predicts one value for every program of a parent, so its pick is a random program.
- LLM in-context, how much the draws matter: the row is one draw of 32 answers per unit. An earlier run (other draws, the answer not started) differed in MAE by at most 0.02 on four columns and by 0.08 on the new family (0.209 then, 0.291 now); two units whose 32 answers are spread widely carry most of that difference.
- New programs: each parent has only one held-out single-action program, so MAE and tau there are computed over all units pooled, and top-1 and regret are not defined ("-"). Program mean and lookup have never seen these programs and predict one constant for them, so they have an MAE but no tau.
- New programs (n 58) and new family (n 54) have few single-action units, so their numbers move more than the others.
