# Held-out stage: what changes at the last checkpoint

In the held-out stage setting the predictors train on three checkpoints of each run (steps 4k, 16k and
64k) and are scored on the last one (step 143k). `single_action.md` and `by_length.md` show that every method is worse
here than in the other settings. This page says why, and what helps. Labels are v3, train and val units only.

## The last checkpoint behaves differently

Figure: `figures/fig_stage_shift.png`. Mean change in held-out C4 loss (nats per token) of the same single action at the
four checkpoints, Pythia-160M, mean over the seeds that have the action at that checkpoint (every action and model size:
`stage_shift.csv`):

| Action | 4k | 16k | 64k | 143k (scored) |
|---|---|---|---|---|
| Pruning, Wanda, 50% | +0.225 | +0.327 | +0.513 | +1.683 |
| Pruning, SparseGPT, 2:4 | +0.313 | +0.573 | +0.900 | +2.167 |
| Quantization, RTN, 4 bit | +0.027 | +0.062 | +0.105 | +0.470 |
| Quantization, GPTQ, 4 bit | +0.013 | +0.025 | +0.048 | +0.229 |
| Continued pretraining | -0.066 | -0.040 | -0.025 | +0.477 |
| Full fine-tuning (r = 0.3) | -0.069 | -0.047 | -0.035 | +0.170 |
| LoRA, rank 16 | -0.045 | -0.031 | -0.024 | +0.096 |

- Pruning and quantization: up to step 64k the damage grows by about 1.5 to 2.3 times when the step count grows four
  times. From 64k to the last checkpoint (2.2 times the steps) it grows by 2.4 to 4.8 times.
- More training: it lowers the loss at 4k, 16k and 64k and raises it at the last checkpoint.
- Pythia-70M shows the same. On Pythia-410M pruning and quantization jump in the same way, and the training actions end
  near zero at the last checkpoint.

Between the first three checkpoints the effect of an action follows the run closely. A check without a model: leave out
step 16k and read each single action off the straight line (in log steps) between its values at 4k and 64k on the same
run. On the 143 single actions that are measured at all three checkpoints the error is 0.036 and Kendall tau 0.97. The
same reading between 16k and the last checkpoint misses step 64k by 0.27. So the difficulty is the last checkpoint, not
the training stage as such.

A predictor that has seen only the first three checkpoints therefore predicts too little damage on the last one. On the
279 single actions of the held-out stage setting:

| Method | Effect MAE | Mean error (prediction minus measured) |
|---|---|---|
| TabPFN-3.5 | 0.517 | -0.517 |
| LLM one-shot | 0.608 | -0.598 |
| LLM in-context | 0.375 | -0.293 |

These are plain averages over the 279 units; `single_action.md` averages within each checkpoint first, so its numbers
differ in the third decimal. Almost all of the error has one sign. The ranking of the programs within a checkpoint suffers less (Kendall tau 0.68 to
0.71 in `single_action.md`).

## A few measurements on the new checkpoint help

A control without a model. On each new checkpoint three single actions are measured: one pruning, one quantization and
one training action. Every other single action is predicted as its own value at step 64k, scaled by what the measured
action of the same kind did between step 64k and the last checkpoint. The 54 measured actions are left out, 225 single
actions are scored:

| | Effect MAE | Kendall tau |
|---|---|---|
| Copy of the value at step 64k | 0.495 | 0.678 |
| The same, scaled with the three measured actions | 0.279 | 0.736 |
| TabPFN-3.5, no measurement on the new checkpoint | 0.486 | 0.689 |
| LLM one-shot, no measurement on the new checkpoint | 0.589 | 0.648 |

Three measurements per checkpoint remove about 44% of the error of the copy rule. The models in this table did not see
the measurements, so it shows what the measurements add, not which model is better.
