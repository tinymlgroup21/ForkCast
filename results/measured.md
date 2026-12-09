# Measured results (no model)

Computed from the v3 labels of the train and val units of Pythia 70M / 160M / 410M (seeds 1-6), SmolLM2-135M / 360M and
Qwen3-0.6B. Effect = change in held-out C4 loss against the parent, nats per token. Intervals: 95% bootstrap over
training runs, given where at least 6 runs stand behind a number.

## Dataset summary

| Item | Value |
|---|---|
| Parent checkpoints | Qwen3-0.6B-Base: 1, SmolLM2-135M: 4, SmolLM2-360M: 4, pythia-160m: 54, pythia-410m: 54, pythia-70m: 54 (total 171) |
| Labelled nodes (train / val programs and the nodes on their paths) | 12383 |
| Replicate pairs (the same node measured twice) | 4272 |
| Labelled train / val programs | 8610: 2762 with 1 action, 3126 with 2 actions, 1914 with 3 actions, 808 with 4 actions |
| Labels per node | held-out loss on 4 text sets; 80 state fields; zero-shot accuracy on 8 tasks (where measured) |
| Median absolute effect of a program | 0.296 |

Actions in the labelled programs (number of uses):

| Type | Action | Uses |
|---|---|---|
| continue | continued training | 685 |
| prune | magnitude 2:4 | 711 |
| prune | magnitude 30% | 735 |
| prune | magnitude 50% | 742 |
| prune | sparsegpt 2:4 | 644 |
| prune | sparsegpt 30% | 528 |
| prune | sparsegpt 50% | 872 |
| prune | wanda 2:4 | 569 |
| prune | wanda 30% | 570 |
| prune | wanda 50% | 956 |
| quantize | gptq 4-bit | 1164 |
| quantize | gptq 6-bit | 593 |
| quantize | gptq 8-bit | 564 |
| quantize | rtn 4-bit | 688 |
| quantize | rtn 8-bit | 590 |
| recover | LoRA rank 16 | 2043 |
| recover | LoRA rank 32 | 1286 |
| recover | LoRA rank 8 | 1244 |
| recover | full fine-tune r 0.1 | 1469 |
| recover | full fine-tune r 0.3 | 1335 |

## Noise floor

Absolute difference of the effect between a node and its replicate, by the kind of the last action.

| Last action | Pairs | Mean | Median | 90th percentile |
|---|---|---|---|---|
| continue | 56 | 0.020 | 0.001 | 0.054 |
| prune | 1281 | 0.038 | 0.011 | 0.101 |
| quantize | 1249 | 0.019 | 0.002 | 0.047 |
| recover | 1686 | 0.013 | 0.002 | 0.035 |
| all | 4272 | 0.022 | 0.003 | 0.057 |

## Order effects

The same two actions on the same parent in both orders: effect of the first order minus effect of the second.

| Pair | Stage | Pairs | Runs | Mean order effect | Median | Share with the sign of the mean | Mean absolute |
|---|---|---|---|---|---|---|---|
| prune then recover, minus recover then prune | all stages | 98 | 20 | -1.101 [-1.369, -0.685] | -0.438 | 0.99 | 1.101 |
| prune then recover, minus recover then prune | early (step 4k, 16k) | 11 | 9 | -0.414 [-0.835, -0.109] | -0.101 | 1.00 | 0.414 |
| prune then recover, minus recover then prune | middle (64k to 100k) | 11 | 9 | -0.890 [-1.463, -0.369] | -0.289 | 1.00 | 0.890 |
| prune then recover, minus recover then prune | late (110k to 143k) | 36 | 14 | -0.843 [-1.035, -0.471] | -0.546 | 0.97 | 0.844 |
| prune then recover, minus recover then prune | SmolLM2 / Qwen3 | 40 | 3 | -1.581 (under 6 runs: no interval) | -0.412 | 1.00 | 1.581 |
| prune then recover, minus recover then prune (then quantize) | all stages | 4 | 4 | -0.163 (under 6 runs: no interval) | -0.073 | 1.00 | 0.163 |
| prune then recover, minus recover then prune (then quantize) | middle (64k to 100k) | 2 | 2 | -0.073 (under 6 runs: no interval) | -0.073 | 1.00 | 0.073 |
| prune then recover, minus recover then prune (then quantize) | SmolLM2 / Qwen3 | 2 | 2 | -0.253 (under 6 runs: no interval) | -0.253 | 1.00 | 0.253 |

## Interactions

Two actions in sequence against each alone, on the same parent: effect(A then B) - effect(A) - effect(B). Zero means
the two effects add up.

| Earlier then later | Stage | Programs | Runs | Mean interaction | Median | Share with the sign of the mean |
|---|---|---|---|---|---|---|
| continue then prune | all stages | 226 | 21 | -0.434 [-0.535, -0.341] | -0.221 | 0.77 |
| continue then prune | early (step 4k, 16k) | 43 | 18 | +0.023 [+0.020, +0.025] | +0.022 | 0.98 |
| continue then prune | middle (64k to 100k) | 69 | 18 | -0.223 [-0.284, -0.168] | -0.140 | 0.97 |
| continue then prune | late (110k to 143k) | 94 | 18 | -0.866 [-1.049, -0.701] | -0.894 | 1.00 |
| continue then prune | SmolLM2 / Qwen3 | 20 | 3 | -0.117 (under 6 runs: no interval) | -0.062 | 0.65 |
| continue then quantize | all stages | 38 | 16 | -0.040 [-0.067, -0.017] | -0.008 | 0.82 |
| continue then quantize | early (step 4k, 16k) | 5 | 5 | +0.000 (under 6 runs: no interval) | +0.000 | 0.80 |
| continue then quantize | middle (64k to 100k) | 10 | 8 | -0.031 [-0.060, -0.011] | -0.015 | 0.90 |
| continue then quantize | late (110k to 143k) | 13 | 8 | -0.070 [-0.150, -0.019] | -0.010 | 1.00 |
| continue then quantize | SmolLM2 / Qwen3 | 10 | 3 | -0.029 (under 6 runs: no interval) | -0.010 | 0.80 |
| prune then quantize | all stages | 332 | 21 | -0.030 [-0.050, -0.014] | -0.002 | 0.69 |
| prune then quantize | early (step 4k, 16k) | 53 | 18 | -0.001 [-0.003, +0.001] | -0.001 | 0.70 |
| prune then quantize | middle (64k to 100k) | 85 | 18 | -0.020 [-0.034, -0.009] | -0.005 | 0.66 |
| prune then quantize | late (110k to 143k) | 122 | 18 | -0.078 [-0.117, -0.050] | -0.044 | 0.76 |
| prune then quantize | SmolLM2 / Qwen3 | 72 | 3 | +0.016 (under 6 runs: no interval) | -0.001 | 0.39 |
| prune then recover | all stages | 498 | 21 | -1.109 [-1.243, -0.975] | -0.783 | 1.00 |
| prune then recover | early (step 4k, 16k) | 86 | 18 | -0.270 [-0.318, -0.221] | -0.140 | 1.00 |
| prune then recover | middle (64k to 100k) | 135 | 18 | -1.095 [-1.280, -0.901] | -0.712 | 1.00 |
| prune then recover | late (110k to 143k) | 218 | 18 | -1.469 [-1.707, -1.258] | -1.152 | 1.00 |
| prune then recover | SmolLM2 / Qwen3 | 59 | 3 | -1.037 (under 6 runs: no interval) | -0.266 | 1.00 |
| recover then prune | all stages | 340 | 21 | -0.259 [-0.342, -0.179] | -0.126 | 0.71 |
| recover then prune | early (step 4k, 16k) | 62 | 15 | +0.037 [+0.028, +0.047] | +0.011 | 0.98 |
| recover then prune | middle (64k to 100k) | 83 | 18 | -0.204 [-0.279, -0.134] | -0.142 | 0.89 |
| recover then prune | late (110k to 143k) | 145 | 18 | -0.509 [-0.644, -0.381] | -0.492 | 0.95 |
| recover then prune | SmolLM2 / Qwen3 | 50 | 3 | +0.011 (under 6 runs: no interval) | -0.000 | 0.46 |
| recover then quantize | all stages | 315 | 21 | -0.048 [-0.064, -0.033] | -0.007 | 0.80 |
| recover then quantize | early (step 4k, 16k) | 55 | 18 | +0.000 [-0.000, +0.000] | +0.000 | 0.60 |
| recover then quantize | middle (64k to 100k) | 87 | 18 | -0.021 [-0.029, -0.014] | -0.009 | 0.91 |
| recover then quantize | late (110k to 143k) | 138 | 18 | -0.096 [-0.128, -0.069] | -0.082 | 0.96 |
| recover then quantize | SmolLM2 / Qwen3 | 35 | 3 | -0.000 (under 6 runs: no interval) | -0.000 | 0.54 |

Prune then quantize, by method (at least 6 programs):

| Programs | n | Mean interaction | Median |
|---|---|---|---|
| magnitude 2:4 then gptq 4-bit | 11 | -0.044 [-0.136, +0.020] | +0.012 |
| magnitude 2:4 then rtn 4-bit | 10 | -0.018 [-0.257, +0.196] | -0.085 |
| magnitude 30% then gptq 4-bit | 11 | -0.033 [-0.064, +0.001] | -0.001 |
| magnitude 30% then gptq 6-bit | 9 | -0.018 [-0.049, +0.000] | -0.000 |
| magnitude 30% then rtn 4-bit | 8 | -0.132 [-0.216, -0.052] | -0.111 |
| magnitude 50% then gptq 4-bit | 11 | -0.085 [-0.129, -0.047] | -0.080 |
| magnitude 50% then gptq 6-bit | 7 | +0.001 [-0.003, +0.004] | -0.000 |
| magnitude 50% then rtn 4-bit | 9 | -0.117 [-0.171, -0.067] | -0.090 |
| sparsegpt 2:4 then gptq 4-bit | 6 | -0.048 [-0.111, -0.005] | -0.016 |
| sparsegpt 2:4 then gptq 6-bit | 8 | +0.002 [-0.004, +0.007] | +0.001 |
| sparsegpt 2:4 then rtn 4-bit | 8 | -0.051 [-0.155, +0.028] | -0.018 |
| sparsegpt 30% then rtn 4-bit | 8 | -0.027 [-0.044, -0.010] | -0.018 |
| sparsegpt 50% then gptq 4-bit | 81 | -0.048 [-0.068, -0.029] | -0.014 |
| sparsegpt 50% then rtn 4-bit | 6 | -0.036 [-0.116, +0.029] | -0.011 |
| wanda 30% then gptq 4-bit | 8 | -0.016 [-0.053, +0.019] | -0.005 |
| wanda 30% then rtn 4-bit | 8 | -0.019 [-0.037, -0.006] | -0.008 |
| wanda 50% then gptq 4-bit | 11 | +0.023 [-0.009, +0.053] | +0.006 |
| wanda 50% then rtn 4-bit | 10 | -0.047 [-0.117, +0.017] | -0.005 |
