# Dataset summary

v3 labels, the models of the main evaluation, train and val programs only. Counts come from the
program registry.

| Item | Value |
|---|---|
| Model families and sizes | Pythia 70M, 160M, 410M (seeds 1-6, 9 training stages each); SmolLM2-135M and 360M (4 checkpoints each); Qwen3-0.6B |
| Parent checkpoints | 171 (Pythia 162, SmolLM2 8, Qwen3 1) |
| Train and val programs | 8,610 (train 6,477, val 2,133) |
| Programs by length | 1 action: 2,762; 2 actions: 3,126; 3 actions: 1,914; 4 actions: 808 |
| Labelled nodes (the programs and the nodes on their paths) | 12,383 |
| Distinct actions | 25 (table below) |
| Labels per node | held-out loss on 4 text sets (FineWeb-Edu, C4, WikiText-103, Wikipedia articles created in 2026); 80 state fields; zero-shot accuracy on 8 tasks |

Pythia stages: steps 4k, 16k, 64k, 80k, 100k, 110k, 120k, 130k and 143k. Budget B is one unit of training steps
(256 steps); r is the learning rate as a fraction of the pretraining peak.

## Actions and how often they occur in the train and val programs

| Type | Action | Uses |
|---|---|---|
| Continue | continued training, budget B | 685 |
| Prune | magnitude, 2:4 | 711 |
| Prune | magnitude, 30% | 735 |
| Prune | magnitude, 50% | 742 |
| Prune | sparsegpt, 2:4 | 644 |
| Prune | sparsegpt, 30% | 528 |
| Prune | sparsegpt, 50% | 872 |
| Prune | wanda, 2:4 | 569 |
| Prune | wanda, 30% | 570 |
| Prune | wanda, 50% | 956 |
| Quantize | gptq, 4 bit | 1164 |
| Quantize | gptq, 6 bit | 593 |
| Quantize | gptq, 8 bit | 564 |
| Quantize | rtn, 4 bit | 688 |
| Quantize | rtn, 8 bit | 590 |
| Recover | LoRA, rank 16, budget B | 1326 |
| Recover | LoRA, rank 16, budget B/2 | 717 |
| Recover | LoRA, rank 32, budget B | 630 |
| Recover | LoRA, rank 32, budget B/2 | 656 |
| Recover | LoRA, rank 8, budget B | 622 |
| Recover | LoRA, rank 8, budget B/2 | 622 |
| Recover | full fine-tune, r 0.1, budget B | 831 |
| Recover | full fine-tune, r 0.1, budget B/2 | 638 |
| Recover | full fine-tune, r 0.3, budget B | 685 |
| Recover | full fine-tune, r 0.3, budget B/2 | 650 |
