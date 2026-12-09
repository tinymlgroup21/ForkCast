# Related work

Papers grouped by what the project uses them for.

## 1. Compression and recovery methods (our actions)

| Paper | Venue | Why it matters |
|---|---|---|
| [SparseGPT](https://arxiv.org/abs/2301.00774) (Frantar & Alistarh) | ICML 2023 | one-shot second-order pruning; one of our pruners |
| [Wanda](https://arxiv.org/abs/2306.11695) (Sun et al.) | ICLR 2024 | magnitude x activation pruning, no weight update; our other pruner |
| [GPTQ](https://arxiv.org/abs/2210.17323) (Frantar et al.) | ICLR 2023 | 3-4 bit weight PTQ with error feedback; main quantizer |
| [AWQ](https://arxiv.org/abs/2306.00978) (Lin et al.) | MLSys 2024 | activation-aware weight-only quantization |
| [QuaRot](https://arxiv.org/abs/2404.00456) (Ashkboos et al.) | NeurIPS 2024 | rotations remove outliers; 4-bit weights, activations, KV cache |
| [LLM-Pruner](https://arxiv.org/abs/2305.11627) (Ma et al.) | NeurIPS 2023 | structured pruning + short LoRA recovery |
| [Sheared LLaMA](https://arxiv.org/abs/2310.06694) (Xia et al.) | ICLR 2024 | structured pruning + continued pretraining |
| [Minitron](https://arxiv.org/abs/2407.14679) (Muralidharan et al.) | NeurIPS 2024 | width/depth pruning + distillation |
| [LoRA](https://arxiv.org/abs/2106.09685) (Hu et al.) | ICLR 2022 | low-rank recovery fine-tuning |
| [QLoRA](https://arxiv.org/abs/2305.14314) (Dettmers et al.) | NeurIPS 2023 | LoRA on a 4-bit base: recovery after quantization |
| [EvoPress](https://arxiv.org/abs/2410.14649) (Sieberling et al.) | ICML 2025 | per-layer sparsity / bit-width search |

## 2. Order and interaction of compression steps

| Paper | Venue | Why it matters |
|---|---|---|
| [Prune-then-quantize or quantize-then-prune?](https://arxiv.org/abs/2603.18426) (Kim et al.) | ICLR 2026 | order matters; milder step first |
| [Sparsity and quantization interplay](https://arxiv.org/abs/2405.20935) (Harma et al.) | ICLR 2025 | errors compound, order is not free |
| [Compression ordering for LLMs](https://arxiv.org/abs/2511.19495) (Chhawri et al.) | arXiv 2025 | prune, distill, quantize worked best on Qwen2.5-3B |
| [P² law](https://arxiv.org/abs/2411.10272) (Chen et al.) | ACL 2025 | post-training loss after pruning from size, tokens, rate |
| [Joint structural pruning + mixed precision](https://arxiv.org/abs/2606.07819) (La et al.) | arXiv 2026 | decides pruning and bit-widths together |

## 3. Predicting the outcome of compression

| Paper | Venue | Why it matters |
|---|---|---|
| [AMC](https://arxiv.org/abs/1802.03494) (He et al.) | ECCV 2018 | RL picks layer-wise compression ratios |
| [HAQ](https://arxiv.org/abs/1811.08886) (Wang et al.) | CVPR 2019 | RL mixed precision with hardware feedback |
| [APQ](https://arxiv.org/abs/2006.08509) (Wang et al.) | CVPR 2020 | accuracy predictor for joint arch/prune/quant search |
| [Pruning LLMs via accuracy predictor](https://arxiv.org/abs/2309.09507) (Ji et al.) | arXiv 2023 | predictor-guided pruning search, no recovery |
| [Capability scaling-down laws](https://arxiv.org/abs/2610.02462) (Cheng et al.) | arXiv 2026 | closest prior: compression response vs size and stage |
| [PTQ scaling laws](https://arxiv.org/abs/2410.12119) (Xu et al.) | ENLSP @ NeurIPS 2024 | statistical model predicts quantized performance |
| [Scaling laws for precision](https://arxiv.org/abs/2411.04330) (Kumar et al.) | ICLR 2025 | PTQ damage grows with pretraining data |
| [Low-bit quantization favors undertrained LLMs](https://arxiv.org/abs/2411.17691) (Ouyang et al.) | ACL 2025 | 1,500+ quantized checkpoints across training |
| [Training dynamics and PTQ robustness](https://arxiv.org/abs/2510.06213) (Catalan-Tatjer et al.) | ICLR 2026 | LR decay, not data volume, drives quantization error |

## 4. Predicting training outcomes

| Paper | Venue | Why it matters |
|---|---|---|
| [Freeze-thaw BO](https://arxiv.org/abs/1406.3896) (Swersky et al.) | arXiv 2014 | which partial runs to pause or resume |
| [Learning-curve extrapolation](https://www.ijcai.org/Abstract/15/487) (Domhan et al.) | IJCAI 2015 | early stopping from partial curves |
| [LC-PFN](https://arxiv.org/abs/2310.20447) (Adriaensen et al.) | NeurIPS 2023 | in-context curve extrapolation in one forward pass |
| [Hyperband](https://jmlr.org/papers/v18/16-558.html) (Li et al.) | JMLR 2018 | multi-fidelity baseline |
| [BOHB](https://arxiv.org/abs/1807.01774) (Falkner et al.) | ICML 2018 | Hyperband + model-based sampling |
| [DyHPO](https://arxiv.org/abs/2202.09774) (Wistuba et al.) | NeurIPS 2022 | deep-kernel GP over curves decides what to continue |
| [Scaling law with LR annealing](https://arxiv.org/abs/2408.11029) (Tissue et al.) | NeurIPS 2025 | loss curve under LR schedules |
| [Multi-power law](https://arxiv.org/abs/2503.12811) (Luo et al.) | ICLR 2025 | loss under unseen LR schedules |
| [Hyperparameter laws for continued pretraining](https://arxiv.org/abs/2606.05610) (Zhou et al.) | arXiv 2026 | sets CPT hyperparameters from a checkpoint's loss |
| [Population based training](https://arxiv.org/abs/1711.09846) (Jaderberg et al.) | arXiv 2017 | copies and perturbs live checkpoints, closest to forking |
| [Pretraining indicators vs fine-tuning outcomes](https://arxiv.org/abs/2504.12491) (Zeng et al.) | arXiv 2025 | predicts fine-tuning results from 50 pretraining configs |
| [Predicting emergent capabilities by finetuning](https://arxiv.org/abs/2411.16035) (Snell et al.) | arXiv 2024 | fine-tuning as a probe of future ability |
| [Overtrained LMs are harder to fine-tune](https://arxiv.org/abs/2503.19206) (Springer et al.) | arXiv 2025 | training history changes the response to later training |
| [Micro-interventions for training response](https://arxiv.org/abs/2609.08618) (Liu et al.) | arXiv 2026 | short forked interventions as a state, across families |

## 5. Checkpoint-aware search and planning

| Paper | Venue | Why it matters |
|---|---|---|
| [Forecasting Model Search](https://arxiv.org/abs/2406.18630) (Mehta et al.) | ECCV 2024 Workshops | checkpoint weights into a deep-kernel GP; closest surrogate, baseline |
| [Planning ahead for HPO](https://arxiv.org/abs/2110.08028) (Jomaa et al.) | arXiv 2021 | model-based RL with probabilistic surrogates |
| [PlaNet](https://arxiv.org/abs/1811.04551) (Hafner et al.) | ICML 2019 | latent dynamics + planning |
| [PETS](https://arxiv.org/abs/1805.12114) (Chua et al.) | NeurIPS 2018 | probabilistic ensembles + MPC |
| [DreamerV3](https://arxiv.org/abs/2301.04104) (Hafner et al.) | Nature 2025 | world model, imagined rollouts |
| [MuZero](https://arxiv.org/abs/1911.08265) (Schrittwieser et al.) | Nature 2020 | learned model + search |

## 6. LLMs and pretrained models as predictors

| Paper | Venue | Why it matters |
|---|---|---|
| [OmniPred](https://arxiv.org/abs/2402.14547) (Song et al.) | TMLR 2024 | LM trained as a regressor on text-encoded (config, metric) pairs |
| [Decoding-based regression](https://arxiv.org/abs/2501.19383) (Song & Bahri) | TMLR 2025 | why numbers decoded as text work as a regression head |
| [LLAMBO](https://arxiv.org/abs/2402.03921) (Liu et al.) | ICLR 2024 | in-context LLM surrogate for Bayesian optimization |
| [TabPFN v2](https://doi.org/10.1038/s41586-024-08328-6) (Hollmann et al.) | Nature 2025 | pretrained tabular predictor; strong same-feature baseline |

## 7. Predicting from weights (model zoos)

| Paper | Venue | Why it matters |
|---|---|---|
| [Predicting accuracy from weights](https://arxiv.org/abs/2002.11448) (Unterthiner et al.) | arXiv 2020 | simple weight statistics already predict accuracy |
| [Model Zoos](https://arxiv.org/abs/2209.14764) (Schürholt et al.) | NeurIPS 2022 D&B | zoo datasets and protocol; small CNNs |
| [Sparsified model zoo twins](https://arxiv.org/abs/2304.13718) (Honegger et al.) | arXiv 2023 | one pruning action applied to a whole zoo |
| [SANE](https://proceedings.mlr.press/v235/schurholt24a.html) (Schürholt et al.) | ICML 2024 | weight-space embeddings across network sizes |
| [G.pt](https://arxiv.org/abs/2209.12892) (Peebles et al.) | arXiv 2022 | generative model over 23M checkpoints |

## 8. Open checkpoint suites (where our parents come from)

| Paper | Venue | Why it matters |
|---|---|---|
| [Pythia](https://arxiv.org/abs/2304.01373) (Biderman et al.) | ICML 2023 | 70M-12B, same data order, many checkpoints |
| [PolyPythias](https://arxiv.org/abs/2503.09543) (van der Wal et al.) | ICLR 2025 | 9 extra seeds per size: replicate runs |
| [OLMo 2](https://arxiv.org/abs/2501.00656) (Team OLMo) | arXiv 2024 | 7B-32B with data, logs and intermediate checkpoints |
| [Olmo 3](https://arxiv.org/abs/2512.13961) (Team Olmo) | arXiv 2025 | 7B/32B, every stage released |
| [LLM360](https://arxiv.org/abs/2312.06550) | arXiv 2023 | Amber 7B with code, data and checkpoints |
| [DataDecide](https://arxiv.org/abs/2504.11393) | ICML 2025 | 1,050 small runs across data recipes |
| [Gemstones](https://arxiv.org/abs/2502.06857) | NeurIPS 2025 | 4,000+ checkpoints, width/depth and LR ablations |
| [EvoLM](https://arxiv.org/abs/2506.16029) (Qi et al.) | NeurIPS 2025 | 100+ models across pretrain, CPT, SFT, RL stages |
| [Llama 3](https://arxiv.org/abs/2407.21783) / [Qwen3](https://arxiv.org/abs/2505.09388) | arXiv 2024 / 2025 | 7-8B families for transfer |

## 9. Benchmarks and tools to borrow protocol from

| Paper / tool | Venue | Why it matters |
|---|---|---|
| [HPO-B](https://arxiv.org/abs/2106.06257) | NeurIPS D&B 2021 | splits and protocol for transfer HPO |
| [HPOBench](https://arxiv.org/abs/2109.06716) | NeurIPS D&B 2021 | raw, surrogate and tabular variants of the same tasks |
| [YAHPO Gym](https://arxiv.org/abs/2109.03670) | AutoML Conf 2022 | surrogate multi-fidelity benchmarks |
| [LCBench](https://github.com/automl/LCBench) | github | 2,000 configs x 35 datasets, full curves |
| [PD1 / HyperBO](https://arxiv.org/abs/2109.08215) | JMLR 2024 | tuning curves of modern deep nets |
| [TaskSet](https://arxiv.org/abs/2002.11887) | arXiv 2020 | 1,000+ tasks, 29M training curves |
| [NAS-Bench-201](https://arxiv.org/abs/2001.00326) | ICLR 2020 | tabular benchmark with training logs |
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | Zenodo 2021 | downstream metrics |
| [LLMC](https://github.com/ModelTC/llmc) | github | compression toolkit, many PTQ methods in one place |
