# Tutorial: choose how to compress your model with ForkCast

You have a language model and a size you want it to reach, for example 50% of the weights pruned and the rest
stored in 4 bits. There are dozens of **recipes** that get you there, and they cost different amounts of quality:

- a different pruning method (Wanda or SparseGPT);
- a different quantizer (RTN or GPTQ);
- a short fine-tune (LoRA or full) to recover, before or after pruning;
- continued pretraining first.

Finding the best recipe by trying them takes a GPU run and an evaluation per recipe. ForkCast forecasts the quality
cost of every recipe in minutes, so you only run the best few.

![How ForkCast works](img/overview.png)

ForkCast first measures your checkpoint: its size and shape, how it does on a fixed probe text, and statistics of
its weights, activations and gradients, block by block. It writes these as text, together with one recipe, and a
fine-tuned LLM reads that text and predicts how much the held-out loss will change.

## 1. Install

```bash
git clone https://github.com/tinymlgroup21/ForkCast.git && cd ForkCast
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126   # pick your CUDA version
pip install -r code/env/requirements.txt
cd code
```

A GPU is recommended. Small models (up to a few hundred million parameters) also run on a CPU, just more slowly.

## 2. Get a ForkCast model

You need a trained ForkCast model, which is a folder of model weights. We have not published ours yet. Until we
do, train one from the dataset with [the dataset tutorial, step 5](tutorial_dataset.md#5-train-forkcast). Below,
`FORKCAST` stands for the path to that folder.

## 3. Pick a target and forecast

```bash
python -m wm.forecast EleutherAI/pythia-160m --target 50%+4bit --predictor $FORKCAST
```

Replace `EleutherAI/pythia-160m` with your own model. Any causal LM on the Hugging Face Hub works, and so does a
local folder.

`--target` is the size you want to reach:

| Target | Meaning |
|---|---|
| `4bit`, `6bit`, `8bit` | quantize every weight to this many bits |
| `30%`, `50%` | prune this share of the weights (unstructured) |
| `2:4` | prune 2 of every 4 weights, the pattern sparse GPU kernels speed up |
| `50%+4bit`, `2:4+4bit`, … | both: prune, then quantize |

The script does four things:

1. **It measures your model.** The first run downloads 64 rows of probe text (FineWeb-Edu) and caches them. This is
   the same text the dataset was measured on.
2. **It lists every recipe that reaches the target.** That means up to 3 steps by default, 88 recipes for
   `50%+4bit`.
3. **It asks ForkCast 32 times per recipe.** The median is the forecast and the 10%–90% spread is the range.
4. **It ranks the recipes.** It also compares the top recipe with the **default recipe**: SparseGPT to the target
   sparsity, then GPTQ to the target bits, the standard choice if you had no forecast.

The output looks like this (the numbers here are only an illustration):

```
== 50% sparse + 4-bit: 88 recipes

  forecast      80% range       GPU-h  recipe
    +0.236  [+0.203, +0.268]    0.12  recover with LoRA rank 16 for 1 B then prune with sparsegpt to 50% unstructured then quantize weights with gptq to 4-bit ...
    +0.241  [+0.216, +0.284]    0.12  prune with sparsegpt to 50% unstructured then recover with LoRA rank 8 for 1 B then quantize ...
    ...
  ForkCast's pick: recover with LoRA rank 16 for 1 B then prune with sparsegpt ... (+0.236, 0.12 GPU-h)
  Default recipe:  prune with sparsegpt to 50% unstructured then quantize ... (+0.399, 0.00 GPU-h): the pick is forecast 0.163 nats/token better
```

`forecast.csv` has every recipe, with all four held-out sets: C4, FineWeb-Edu, WikiText, and Wikipedia pages
from 2026.

**Not sure which target?** Leave out `--target`. You get the best recipe for each of `4bit`, `50%`, `2:4` and
`50%+4bit` side by side, which shows how much quality each extra step of compression costs on your model.

To see what ForkCast reads, without a ForkCast model, add `--dry-run`. This works on a laptop:

```bash
python -m wm.forecast EleutherAI/pythia-70m --target 50%+4bit --dry-run --device cpu
```

## 4. Read the forecast

The forecast is the **change in held-out loss**, in nats per token. 0 means no change, and +0.1 means the
compressed model's perplexity is about 10% higher. Lower is better. All recipes for one target give a model of the
same size, so the question is only which one loses the least. For that, the order matters more than the exact
values:

![What the scores mean](img/metrics_example.png)

In this made-up example, ForkCast misjudges recipes B and C by up to 0.20, and so swaps them. It still picks the
right best recipe (A), at zero regret. This is how we score ForkCast on real held-out data, always comparing recipes
for the same target on the same checkpoint:

- The ForkCast model alone picks the true best recipe 81% of the time.
- When it misses, its pick is close: the mean regret is 0.010 nats/token.
- See [the results](../README.md#results).

How far to trust it:

- **The ranking is more reliable than the size.** Use the forecast to shortlist, then run the top two or three.
- **Errors are largest where the data is thinnest.** That means models much larger than those in the training data
  (most have under 1B parameters), model families it never saw, and the most aggressive targets. The plot below
  shows forecast against measured effects on held-out checkpoints. The hollow points are the hardest case, a later
  training stage than any seen in training, where every method predicts too little damage.

![Forecast against measured effect](../results/figures/fig_predicted_vs_measured.png)

## 5. Quality against cost

Recipes with a recovery step usually lose less quality but cost training time. The `GPU-h` column estimates the
time each recipe takes on your model, from the cost model in `wm/cost.py`. Set `LLMWM_PEAK_FLOPS` to your GPU's
dense bf16 peak; the default is 1e15. To keep only recipes you can afford, add a budget:

```bash
python -m wm.forecast MODEL --target 50%+4bit --budget 0.5 --predictor $FORKCAST     # at most 0.5 GPU-hours
```

## 6. More options

| Option | What it does |
|---|---|
| `--max-actions 4` | also consider 4-step recipes (528 for `50%+4bit`; slower) |
| `--target 4bit,2:4+4bit` | several targets in one run |
| `--top 20` | show more recipes per target (the CSV always has all of them) |
| `--programs mine.json` | forecast your own list of programs instead of a target (format below) |
| `--revision step100000` | a branch, tag or commit of the model on the Hub |
| `--state-out m.json`, then `--state m.json` | measure once, then forecast again without re-measuring |
| `--samples 64` | more samples per recipe, for a smoother range |
| `--device cpu` | force the CPU |

A program file is a list of programs, and each program is a list of actions in order:

```json
[
  [{"op": "prune", "method": "sparsegpt", "sparsity": 0.5},
   {"op": "train", "kind": "lora", "rank": 16, "budget": 1},
   {"op": "quant", "method": "gptq", "bits": 4, "act_order": true}]
]
```

The possible actions are:

- `prune` with `wanda` or `sparsegpt`, at `0.3`, `0.5` or `"2:4"`;
- `quant` with `rtn` at 4 or 8 bits, or `gptq` at 4, 6 or 8 bits;
- `train` with `kind` set to:
  - `lora`: `rank` 8, 16 or 32;
  - `ft`: full fine-tuning, with learning rate `r` 0.1 or 0.3 of the pretraining peak;
  - `cpt`: continued pretraining.

  All training uses a `budget` of 0.5 or 1, in units of 256 steps.

The steps must come in this order: continued pretraining first, then recovery, at most one prune, recovery again,
and quantization last. `python -m wm.forecast --help` lists everything.
