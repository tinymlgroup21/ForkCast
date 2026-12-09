# Tutorial: use the ForkCast dataset and evaluate predictors

The ForkCast dataset holds more than 12,000 compressed checkpoints, each made by running a program of 1 to 4
actions (prune, quantize, recover, continue pretraining) on an open model. Each one was measured: held-out loss on
four text sets, zero-shot accuracy, and 80 statistics of its weights, activations and gradients. This tutorial
shows how to load the data, run the benchmark, add your own predictor, and train ForkCast.

Steps 1 to 4 run on a laptop. Step 5 needs GPUs.

## 1. Install

```bash
git clone https://github.com/tinymlgroup21/ForkCast.git && cd ForkCast
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## 2. Download the data

```bash
hf download tinyml111/forkcast_db --repo-type dataset --local-dir data/forkcast_db_v3 \
    --include "plan/*" "splits/*" "v3/*"
```

This gets the registry of parents and splits, and the v3 labels that every result uses. The data is a tree per
parent model:

```
data/forkcast_db_v3/
  plan/parents.json                         every parent: Hugging Face repo and revision
  splits/units.jsonl                        every (parent, program) unit and whether it is train, val or test
  v3/nodes/<parent>/root/labels.json        the parent itself
  v3/nodes/<parent>/<node>/labels.json      a compressed checkpoint: loss, accuracy, state
  v3/nodes/<parent>/<node>/node.json        the action that made it from its parent node
```

[data.md](data.md) describes every file and field.

## 3. Load it as a table

Turning the tree into two flat tables takes one command:

```bash
forkcast-eval build-tables --config configs/v3.yaml
```

It writes:

- `results/v3/data/unit_table.parquet`: one row per (parent, program);
- `results/v3/data/transition_table.parquet`: one row per single action, from the node before to the node after.

```python
import json
import pandas as pd

units = pd.read_parquet("results/v3/data/unit_table.parquet")
units[["parent", "program_json", "n_actions", "y0_c4", "d_c4"]].head()

# the change in held-out C4 loss (d_c4, nats/token) by the last action of the program
units.groupby("last_op")["d_c4"].describe()

# one program across all Pythia-160M checkpoints
prog = json.dumps([{"method": "wanda", "op": "prune", "sparsity": 0.5}], sort_keys=True)
units[(units.program_json == prog) & (units.parent.str.contains("160m"))][["parent", "stage", "d_c4"]]
```

The main columns:

| Column | What it is |
|---|---|
| `y0_c4` | the parent's held-out loss on C4 |
| `d_c4` | the change after the program (the main target) |
| `d_fwe`, `d_wikitext`, `d_wiki26` | the change on FineWeb-Edu, WikiText-103 and Wikipedia pages from 2026 |
| `dacc_<task>` | the change in zero-shot accuracy, on endpoints |
| `d_c4_se` | the standard error of `d_c4` |
| `d_c4_rep` | the change measured again in a re-run, where one exists (the noise floor) |

The tables also hold the parent's model card and state columns: the inputs a predictor may use.

## 4. Evaluate predictors

The benchmark asks one question: given a parent and a program, predict `d_c4`. It does this on five held-out
splits, and each split withholds something different from training:

| Split | Trained on | Scored on |
|---|---|---|
| `heldout_seed` | Pythia seeds 1–5 | Pythia seed 6 |
| `new_programs` | 90% of the programs | the other 10% |
| `heldout_stage` | Pythia steps 4k–64k | step 143k |
| `heldout_size` | Pythia 70M and 160M | Pythia 410M |
| `new_family` | Pythia | SmolLM2 and Qwen3 |

Run every built-in baseline on every split and write all the tables:

```bash
forkcast-eval all-cpu --config configs/v3.yaml
```

The tables go to `results/v3/tables/`. The ones to read first:

- `T2_label_accuracy.md`: the error of every method;
- `T3_ranking.md`: how well each method ranks the programs of one parent;
- `T1b_noise_floor.md`: how close two runs of the same program come, the best any method can do.

To try things quickly, use the synthetic dataset instead. It has the same layout and finishes in about a minute.
It has only a few parents, so most splits show `n/a (too_few_parents)`. The `loso` split (leave one seed out) has
numbers:

```bash
python tests/fixtures/make_synthetic.py data/synthetic
forkcast-eval all-cpu --config configs/synthetic.yaml
```

### Add your own predictor

A predictor is a class with `fit` and `predict`. Put it in `forkcast_eval/methods/`. The smallest example is the
program-mean baseline in `forkcast_eval/methods/trivial.py`:

```python
from forkcast_eval.methods.base import Method
from forkcast_eval.predictions import make_rows

class MyMethod(Method):
    name = "my_method"

    def fit(self, train_units, train_transitions, config, rng):
        self.mean = train_units["d_c4"].mean()             # learn anything from the training rows

    def predict(self, score_units, transitions, mode):
        pred = self.mean + 0 * score_units["y0_c4"].to_numpy()
        return make_rows(score_units, "d_c4", mode, pred, q10=pred, q90=pred, n_train=1)
```

Register it in `METHOD_MODULES` in `forkcast_eval/methods/base.py`
(`"my_method": "forkcast_eval.methods.my_method:MyMethod"`). Then score it and rebuild the tables:

```bash
forkcast-eval fit-predict --config configs/v3.yaml --method my_method \
    --split heldout_seed,new_programs,heldout_stage,heldout_size,new_family,loso
forkcast-eval table --config configs/v3.yaml --table all
```

Your method now appears next to the baselines in every table. The harness never shows a method the test units.

## 5. Train ForkCast

ForkCast is a causal LM fine-tuned on text pairs. Each pair is a checkpoint and a program in, the effects out. The
dataset contains these pairs for every held-out setting, in `sync/text_v3/<setting>/{train,calib,score}.jsonl`. One
pair, shortened (Pythia-70M):

```
Model: a decoder-only transformer with 0.07B parameters, 6 layers, width 512, 8 heads (8 KV), vocab 50304; checkpoint.
Probe: probe_nll=3.547, probe_nll_q0.1=0.1809, ..., logit_entropy=3.533, logit_margin=1.396, attn_entropy=2.176.
Blocks (mean over blocks): attn_in.w_rms=0.0792, attn_in.w_max_over_rms=14.4, attn_in.w_kurtosis=17.9, ...
Program: prune with wanda to 50% unstructured.
Predict c4, fwe, wiki, w26 (change in held-out NLL, nats/token):
→ c4=+0.540 fwe=+0.517 wiki=+0.580 w26=+0.552
```

Install the GPU requirements, then download one setting and the base model:

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126   # pick your CUDA version
pip install -r code/env/requirements.txt
hf download tinyml111/forkcast_db --repo-type dataset --local-dir data/forkcast_db_v3 --include "sync/text_v3/seed/*"
hf download Qwen/Qwen3.5-9B --local-dir models/Qwen3.5-9B
cd code
export LLMWM_PROMPT=prompt_masked          # hide model names, so the model has to read the numbers
TEXT=../data/forkcast_db_v3/sync/text_v3/seed
```

Train, then score on the held-out units:

```bash
torchrun --nproc_per_node 8 -m wm.predictor train ../models/Qwen3.5-9B $TEXT/train.jsonl ../ckpt/forkcast \
    --epochs 5 --lr 5e-6 --val $TEXT/calib.jsonl
python -m wm.predictor eval ../ckpt/forkcast/ep5 $TEXT/score.jsonl --calib $TEXT/calib.jsonl \
    --out ../ckpt/forkcast/eval --shared 1
```

Training saves one checkpoint per epoch (`ep1` … `ep5`). Scoring samples 32 answers per unit and takes the median.
It writes effect MAE, Kendall τ, top-1 and regret to `../ckpt/forkcast/eval/`. On a single GPU, start with a small
base model such as `Qwen/Qwen3-0.6B`, or add `--lora 16`.

The trained folder `../ckpt/forkcast/ep5` is what [the ForkCast tutorial](tutorial_forkcast.md) uses to forecast
programs for new models.

Leave `sync/text_v3_stack_t35/` and the `tabpfn35_oof` files out of training. They contain TabPFN-3.5 predictions,
and its license does not allow training on them.

## 6. Reproduce our numbers

[reproduce.md](reproduce.md) maps every result file in `results/` to the command that produced it. The fastest
check takes seconds and needs no download:

```bash
bash reproduce.sh
```

## Going further

- **A new compression method.**
  1. Write the function in `code/wm/compress.py`.
  2. Add it to the action menu in `code/wm/programs.py`.
  3. Describe it in one sentence in `METHOD_TEXT` in `code/wm/predictor.py`, so ForkCast can read about it.
  4. Measure checkpoints with `python -m wm.node PARENT_DIR OUT_DIR 'ACTION_JSON'`.
- **A new model family.**
  1. Register its checkpoints in `code/wm/parents.py`.
  2. Build the probe and held-out text with `code/data/prepare.py`.
  3. Measure programs as above.

[code/README.md](../code/README.md) lists every module.
