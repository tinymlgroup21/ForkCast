"""Law-style parametric baselines: one law from the compression and forgetting literature per action kind,
fitted on the single-action programs among a view's training rows; a longer program predicts the sum of its steps.

  python -m wm.laws ROWS.jsonl [--version v1|v2] [--target heldout_c4] [--boot 1000] [--fit log|nls] [--out OUT.json]
  python -m wm.laws --selfcheck

Every step of a program is evaluated at its parent's D (tokens_seen: the tokens the checkpoint has seen; a sealed family
whose card and report state none: D_IMPUTED) and N (its parameters, plan/parents.json), also after a prune
(a quantization after a prune uses the same quantization law):

  quant    d = C D^a / N^b exp(-bits / g)       per method (rtn, gptq): the post-training-quantization law of Kumar
                                                et al. 2024 (arXiv 2411.04330, eq. 2; their GPTQ fit, App. K: C 0.0598,
                                                a 0.507, b 0.344, g 0.591, with non-embedding N)
  prune    d = C D^a / N^b exp(s / g) k^[2:4]   per method (wanda, sparsegpt): the same form in the sparsity s. 2:4 is
                                                s = 0.5 times a fitted factor k; per method this is the same model as a
                                                separate constant for 2:4, written so that k is the cost of the 2:4
                                                pattern over 50% unstructured at the same D and N
  train    d = s0 + C D^a / P^b / T^c           per kind and multiplier (ft r 0.1 / 0.3, LoRA rank 8 / 16 / 32, cpt):
                                                the forgetting law of Kalajdzievski 2024 (arXiv 2401.05605, eq. 6), a
                                                power law in the fine-tuned parameters P (ft_params) and the update
                                                steps T = budget x 256, shifted by s0; what changed: TRAIN_LAW below
  program  the sum of its steps' effects, every step at the parent's D and N (no interaction term; how far additivity
           holds: section 3 of results/analysis_v2.md)
  fallback a fit key with < MIN_ROWS single-action training rows predicts their mean effect; a quant or prune method
           without any (an unseen one: test_F, the dev `method` folds) gets the law pooled over the seen methods of
           its operation, at its own bits or sparsity; another key without any, the mean of the op's single-action rows; counted per view

Fitting: quant and prune by least squares on log(max(d, FLOOR)), linear in the constants (`--fit nls`: nonlinear least
squares on d in nats instead, started from the log-space solution); training by nonlinear least squares on d (scipy
least_squares, trust region), since the shift has no log-space form. Why log space: FIT below. Each step's columns:
`columns`; the fit: `fit_law`.
Scores as in wm.baselines: wm.metrics with compression-target groups and 95% bootstrap CIs over parents, on
val (also per stratum) and every dev split of wm.dataset.views; the dev mean of the evaluation protocol (docs/evaluation_spec.md)
(wm.metrics.dev_entries). Per-unit predictions go next to --out (<out>_<view>_law.jsonl) in wm.baselines' format, for wm.compare.
Per view the output also has the fitted constants, the fallback counts, the error by program kind and the mean
residual of every single-action fit per stage (where the laws do not fit).
"""
import argparse
import itertools
import json
import math
import os
import re
from collections import Counter, defaultdict

import numpy as np

from .dataset import usable, views
from .metrics import comp_target, dev_entries, dev_mean, dev_split, summary

REPO = "."
MIN_ROWS = 8  # a fit key with fewer single-action training rows predicts their mean effect
FLOOR = 1e-4  # nats: the log-space fit clips d here (8-bit effects are 0 to 3e-3, a few of them <= 0)
D0, N0 = 1e11, 1e8  # reference point of C_ref, the effect at D0 tokens, N0 (or P0 = N0) parameters, 4 bits, 50%, T = 256

# FIT: quant and prune in log space because that fit is the more stable one (checked on the training rows of the val
# view, v1 and v2, 23 Nov). Refitted on 100 bootstrap resamples of the parents, the log-space exponents move by an SD of
# 0.05-0.07 (a) and 0.06-0.09 (b); the NLS ones by 0.08-0.32 and 0.08-0.19 (GPTQ a: 90% interval 0.18-0.98), because
# NLS weighs rows by their nats and a few large late-stage and non-Pythia effects carry the fit. FLOOR barely matters:
# 1e-5 and 1e-4 give the same constants within 0.05; only 1e-3, the size of the 8-bit effects, moves g (to 0.84-0.98).
# NLS is numerically sound too (a generic start and the log-space start reach the same optimum) and scores about the
# same (v2 dev mean, NLS vs log: Kendall tau 0.567 vs 0.557, regret 0.185 vs 0.203, top-1 0.483 vs 0.411, nearly all
# of it one parent's group in the 70-unit programs view; effect MAE lower in log space on seed and size).
# The log-space GPTQ exponents on v2 (a 0.51, b 0.34, g 0.70) are close to Kumar et al.'s (0.507, 0.344, 0.591).

# ---------------------------------------------------------------------------------------------------------------
# D: tokens seen


PYTHIA_TOKENS_PER_STEP = 1024 * 2048  # 2,097,152
# Olmo 3, model cards allenai/Olmo-3-1025-7B and allenai/Olmo-3-1125-32B (research_parent_data.md section 1): stage 1
# dolma3 mix (7B: dolma3_mix-6T-1025, 5.93T, "97.53%+ of total pretraining budget"; 32B: dolma3_mix-5.5T-1125, 5.50T),
# stage 2 Dolmino midtraining 100B, stage 3 Longmino long context 50B (7B) / 100B (32B). The 7B mix is named "6T" but
# has 5.93T; the stage-1 counts agree with the final steps (1,413,814 x 4,194,304 = 5.93T; 656,000 x 8,388,608 = 5.50T).
OLMO3 = {"Olmo-3-1025-7B": (5.93e12, 100e9, 50e9), "Olmo-3-1125-32B": (5.50e12, 100e9, 100e9)}
# the sealed families of v3 (test_C, one base checkpoint each; Granite 3.3 in stage 2), D from the model
# card or the report it links (research_sealed_v3.md and research_round2-4_v3.md name the repos and revisions);
# None: neither states a count, and D_IMPUTED is used
SEALED_TOKENS = {
    "croissant": 2.99e12,  # CroissantLLMBase card: "the checkpoint after 190k steps (2.99 T) tokens"; arXiv 2402.00786: 3T
    "danube3": 4.0e12,  # arXiv 2407.09276: "H2O-Danube3-500M, trained on 4T tokens" (stages of 2.8T, 1.15T and 0.05T)
    "gpt3fi": 3.0e11,  # gpt3-finnish-large card: "All models are trained for 300B tokens" (arXiv 2311.05640, ~8 epochs)
    "granite33": 1.2e13,  # granite-3.3-2b-base / -8b-base cards: "# Training tokens | 12T | 12T"
    "kanana15": 4.35e11,  # its own tokens, as Kakao counts a distilled model: Kanana Nano 2.1B "0.3T" of distillation
    # (arXiv 2502.18934 Table 5; pruned from Kanana 8B, which saw 3T) + the 1.5 recipe's 100B, up to 10B and ~25B
    # long-context tokens (tech.kakao.com/posts/707, 2025-05-23); with the 8B's 3T it would be 3.4e12
    "lfm25": 2.8e13,  # LFM2.5-350M-Base card: "Training budget: 28T tokens" (cumulative, LFM2's 10T included)
    "llammlein": 3.0e12,  # arXiv 2411.11171 3.2.2: "3T overall tokens seen during training" (1,430,512 x 1024 x 2048)
    "sarashina22": 1.0e13,  # sarashina2.2-1b card: "First, we trained the model on 10 trillion tokens" (the synthetic and the
    # final phase are not quantified)
    "stablelm2": 2009831803933,  # arXiv 2402.17834 Table 1 total ("already includes the number of epochs"); card: "2T"
    "timecapsule": 1.1926e10,  # card: "182,000 steps, about 0.5 epochs" (0.4997) of 2048-token rows; its dataset
    # postgrammar/london-llm-1800 has 11,653,311 rows = 23.87B tokens per epoch (derived)
    "tri": 1.88e12,  # Tri-1.9B-Base card: "Pretrained on ~1.88 trillion tokens"
    "tucano": 2.5e11,  # arXiv 2411.07854 Table 5, Tucano-1b1: "Total Tokens 250B" (480K steps x 524K tokens)
    "ernie45": None,  # card none; ERNIE 4.5 report 3.3.1: "trillions of text-only tokens"
    "internlm25": None,  # card and GitHub none (InternLM2, arXiv 2403.17297 3.3: "2.0T to 2.6T" for 1.8B, 7B and 20B)
    "kl3m": None,  # card none (273 Ventures: a dataset of "approximately 350 billion tokens", not the tokens seen)
    "minicpm5": None,  # card: the decay phases only (200B + 75B + 25B), not the stable phase
    "opencalm": None,  # card and press release none
    "rakuten2": None,  # card and press releases none
    "violet": None,  # card none
}
D_IMPUTED = float(np.median([d for d in SEALED_TOKENS.values() if d]))  # 2.5e12, the median of the stated counts


def tokens_seen(p):
    """D, the training tokens the parent checkpoint has seen; p is an entry of plan/parents.json."""
    fam, rev, base = p["family"], p.get("revision") or "", p["id"].split("@")[0]
    if fam == "pythia":
        # Pythia and PolyPythias: 1024 sequences x 2048 tokens = 2,097,152 tokens per step at every size (Biderman et al.
        # 2023, arXiv 2304.01373, section 2 and Table 1 / App. B; the PolyPythias seeds keep the recipe, arXiv
        # 2503.09543 section 2), so stepN has seen N x 2,097,152: step 143000 = 299.9B, the "about 300B tokens" of
        # research_parent_data.md. pythia-1.4b-deduped takes the same steps (about 1.5 epochs of the 207B-token deduped Pile).
        return int(re.fullmatch(r"step(\d+)", rev).group(1)) * PYTHIA_TOKENS_PER_STEP
    if fam == "smollm2":
        # model cards HuggingFaceTB/SmolLM2-135M / -360M: "trained on 2 [4] trillion tokens", one stage (arXiv 2502.02737
        # section 6); research_parent_data.md quotes the same cards
        if base in ("SmolLM2-135M", "SmolLM2-360M"):
            return {"SmolLM2-135M": 2e12, "SmolLM2-360M": 4e12}[base]
    if fam == "qwen3":
        # arXiv 2505.09388 section 3.1: "All Qwen3 models are trained on ... a total of 36 trillion tokens", one figure for
        # every size. Its stages (section 3.2) are approximate: S1 "over 30 trillion", S2 "about 5T", a long-context stage of
        # "hundreds of billions"; the introduction says "approximately 36 trillion" and "about 30 trillion" for S1.
        return 36e12
    if fam == "olmo2":
        # OLMo-2-0425-1B (arXiv 2501.00656 App. B.1, model card): stage 1 is 4T tokens of OLMo-mix-1124, then a single
        # 50B-token anneal on Dolmino-mix-1124 gives the final model (`main`). Stage-1 checkpoints: 4T x stage_frac
        # (step / 1,907,359). Their revision names carry a count too (tokens210B, 1007B, 4001B, rounded to the billion);
        # 4T x stage_frac is within 0.2% of it, and the last stage-1 checkpoint is named 4001B against the paper's and
        # the card's "4 trillion".
        if p["stage"] == "stage1":
            return 4e12 * p["stage_frac"]
        return 4e12 + 50e9
    if fam == "olmo3":
        s1, s2, s3 = OLMO3[base]
        if p["stage"] == "stage1":
            return s1 * p["stage_frac"]
        if p["stage"] == "stage2":
            # stage2-step47684-mix-round5-from-2T-ckpt is not on the path of the final model: the 7B card lists it among
            # its three domain-tradeoff checkpoints (paper Table 7), "100B midtraining tokens starting from a Stage 1
            # checkpoint that had been trained to 2T tokens" (47,684 x 2,097,152 = 100B), so D = 2T + 100B, not
            # 5.93T + 100B; plan/parents.json records it as stage2 without a stage_frac.
            m = re.search(r"from-(\d+)T-ckpt", rev)
            return (float(m.group(1)) * 1e12 if m else s1) + s2
        return s1 + s2 + s3  # stage3-step11921 (the last stage-3 step, 11,921 x 4,194,304 = 50B) and main
    if fam == "llama3":
        # model cards: Llama 3.1 8B / 70B "~15 trillion tokens"; Llama 3.2 1B / 3B "up to 9 trillion tokens", an upper
        # bound, and both were pruned from Llama 3.1 8B and distilled from 8B / 70B logits, so D understates what they
        # inherit
        return 15e12 if base.startswith("Llama-3.1") else 9e12
    # v3 families (research_v3_families.md sections 0.5 and 2, the model cards); per-step batches as wm.sched
    from .sched import B_PRE, SMOLLM2_BATCH
    step = lambda: int(re.search(r"step-?(\d+)", rev).group(1))
    if fam == "smollm2":
        # intermediate repos: "nb_tokens = nb_step * GBS" (checkpoint README); SmolLM2-1.7B card: "11 trillion tokens"
        return step() * SMOLLM2_BATCH[p["params_nominal"]] if "intermediate" in base else 11e12
    if fam == "tinyllama":
        return {"50K-105b": 105e9, "480k-1T": 1e12, "955k-token-2T": 2e12, "1431k-3T": 3e12}[base.split("-step-")[1]]
    if fam == "olmo1":
        # revision names carry the count (step40000-tokens167B ...); main = step738020-tokens3094B (same weights)
        return float(re.search(r"tokens(\d+)B", rev).group(1)) * 1e9 if "tokens" in rev else 3094e9
    if fam == "pleias":
        # 350M card: "518,000 steps (batch size 1,024) on ... Common Corpus (1,086,324,736,000 tokens)" (= 518,000 x 1,024 x
        # 2,048). 1.2B card: "over three epochs (nearly 5 trillions tokens)" listing 1.6T + 1,086B + 1,086B = 3.77T; the
        # listed epochs are used (the card's own sum; "nearly 5" disagrees with them)
        return 1086324736000 if p["params_nominal"] < 1e9 else 1.6e12 + 2 * 1086324736000
    if fam == "qwen25":
        return 18e12  # arXiv 2412.15115 3.1: "from the 7 trillion tokens used in Qwen2 ... to 18 trillion tokens"
    if fam == "opt":
        return 180e9  # arXiv 2205.01068 2.3: "roughly 180B tokens"
    if fam == "bloom":
        # tags global_stepN: N x the batch of arXiv 2211.05100 Table 3; the releases end at 341B tokens (Table 3)
        return step() * B_PRE[("bloom", p["params_nominal"])] if "global_step" in rev else 341e9
    if fam == "datadecide":
        return step() * B_PRE[("datadecide", p["params_nominal"])]  # stepN x the run's batch (card / 2504.11393 Table 2)
    if fam == "llmjp":
        return 2.1e12  # llm-jp-3 cards: "2.1T tokens" (the training scripts: 2,072,488,058,295)
    if fam == "gemma3":
        return 6e12 if p["params_nominal"] < 5e8 else 2e12  # arXiv 2503.19786 / cards: 270M "6T tokens", 1B "2T tokens"
    if fam in SEALED_TOKENS:
        return SEALED_TOKENS[fam] or D_IMPUTED
    raise ValueError(f"tokens_seen: no token count for {p['id']}")


def ft_params(a, m, n):
    """P, the parameters a training action updates. ft and cpt: all of them (P = N). LoRA: rank x the sum of
    (d_in + d_out) over the linear layers of every decoder block (wm.train: target_modules="all-linear", which leaves out
    the LM head), approximated from the shape in root_model, which has neither head_dim nor the MLP width: head_dim =
    width / heads (true for every family in plan/parents.json except Qwen3-0.6B and -4B, which have 128), MLP width
    4 x width for a plain MLP (GPT-NeoX) and 8/3 x width for a gated one (the SwiGLU convention: exact for SmolLM2,
    2.7 to 5.4 x width elsewhere); GPT-NeoX fuses q, k and v into one layer. Exact for Pythia and SmolLM2; Qwen3-0.6B
    gets 516k per rank against 631k."""
    if a["kind"] != "lora":
        return n
    if not m or not m.get("width"):
        raise ValueError("ft_params: LoRA needs root_model (layers, width, heads, kv_heads, mlp_type)")
    w, L, H, K = (float(m[k]) for k in ("width", "layers", "heads", "kv_heads"))
    hd = w / H
    attn = (w + 3 * w) + 2 * w if m.get("family") == "gpt_neox" else 2 * (w + H * hd) + 2 * (w + K * hd)
    mlp = 3 * (w + 8 * w / 3) if str(m.get("mlp_type", "")).endswith("-gated") else 2 * (w + 4 * w)
    return a["rank"] * L * (attn + mlp)


# ---------------------------------------------------------------------------------------------------------------
# The laws

# TRAIN_LAW. Kalajdzievski 2024 (arXiv 2401.05605) fit forgetting L_f (the cross-entropy of the fine-tuned model against
# the base model's own next-token predictions) on Llama 2 7B chat with LoRA ranks 8-256 and a fixed schedule as
#   L_f(P, N) = -c [(a_f / P)^alpha + (b_f / N)^beta]^rho + s     (eq. 6; N there = our T, the update steps),
# a power law in the fine-tuned parameters P and the steps, shifted by s, rising with both. We keep P, T and the shift
# and change three things:
#   1. the bracket becomes a product of powers, C / P^b / T^c (its first-order form when the two terms are of similar
#      size: [x + y]^rho ~ 2^rho (x y)^(rho / 2)). Within one kind and multiplier our rows have two budgets (T = 128,
#      256; cpt one) and P is fixed by the model shape, so the six constants of eq. 6 cannot be told apart;
#   2. the parent's D enters as in the PTQ law (D^a): our training effects change sign with the stage (C4, v2: about
#      -0.07 at Pythia step 4000, up to +0.5 at step 143000), which a law in P and T alone cannot express;
#   3. the signs of b and c are fitted, not fixed by the form. In the paper forgetting rises with P (more LoRA rank on
#      one model) and with the steps (constant LR); here P grows with the model within one fit, and the steps end in a
#      cosine decay to 0 over the budget. On our rows the signs mostly come out opposite to the paper's: b > 0 in
#      every ft and LoRA fit (the larger the model, the less it forgets; cpt has b near 0, once -0.59), c > 0 in most v2
#      fits (the longer budget ends lower), while LoRA r8 on v1 (constant LR after the warm-up, as in the paper) has c < 0
#      in every view.
# The label is ours too: NLL on C4 against the root's, not the paper's forgetting loss.

FORMS = {"quant": "d = C D^a / N^b exp(-bits / g)", "prune": "d = C D^a / N^b exp(s / g) k^[2:4]",
         "train": "d = s0 + C D^a / P^b / T^c"}
NAMES = {"quant": ("C", "a", "b", "1/g"), "prune": ("C", "a", "b", "1/g", "log k"), "train": ("C", "a", "b", "c")}
INF = float("inf")
# Guards for the NLS fits (lower, upper per column of `columns`; the log-space fit is unbounded); 1/g >= 0: damage falls
# with the bits and rises with the sparsity. The output flags a constant on a guard (`at_bound`). On views whose training
# rows include non-Pythia parents, ft and LoRA r16 / r32 reach b = 4: the fit has no optimum inside, it would make the
# forgetting term vanish for the 135M-600M non-Pythia parents at 2T-36T tokens, whose training effects are near 0 (with
# a guard of 10 b goes to 10 and the val scores move by < 0.003 Kendall tau). Some fits tend to the log-linear limit of
# the form (C -> infinity, s0 -> -infinity, exponents -> 0, i.e. d linear in log D, log P and log T): cpt on v2 views
# with non-Pythia rows, and ft / LoRA r16 / r32 on the v1 stage view, whose training rows stop at D = 134B (step 64000).
BOUNDS = {"quant": ([-INF, -4, -4, 0], [INF, 4, 4, 20]),
          "prune": ([-INF, -4, -4, 0, -10], [INF, 4, 4, 100, 10]),
          "train": ([-INF, -4, -4, -4], [INF, 4, 4, 4])}


def fit_key(a):
    """The law an action belongs to: quant-<method>, prune-<method>, ft-r<r>, lora-r<rank> or cpt."""
    if a["op"] in ("quant", "prune"):
        return f"{a['op']}-{a['method']}"
    return {"lora": f"lora-r{a.get('rank')}", "ft": f"ft-r{a.get('r')}"}.get(a["kind"], a["kind"])


def columns(a, p, m):
    """Columns of the log-linear part of action a's law on parent p (plan/parents.json entry) with root shape m:
    quant [1, log D/D0, -log N/N0, -(bits - 4)]; prune [1, log D/D0, -log N/N0, s - 0.5, 2:4]; train [1, log D/D0,
    -log P/N0, -log T/256]. The law is s0 + exp(theta . columns), with s0 = 0 for quant and prune."""
    xd, xn = math.log(tokens_seen(p) / D0), math.log(p["params"] / N0)
    if a["op"] == "quant":
        return [1.0, xd, -xn, -(float(a["bits"]) - 4.0)]
    if a["op"] == "prune":
        s = a["sparsity"]
        return [1.0, xd, -xn, (0.5 if s == "2:4" else float(s)) - 0.5, float(s == "2:4")]
    return [1.0, xd, -math.log(ft_params(a, m, p["params"]) / N0), -math.log(float(a["budget"]))]  # T / 256 = budget


def fit_law(op, X, y, how="log"):
    """Least-squares fit of one law (theta, and the shift s0 for training). A column that is constant over the rows
    is left out and its coefficient stays 0 (e.g. T for cpt, which has one budget)."""
    from scipy.optimize import least_squares
    X, y = np.asarray(X, float), np.asarray(y, float)
    use = [0] + [j for j in range(1, X.shape[1]) if np.ptp(X[:, j]) > 1e-9]
    Z = X[:, use]
    lo, hi = (np.asarray(b, float)[use] for b in BOUNDS[op])
    ols = lambda t: np.linalg.lstsq(Z, t, rcond=None)[0]
    if op != "train":
        th, s0 = ols(np.log(np.maximum(y, FLOOR))), 0.0
        if how == "nls":
            th = least_squares(lambda t: np.exp(Z @ t) - y, np.clip(th, lo, hi), bounds=(lo, hi)).x
    else:  # the shift is not identified in log space: start below min(d) at three gaps, keep the best NLS solution
        best = None
        for gap in (1e-3, 1e-2, 1e-1):
            s = y.min() - gap
            r = least_squares(lambda q: q[0] + np.exp(Z @ q[1:]) - y, np.r_[s, np.clip(ols(np.log(y - s)), lo, hi)],
                              bounds=(np.r_[-INF, lo], np.r_[INF, hi]))
            if best is None or r.cost < best.cost:
                best = r
        s0, th = float(best.x[0]), best.x[1:]
    theta = np.zeros(X.shape[1])
    theta[use] = th
    err = s0 + np.exp(X @ theta) - y
    rng = [[float(X[:, j].min()), float(X[:, j].max())] for j in (1, 2)]  # log D and log N / P: the clamp variant
    at = [NAMES[op][j] for j, t in zip(use, th) if j and (abs(t - BOUNDS[op][0][j]) < 1e-6 or abs(t - BOUNDS[op][1][j]) < 1e-6)]
    return {"theta": theta.tolist(), "s0": s0, "range": rng, "fixed": [NAMES[op][j] for j in range(1, X.shape[1]) if j not in use],
            "at_bound": at, "rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
            "r2": float(1 - np.sum(err ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12))}


def fit(train, reg, how="log"):
    """Every law fitted on the single-action programs among the training rows (r["y"] = d), and per quant / prune one
    law pooled over its methods, <op>-pooled. Returns {"fits": {key: law or {"fallback": mean}},
    "op_mean": {op: mean single-action d}, "mean": mean d of all rows}."""
    by = defaultdict(list)
    for r in train:
        if len(r["program"]) == 1:
            by[fit_key(r["program"][0])].append(r)
            if r["program"][0]["op"] in ("quant", "prune"):
                by[POOLED[r["program"][0]["op"]]].append(r)
    fits, op_y = {}, defaultdict(list)
    for k, rs in sorted(by.items()):
        op, ys = rs[0]["program"][0]["op"], [r["y"] for r in rs]
        op_y[op] += ys if k not in POOLED.values() else []
        if len(rs) < MIN_ROWS:
            fits[k] = {"op": op, "n": len(rs), "fallback": float(np.mean(ys))}
        else:
            X = [columns(r["program"][0], reg[r["parent"]], r.get("root_model")) for r in rs]
            fits[k] = {"op": op, "n": len(rs), **fit_law(op, X, ys, how)}
    return {"fits": fits, "op_mean": {op: float(np.mean(v)) for op, v in op_y.items()},
            "mean": float(np.mean([r["y"] for r in train])) if train else 0.0}


POOLED = {"quant": "quant-pooled", "prune": "prune-pooled"}  # the law of a method with no training rows


def step_effect(laws, a, p, m, clamp=False):
    """(effect of action a on parent p, True if it came from a fallback: a mean, or for a quant / prune method without
    training rows the law pooled over the seen methods at its own bits or sparsity). clamp: log D and
    log N (P) are held to the range of the fit's training rows, so the law does not extrapolate in them (law-clamp;
    bits and sparsity are not clamped, so the test-only settings still move the prediction)."""
    f, fb = laws["fits"].get(fit_key(a)), False
    if f is None and a["op"] in POOLED:
        f, fb = laws["fits"].get(POOLED[a["op"]]), True
    if f is None:
        return laws["op_mean"].get(a["op"], laws["mean"]), True
    if "theta" not in f:
        return f["fallback"], True
    x = columns(a, p, m)
    if clamp:
        for j, (lo, hi) in zip((1, 2), f["range"]):
            x[j] = min(max(x[j], lo), hi)
    return f["s0"] + math.exp(float(np.dot(f["theta"], x))), fb


def program_effect(laws, r, reg, clamp=False):
    """(sum of the step effects of row r's program at its parent's D and N, keys of the steps that fell back)."""
    p, m = reg[r["parent"]], r.get("root_model")
    eff = [step_effect(laws, a, p, m, clamp) for a in r["program"]]
    return sum(e for e, _ in eff), [fit_key(a) for a, (_, fb) in zip(r["program"], eff) if fb]


VARIANTS = {"law": False, "law-clamp": True}  # selected on the dev mean like every setting (tau, then regret)


def predict(train, score, reg, how="log"):
    """name -> predictions for the score rows (the interface of wm.baselines.predict), fitted on the training rows only."""
    laws = fit(train, reg, how)
    return {v: [program_effect(laws, r, reg, c)[0] for r in score] for v, c in VARIANTS.items()}


def describe(f):
    """A fitted law in the notation of FORMS: C in tokens / parameters / steps as in the papers, C_ref the effect at the
    reference point (D0, N0 = P0, 4 bits, 50% sparsity, T = 256), and the fit's own error on its training rows."""
    if "theta" not in f:
        return {"n": f["n"], "fallback": f["fallback"]}
    t, op = f["theta"], f["op"]
    out = {"form": FORMS[op], "n": f["n"], "C_ref": math.exp(t[0]), "a": t[1], "b": t[2]}
    log_c = t[0] - t[1] * math.log(D0) + t[2] * math.log(N0)
    if op == "quant":
        out["g"], log_c = (1 / t[3] if t[3] > 0 else INF), log_c + 4 * t[3]
    elif op == "prune":
        out["g"], out["k"], log_c = (1 / t[3] if t[3] > 0 else INF), math.exp(t[4]), log_c - 0.5 * t[3]
    else:
        out["c"], out["s0"], log_c = t[3], f["s0"], log_c + t[3] * math.log(256)
    out["C"] = math.exp(log_c)
    return {**out, **{k: f[k] for k in ("fixed", "at_bound", "rmse", "mae", "r2")}}


# ---------------------------------------------------------------------------------------------------------------
# Scoring


def prog_kind(prog):
    """As wm.breakdown.prog_kind: C / R / P / Q per step."""
    return " > ".join({"prune": "P", "quant": "Q"}.get(a["op"], "C" if a.get("kind") == "cpt" else "R") for a in prog)


def by_kind(recs, score):
    g = defaultdict(list)
    for x, r in zip(recs, score):
        g[prog_kind(r["program"])].append(x["mu"] - x["d"])
    return {k: {"n": len(e), "mae": float(np.mean(np.abs(e))), "bias": float(np.mean(e))}
            for k, e in sorted(g.items(), key=lambda kv: -len(kv[1]))}


def residual_by_stage(laws, train, reg):
    """Per fitted law and parent stage (non-Pythia parents by name): [n, mean d, mean law] over its training rows."""
    g = defaultdict(lambda: defaultdict(list))
    for r in train:
        if len(r["program"]) == 1:
            a, p = r["program"][0], reg[r["parent"]]
            e, fb = step_effect(laws, a, p, r.get("root_model"))
            if not fb:
                g[fit_key(a)][p["stage"] if p["family"] == "pythia" else p["id"].split("@")[0]].append((r["y"], e))
    return {k: {st: [len(v), float(np.mean([y for y, _ in v])), float(np.mean([e for _, e in v]))] for st, v in sorted(s.items())}
            for k, s in sorted(g.items())}


def rnd(x):
    if isinstance(x, float):
        return x if not math.isfinite(x) else float(f"{x:.4g}")
    if isinstance(x, dict):
        return {k: rnd(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v) for v in x]
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", nargs="?")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--target", default="heldout_c4")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--fit", default="log", choices=("log", "nls"), help="quant / prune: log space (default) or NLS on d")
    ap.add_argument("--out")
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    if a.selfcheck:
        return selfcheck()
    reg = {p["id"]: p for p in json.load(open(os.path.join(REPO, "plan", "parents.json")))}
    rows = [json.loads(l) for l in open(a.rows)]
    rows = [r for r in rows if usable(r) and (r["d_root"].get(a.target) or {}).get("d") is not None]
    for r in rows:
        r["y"] = r["d_root"][a.target]["d"]
    res = {"target": a.target, "labels": a.version, "fit": a.fit, "min_rows": MIN_ROWS, "forms": FORMS,
           "reference": {"D0": D0, "N0": N0}, "views": {}}
    base = a.out.rsplit(".", 1)[0] if a.out else None
    allrecs = {}
    for name, (train, score, _) in views(rows, a.version).items():
        v = {"train_rows": len(train), "single_rows": sum(len(r["program"]) == 1 for r in train), "score_units": len(score),
             "score_parents": len({r["parent"] for r in score})}
        if train and score:
            laws = fit(train, reg, a.fit)
            for var, clamp in VARIANTS.items():
                pe = [program_effect(laws, r, reg, clamp) for r in score]
                recs = [{"node": r["node"], "parent": r["parent"], "mu": mu, "d": r["y"], "target": comp_target(r["program"]),
                         "stratum": r.get("stratum"), "split": a.target} for r, (mu, _) in zip(score, pe)]
                if base:  # per unit, for wm.compare
                    with open(f"{base}_{name}_{var}.jsonl", "w") as f:
                        f.writelines(json.dumps(x) + "\n" for x in recs)
                v[var] = summary(recs, boot=a.boot)
                allrecs.setdefault(name, {})[var] = recs
                if name == "val":
                    for st in ("seen", "new"):
                        v[f"{var}@{st}"] = summary([x for x, r in zip(recs, score) if r["stratum"] == st], boot=a.boot)
            pe = [program_effect(laws, r, reg) for r in score]
            recs = [{"mu": mu, "d": r["y"], "parent": r["parent"]} for r, (mu, _) in zip(score, pe)]
            v["fallback"] = {"fits": sorted(k for k, f in laws["fits"].items() if "theta" not in f),
                             "units": sum(bool(k) for _, k in pe), "steps": dict(Counter(k for _, ks in pe for k in ks))}
            v["fits"] = {k: describe(f) for k, f in laws["fits"].items()}
            v["by_kind"] = by_kind(recs, score)
            v["residual_by_stage"] = residual_by_stage(laws, train, reg)
        res["views"][name] = v
    scored = [n for n in res["views"] if dev_split(n, a.version) and "law" in res["views"][n]]  # the evaluation protocol (docs/evaluation_spec.md)
    keys = sorted({k for n in scored for k in res["views"][n]["law"] if not k.endswith("_ci") and k not in ("parents", "clusters")})
    res["dev_mean"] = {"splits": scored, **{var: dev_mean(dev_entries({n: res["views"][n][var] for n in scored},
                                                                       {n: allrecs[n][var] for n in scored}, a.version), keys)
                                            for var in VARIANTS}}
    dm = res["dev_mean"]
    res["selected"] = max(VARIANTS, key=lambda var: (dm[var].get("kendall_tau", -1), -dm[var].get("regret", 1)))
    res["fallback_units"] = {n: v["fallback"]["units"] for n, v in res["views"].items() if "fallback" in v}
    res["d_imputed"] = {"D": D_IMPUTED, "families": sorted(f for f, d in SEALED_TOKENS.items() if d is None)}
    res = rnd(res)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    show = ("kendall_tau", "top1", "regret", "effect_mae", "sibling_mae")
    print(json.dumps({"dev_mean": res["dev_mean"], "fallback_units": res["fallback_units"],
                      "views": {n: {"train_rows": v["train_rows"], "score_units": v["score_units"],
                                    **{f"{var}/{k}": v.get(var, {}).get(k) for var in VARIANTS for k in show}}
                                for n, v in res["views"].items()}, "selected": res["selected"]}, indent=1))


def selfcheck():
    """tokens_seen on every registered parent; the LoRA counts; synthetic rows drawn from the quantization form (and the
    training form) recover their exponents within 10% under both fits; a program is the sum of its steps; fallback."""
    reg = {p["id"]: p for p in json.load(open(os.path.join(REPO, "plan", "parents.json")))}
    D = {k: tokens_seen(p) for k, p in reg.items()}
    assert all(math.isfinite(x) and x > 0 for x in D.values())
    assert D["violet-1b4@main"] == D_IMPUTED and abs(D_IMPUTED / 2.5e12 - 1) < 1e-4 and D["Tucano-1b1@main"] == 2.5e11
    assert D["pythia-70m-seed1@step143000"] == 143000 * 2097152
    for k in ("OLMo-2-0425-1B@stage1-step100000-tokens210B", "OLMo-2-0425-1B@stage1-step1907359-tokens4001B"):
        assert abs(D[k] / (float(k.split("tokens")[1][:-1]) * 1e9) - 1) < 2e-3, (k, D[k])  # the revision's own count
    assert D["Olmo-3-1025-7B@stage2-step47684-mix-round5-from-2T-ckpt"] == 2.1e12
    assert abs(D["Olmo-3-1025-7B@stage1-step1413814"] / (1413814 * 4194304) - 1) < 2e-3
    neox = {"family": "gpt_neox", "width": 512, "layers": 6, "heads": 8, "kv_heads": 8, "mlp_type": "gelu-plain"}
    smol = {"family": "llama", "width": 576, "layers": 30, "heads": 9, "kv_heads": 3, "mlp_type": "silu-gated"}
    lora1 = {"op": "train", "kind": "lora", "rank": 1, "budget": 1}
    assert ft_params(lora1, neox, 0) == 6 * 8192 and ft_params(lora1, smol, 0) == 30 * 10176  # exact counts

    rng = np.random.default_rng(0)
    syn, rows = {}, []
    for i, (n, step) in enumerate(itertools.product((7e7, 1.6e8, 4e8, 1e9), (4000, 16000, 64000, 100000, 143000))):
        pid = f"syn-{i}"
        syn[pid] = {"id": pid, "family": "pythia", "revision": f"step{step}", "stage": f"step{step}", "params": n}
    q_true, t_true = {"a": 0.5, "b": 0.35, "g": 0.6}, {"s0": -0.06, "a": 0.9, "b": 0.4, "c": 0.3}
    for pid, p in syn.items():
        d_, n_ = tokens_seen(p), p["params"]
        for bits, rep in itertools.product((4, 6, 8), range(2)):
            # C = 2 keeps every synthetic d above FLOOR (2e-4 to 2.5 nats), so the log-space fit is checked without clipping
            y = 2.0 * d_ ** q_true["a"] / n_ ** q_true["b"] * math.exp(-bits / q_true["g"]) * math.exp(rng.normal(0, 0.05))
            rows.append({"node": f"{pid}-q{bits}-{rep}", "parent": pid, "y": y,
                         "program": [{"op": "quant", "method": "gptq", "bits": bits, "act_order": True}]})
        for budget in (0.5, 1):
            y = t_true["s0"] + 0.05 * (d_ / D0) ** t_true["a"] * (n_ / N0) ** -t_true["b"] * budget ** -t_true["c"]
            rows.append({"node": f"{pid}-ft{budget}", "parent": pid, "y": y + rng.normal(0, 0.001),
                         "program": [{"op": "train", "kind": "ft", "r": 0.1, "budget": budget}]})
    for j in range(3):  # 3 < MIN_ROWS rows: rtn falls back to their mean
        rows.append({"node": f"rtn-{j}", "parent": "syn-0", "y": 0.1 * (j + 1), "program": [{"op": "quant", "method": "rtn", "bits": 4}]})
    got = {}
    for how in ("nls", "log"):
        laws = fit(rows, syn, how)
        q, t = describe(laws["fits"]["quant-gptq"]), describe(laws["fits"]["ft-r0.1"])
        got[how] = {"quant": {k: round(q[k], 4) for k in q_true}, "train": {k: round(t[k], 4) for k in t_true}}
        for k, x in q_true.items():
            assert abs(q[k] / x - 1) < 0.1, (how, "quant", k, q[k], x)
        for k, x in t_true.items():
            assert abs(t[k] / x - 1) < 0.1, (how, "train", k, t[k], x)
        assert abs(laws["fits"]["quant-rtn"]["fallback"] - 0.2) < 1e-12 and "theta" not in laws["fits"]["quant-rtn"]
        prog = [{"op": "train", "kind": "ft", "r": 0.1, "budget": 1}, {"op": "quant", "method": "gptq", "bits": 4},
                {"op": "quant", "method": "rtn", "bits": 4}]
        r = {"parent": "syn-7", "program": prog}
        mu, fb = program_effect(laws, r, syn)
        parts = [step_effect(laws, x, syn["syn-7"], None)[0] for x in prog]
        assert abs(mu - sum(parts)) < 1e-12 and fb == ["quant-rtn"] and abs(parts[2] - 0.2) < 1e-12, (mu, parts, fb)
        assert predict(rows, [r], syn, how)["law"] == [mu]
        # an unseen method (AWQ) gets the law pooled over gptq and rtn at its own bit width
        awq = [step_effect(laws, {"op": "quant", "method": "awq", "bits": b}, syn["syn-7"], None) for b in (3, 4)]
        pq = laws["fits"]["quant-pooled"]
        assert pq["n"] == sum(len(x["program"]) == 1 and x["program"][0]["op"] == "quant" for x in rows), pq["n"]
        assert all(fb for _, fb in awq) and awq[0][0] > awq[1][0] > 0, awq
        q4 = columns({"op": "quant", "bits": 4}, syn["syn-7"], None)
        assert abs(awq[1][0] - math.exp(float(np.dot(pq["theta"], q4)))) < 1e-12, awq
    print("laws self-check passed", json.dumps(got))


if __name__ == "__main__":
    main()
