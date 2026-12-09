"""the `head` arm: the predictor LLM with a numeric quantile head instead of generated digits.

  torchrun --nproc_per_node N -m wm.head train MODEL_DIR TRAIN.jsonl CKPT [--epochs 7 --lr 1e-5 --val CALIB.jsonl
                                                                           --seed 0 --save-epochs 3,5,7 --head-lr 1e-3]
  (--head-lr: the head's own learning rate, default the backbone's; selects it from {lr, 1e-4, 1e-3} on the dev mean)
  python -m wm.head eval CKPT SCORE.jsonl [--calib CALIB.jsonl] [--name VIEW] [--out DIR]

A linear layer on the final hidden state of the last prompt token gives 19 quantiles (wm.metrics.QUANTILES) for each
target of TARGETS_V2; pinball loss over the levels, each target standardized by its training median and IQR (stored
with the checkpoint, head.pt), the targets a row does not ask masked out (accloss only where it is measured).
mu = the 0.5 quantile, interval = 0.1 / 0.9, CRPS from the 19 levels directly (sorted per unit, so they never cross).
One forward pass per unit: no sampling and nothing to parse. The prompt field is LLMWM_PROMPT as for wm.predictor;
LLMWM_TARGET=target_resid_tab: the target is d minus the tabular median of the stacking prompt, added back at eval
(`head + resid-tab`). Training as wm.predictor.train (FSDP2, bf16 compute, fp32 master, AdamW, the LR
constant after a warm-up of 1/30 of the steps, so --save-epochs gives the shorter runs' checkpoints); the LM head is
not used. Output files are those of wm.predictor.evaluate (preds_<name>_T1.0_n32.jsonl, eval_<name>_T1.0_n32.json;
each record also has "q", the 19 quantiles), so wm.report_v3 and wm.stage1 read them unchanged."""
import json
import math
import os
import sys

from .metrics import QUANTILES, cov_width
from .predictor import FIELD, TARGET_FIELD, TARGETS_V2

SPLITS = [sp for _, sp in TARGETS_V2]
LEVELS = list(QUANTILES)
I10, I50, I90 = LEVELS.index(0.1), LEVELS.index(0.5), LEVELS.index(0.9)


def target_of(ex):
    """{split: value} the row is trained on: d, or d minus the tabular median (resid-tab)."""
    if TARGET_FIELD == "target_resid_tab":
        return {s: v - ex["tab"].get(s, 0.0) for s, v in ex["d"].items()}
    return dict(ex["d"])


def scale(rows):
    """Per target: the training median and IQR (the head works in these units)."""
    import numpy as np
    out = {}
    for s in SPLITS:
        y = [target_of(r)[s] for r in rows if s in r["d"]]
        if y:
            q25, q50, q75 = np.quantile(y, [0.25, 0.5, 0.75])
            out[s] = (float(q50), float(max(q75 - q25, 1e-6)))
    return out


class Head:
    """The 19-quantile linear head on the backbone's last hidden state (built lazily: torch only in jobs)."""

    @staticmethod
    def make(hidden, init=True):
        import torch
        from statistics import NormalDist
        lin = torch.nn.Linear(hidden, len(SPLITS) * len(LEVELS))
        if init:  # start at the quantiles of a standardized normal with IQR 1: the training distribution, not 0
            torch.nn.init.normal_(lin.weight, std=1e-4)
            z = torch.tensor([NormalDist().inv_cdf(t) / 1.349 for t in LEVELS])
            lin.bias.data.copy_(z.repeat(len(SPLITS)))
        return lin


def encode(tok, ex, max_len=1024):
    ids = tok(ex[FIELD] + "\n", add_special_tokens=False)["input_ids"]
    assert len(ids) <= max_len, f"row {ex.get('node')}: prompt of {len(ids)} tokens > {max_len} (#38: never cut)"
    return ids


def train(model_dir, train_path, ckpt, epochs=7, lr=1e-5, global_batch=64, micro=8, val_path=None, seed=0, save_epochs=(),
          head_lr=None):
    import random
    import torch
    import torch.distributed as dist
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from transformers import AutoTokenizer
    from .common import decoder_layers, load_model
    dist.init_process_group("nccl")
    rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    tok = AutoTokenizer.from_pretrained(model_dir)
    rows = [json.loads(l) for l in open(train_path)]
    sc = scale(rows)
    vrows = [json.loads(l) for l in open(val_path)] if val_path else []

    def prep(r):
        t = target_of(r)
        y = [(t[s] - sc[s][0]) / sc[s][1] if s in t and s in sc else 0.0 for s in SPLITS]
        m = [1.0 if s in t and s in sc else 0.0 for s in SPLITS]
        return encode(tok, r), y, m

    data, dval = [prep(r) for r in rows], [prep(r) for r in vrows]
    lm = load_model(model_dir, torch.float32, device=f"cuda:{local}")
    if hasattr(lm.model, "visual"):
        lm.model.visual.requires_grad_(False)
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lm.lm_head.requires_grad_(False)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone, self.head = lm.model, Head.make(lm.config.get_text_config().hidden_size).to(f"cuda:{local}")

        def forward(self, ids, att, last):
            h = self.backbone(input_ids=ids, attention_mask=att).last_hidden_state
            return self.head(h[torch.arange(h.shape[0], device=h.device), last].float()).view(-1, len(SPLITS), len(LEVELS))

    torch.manual_seed(seed)  # the head's initialization is seeded too
    net = Net()
    net.train()
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in decoder_layers(lm):
        fully_shard(layer, mp_policy=mp)
    fully_shard(net.head, mp_policy=MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32))  # fp32 quantiles
    fully_shard(net, mp_policy=mp)
    params = [p for p in net.parameters() if p.requires_grad]
    hp = {id(p) for p in net.head.parameters()}  # the head's own learning rate (default the backbone's)
    opt = torch.optim.AdamW([{"params": [p for p in params if id(p) not in hp], "base": lr},
                             {"params": [p for p in params if id(p) in hp], "base": head_lr or lr}],
                            lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    accum = max(1, global_batch // (world * micro))
    steps = epochs * len(data) // global_batch
    warm = max(1, steps // 30)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tau = torch.tensor(LEVELS, device="cuda")

    def batch(mb):
        L = max(len(x) for x, _, _ in mb)
        ids = torch.tensor([x + [pad] * (L - len(x)) for x, _, _ in mb]).cuda()
        att = (torch.arange(L)[None, :] < torch.tensor([len(x) for x, _, _ in mb])[:, None]).long().cuda()
        last = torch.tensor([len(x) - 1 for x, _, _ in mb]).cuda()
        return ids, att, last, torch.tensor([y for _, y, _ in mb]).cuda(), torch.tensor([m for _, _, m in mb]).cuda()

    def pinball(q, y, m):
        """Summed pinball loss over levels and asked targets, and the number of (target, level) terms."""
        e = y[:, :, None] - q
        return (torch.maximum(tau * e, (tau - 1) * e) * m[:, :, None]).sum(), m.sum() * len(LEVELS)

    def val_loss():
        per = math.ceil(len(dval) / (world * micro)) * micro
        mine = [dval[i] if i < len(dval) else (dval[0][0], [0.0] * len(SPLITS), [0.0] * len(SPLITS))
                for i in range(rank, per * world, world)]
        s = torch.zeros(2, device="cuda")
        net.eval()
        with torch.no_grad():
            for j in range(0, per, micro):
                ids, att, last, y, m = batch(mine[j:j + micro])
                a, n = pinball(net(ids, att, last), y, m)
                s += torch.stack([a, n])
        net.train()
        dist.all_reduce(s)
        return (s[0] / s[1].clamp(min=1)).item()

    skel = load_model(model_dir, torch.bfloat16, device="cpu") if rank == 0 else None

    def save(path):
        full = get_model_state_dict(net, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
        if rank == 0:
            bb = {k[len("backbone."):]: v.to(torch.bfloat16) for k, v in full.items() if k.startswith("backbone.")}
            res = skel.model.load_state_dict(bb, strict=False)
            assert not res.missing_keys and not res.unexpected_keys, res
            skel.save_pretrained(path, safe_serialization=True)
            tok.save_pretrained(path)
            torch.save({"weight": full["head.weight"].float(), "bias": full["head.bias"].float(), "scale": sc,
                        "splits": SPLITS, "levels": LEVELS, "field": FIELD, "target_field": TARGET_FIELD},
                       os.path.join(path, "head.pt"))
            print(json.dumps({"saved": path, "steps": step}), flush=True)
        dist.barrier()

    step = 0
    for ep in range(epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        for b0 in range(0, len(order) - global_batch + 1, global_batch):
            mine = order[b0:b0 + global_batch][rank::world]
            for g in opt.param_groups:
                g["lr"] = g["base"] * min(1.0, (step + 1) / warm)
            parts = [batch([data[i] for i in mine[j * micro:(j + 1) * micro]]) for j in range(accum)]
            n_all = torch.stack([p[4].sum() * len(LEVELS) for p in parts]).sum()
            dist.all_reduce(n_all)  # the same normalizer on every rank: the mean over the global batch's terms
            tot = 0.0
            for ids, att, last, y, m in parts:
                a, _ = pinball(net(ids, att, last), y, m)
                (a * world / n_all.clamp(min=1)).backward()
                tot += a.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if rank == 0 and step % 10 == 0:
                print(json.dumps({"epoch": ep, "step": step, "of": steps, "loss": round(tot * world / n_all.item(), 5)}), flush=True)
            step += 1
        if dval:
            v = val_loss()
            if rank == 0:
                print(json.dumps({"epoch": ep, "step": step, "val_pinball": round(v, 5)}), flush=True)
        if ep + 1 in save_epochs:
            save(os.path.join(ckpt, f"ep{ep + 1}"))
    if not save_epochs:
        save(ckpt)
    dist.destroy_process_group()


def evaluate(ckpt, score_path, calib_path=None, name=None, out_dir=None, bs=16, boot=1000):
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from .common import load_model
    from .metrics import comp_target, conformal, summary, widen
    tok = AutoTokenizer.from_pretrained(ckpt)
    lm = load_model(ckpt, torch.bfloat16)
    lm.eval()
    hd = torch.load(os.path.join(ckpt, "head.pt"))
    assert hd["field"] == FIELD and hd["target_field"] == TARGET_FIELD, (hd["field"], hd["target_field"], FIELD, TARGET_FIELD)
    head = Head.make(hd["weight"].shape[1], init=False).cuda()
    head.weight.data.copy_(hd["weight"])
    head.bias.data.copy_(hd["bias"])
    sc = hd["scale"]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def predict(rows):
        out = []
        for i in range(0, len(rows), bs):
            xs = [encode(tok, r) for r in rows[i:i + bs]]
            L = max(map(len, xs))
            ids = torch.tensor([x + [pad] * (L - len(x)) for x in xs]).cuda()
            att = (torch.arange(L)[None, :] < torch.tensor([len(x) for x in xs])[:, None]).long().cuda()
            with torch.no_grad():
                h = lm.model(input_ids=ids, attention_mask=att).last_hidden_state
                q = head(h[torch.arange(len(xs), device=h.device), torch.tensor([len(x) - 1 for x in xs]).cuda()].float())
            out += q.view(len(xs), len(SPLITS), len(LEVELS)).cpu().numpy().tolist()
        return out

    def recs(rows, Q, split):
        k, rs = SPLITS.index(split), []
        for r, q in zip(rows, Q):
            if split not in r["d"] or split not in sc:
                continue
            add = r["tab"].get(split, 0.0) if TARGET_FIELD == "target_resid_tab" else 0.0
            v = np.sort(np.array(q[k]) * sc[split][1] + sc[split][0] + add)
            rs.append({"node": r["node"], "parent": r["parent"], "d": r["d"][split], "target": comp_target(r["program"]),
                       "stratum": r.get("stratum"), "mu": float(v[I50]), "lo": float(v[I10]), "hi": float(v[I90]),
                       "q": [round(float(x), 6) for x in v]})
        return rs

    rows = [json.loads(l) for l in open(score_path)]
    cal = [json.loads(l) for l in open(calib_path)] if calib_path else []
    Q, Qc = predict(rows), predict(cal) if cal else []
    splits = [sp for sp in SPLITS if any(sp in r["d"] for r in rows)]
    res = {"score_rows": len(rows), "calib_rows": len(cal), "head": True,
           "rates": {sp: {"units": sum(sp in r["d"] for r in rows), "parse_units": 1.0, "parse_samples": 1.0, "eos_samples": 1.0}
                     for sp in splits}}  # a number for every asked target of every unit, by construction
    for split in splits:
        rs = recs(rows, Q, split)
        r = {"parsed": len(rs), "raw": summary(rs, boot=boot)}
        if cal and recs(cal, Qc, split):
            q = conformal(recs(cal, Qc, split))
            w = widen(rs, q)
            r["conformal_margin"] = q
            r["coverage80_conformal"] = cov_width(w)[0]  # per parent, then over parents
            for st in ("seen", "new"):
                sub = [x for x in w if x["stratum"] == st]
                if sub:
                    r[f"@{st}"] = summary(sub, boot=boot)
        res[split] = r
    name = name or os.path.basename(os.path.dirname(score_path)) or "score"
    out_dir = out_dir or ckpt
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"eval_{name}_T1.0_n32.json"), "w") as f:  # the names of wm.predictor's files
        json.dump({"prompt": FIELD, "target_field": TARGET_FIELD, **res}, f, indent=1)
    with open(os.path.join(out_dir, f"preds_{name}_T1.0_n32.jsonl"), "w") as f:
        for split in splits:
            q = res[split].get("conformal_margin", 0.0)
            for x in recs(rows, Q, split):
                f.write(json.dumps({**x, "split": split, "lo_conformal": x["lo"] - q, "hi_conformal": x["hi"] + q}) + "\n")
    if cal:  # the calib rows' predictions too (seeds merged before the interval is calibrated, wm.stage1)
        with open(os.path.join(out_dir, f"preds_{name}_calib_T1.0_n32.jsonl"), "w") as f:
            for split in splits:
                f.writelines(json.dumps({**x, "split": split}) + "\n" for x in recs(cal, Qc, split))
    print(json.dumps({sp: res[sp]["raw"].get("kendall_tau") for sp in splits}))


if __name__ == "__main__":
    a = sys.argv[1:]
    kw = {a[i][2:].replace("-", "_"): a[i + 1] for i in range(len(a)) if a[i].startswith("--")}
    pos = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or not a[i - 1].startswith("--"))]
    if pos[0] == "train":
        train(pos[1], pos[2], pos[3], epochs=int(kw.get("epochs", 7)), lr=float(kw.get("lr", 1e-5)), val_path=kw.get("val"),
              seed=int(kw.get("seed", 0)), save_epochs={int(e) for e in kw.get("save_epochs", "").split(",") if e},
              head_lr=float(kw["head_lr"]) if "head_lr" in kw else None)
    else:
        evaluate(pos[1], pos[2], calib_path=kw.get("calib"), name=kw.get("name"), out_dir=kw.get("out"))
