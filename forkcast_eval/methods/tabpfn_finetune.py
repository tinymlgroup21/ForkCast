"""Fine-tuned TabPFN prior: the variant `tabpfn:finetuned` of method 6.

The baseline `tabpfn` uses the published TabPFN v2 weights. This variant first
fine-tunes those weights on compression tasks drawn from the training side of
the split, then runs the baseline protocol unchanged with the new weights.

A task (decision P3) is one fine-tuning example. Its query group is every
training unit of one parent or, for half of the tasks (P4), of one model size
or one training stage. Its context is a random subset of the other training
units. The model predicts one effect target of the query rows from the
labelled context rows, so it learns the question every split asks: the effects
of programs on a checkpoint it has not seen.

Steps (P6, P7): fine-tune on the first inner fold's training units, score its
inner score units with the baseline protocol after each candidate step count,
keep the count with the lowest per-parent `d_c4` MAE, then fine-tune on the
full training side for that many steps. Zero steps is the published model, so
the selection never keeps a model worse than the baseline on the inner fold.
The score side of the split is never read.

The training path (P2) is the one the package's own `FinetunedTabPFNRegressor`
uses, with the task built by hand so that the query can be a held-out group:
`get_preprocessed_dataset_chunks` with no chunking and a split that keeps the
context rows first, `meta_dataset_collator`, `fit_from_preprocessed`,
`forward(..., use_inference_mode=False)`, the package's regression loss, and
`save_tabpfn_model`. Worker processes preprocess the next tasks on the CPU
while the GPU trains (P14). `tabpfn` and `torch` are imported only inside the
backend functions, so the rest of this module runs without them.
"""

from __future__ import annotations

import hashlib
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from ..config import results_root
from ..predictions import EFFECT_TARGETS, method_dirname
from .base import MethodError

# The decisions of the build prompt as confirmed on 29 Nov 2026, recorded in every sidecar.
DECISIONS = {
    "P1": "method tabpfn:finetuned, combines with with_history and reduced",
    "P2": "the package's own fine-tuning blocks in a loop of this module, tabpfn 10.3.0 pinned, two private helpers imported",
    "P3": "query group = one parent (at most 256 rows), context = random other training units (at most 2,048 rows), one random effect target, bar-distribution NLL",
    "P4": "half of the tasks hold out every parent of one model size or one training stage",
    "P5": "AdamW, learning rate 1e-5 constant, no weight decay, gradient clipping at 1, one task per step, config seed",
    "P6": "step count from 0, 250, 500, 1,000, 2,000 on the first inner fold, lowest per-parent d_c4 MAE",
    "P7": "fine-tune on the full training side for the selected count, then the baseline protocol unchanged",
    "P8": "out-of-fold residuals from the inner folds as the baseline, in-sample for the tuned weights",
    "P9": "five development splits, the five single-action views, loso",
    "P10": "only the selected checkpoint is kept, under results/<version>/models/<method>/<split>/<fold>/",
    "P11": "no synthetic prior",
    "P12": "two estimators per fine-tuning task",
    "P13": "mixed precision and activation checkpointing on the GPU, as the package does",
    "P14": "tasks drawn first, then preprocessed on the CPU by worker processes ahead of the GPU step, with the same seed per task as in-process",
}

DEFAULTS: dict[str, Any] = {
    "context_rows": 2048,
    "query_rows": 256,
    "group_task_share": 0.5,
    "learning_rate": 1e-5,
    "grad_clip": 1.0,
    "estimators_per_task": 2,
    "step_counts": [0, 250, 500, 1000, 2000],
    "smoke": False,
    "smoke_step_counts": [0, 50],
    "smoke_inner_units": 20,
    "preprocess_workers": 4,  # P14. 0 preprocesses in the training process
}
GROUP_KINDS = ("size_label", "stage")  # P4: unit-table columns that name a model size and a training stage
CHECKPOINT_NAME = "finetuned.ckpt"
INNER_CHECKPOINT_NAME = "inner_steps_{n}.ckpt"
LOSS_WINDOW = 50
PATH_NAME = ("tabpfn 10.3.0: get_preprocessed_dataset_chunks with a positional context-query split, "
             "meta_dataset_collator, fit_from_preprocessed, forward(use_inference_mode=False), "
             "finetuning.finetuned_regressor._compute_regression_loss (NLL only), model_loading.save_tabpfn_model")
IN_SAMPLE_NOTE = ("the final weights are tuned on the full training side, so the inner-fold scores of the "
                  "n_estimators selection and the out-of-fold residuals are in-sample for the weights (P7, P8)")


def settings_for(method_config: dict) -> dict[str, Any]:
    s = dict(DEFAULTS)
    s.update(method_config.get("finetune") or {})
    unknown = sorted(set(s) - set(DEFAULTS))
    if unknown:
        raise MethodError(f"unknown finetune settings {unknown}. Known: {sorted(DEFAULTS)}")
    s["step_counts"] = sorted({int(n) for n in (s["smoke_step_counts"] if s["smoke"] else s["step_counts"])})
    if 0 not in s["step_counts"]:
        raise MethodError("the step counts must include 0, the published model (P6)")
    return s


# -- tasks -------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Task:
    kind: str           # "parent", "size_label" or "stage"
    key: str            # the held-out parent, size or stage
    target: str         # one of EFFECT_TARGETS
    context: np.ndarray  # row positions in the sampler's units
    query: np.ndarray


class TaskSampler:
    """Draws tasks from one set of training-side units (P3, P4). The units are the only
    rows a task can contain, so the caller decides what the fine-tune may see."""

    def __init__(self, units: pd.DataFrame, X: np.ndarray, Y: dict[str, np.ndarray], settings: dict):
        if len(units) != len(X):
            raise MethodError("the task sampler needs one feature row per unit")
        self.unit_ids = units["unit_id"].astype(str).to_numpy()
        self.X, self.Y, self.s = X, Y, settings
        self.groups: dict[str, dict[str, np.ndarray]] = {"parent": self._groups(units["parent"])}
        for kind in GROUP_KINDS:
            if kind in units.columns:
                g = self._groups(units[kind])
                if len(g) >= 2:  # holding out the only value would leave no context
                    self.groups[kind] = g
        self.counts = {k: 0 for k in ("parent",) + GROUP_KINDS}
        self._digest = hashlib.sha256("\n".join(self.unit_ids).encode())

    @staticmethod
    def _groups(col: pd.Series) -> dict[str, np.ndarray]:
        """Row positions per value. A missing or empty value forms no group."""
        keys = col.astype("string").fillna("").to_numpy(dtype=str)
        return {k: np.flatnonzero(keys == k) for k in sorted(set(keys) - {""})}

    def draw(self, rng: np.random.Generator) -> Task:
        group_kinds = [k for k in GROUP_KINDS if k in self.groups]
        n = len(self.unit_ids)
        for _ in range(1000):
            kind = "parent"
            if group_kinds and rng.random() < float(self.s["group_task_share"]):
                kind = group_kinds[int(rng.integers(len(group_kinds)))]
            keys = list(self.groups[kind])
            key = keys[int(rng.integers(len(keys)))]
            target = EFFECT_TARGETS[int(rng.integers(len(EFFECT_TARGETS)))]
            finite = np.isfinite(self.Y[target])
            in_group = np.zeros(n, dtype=bool)
            in_group[self.groups[kind][key]] = True
            q = np.flatnonzero(in_group & finite)
            c = np.flatnonzero(~in_group & finite)
            if len(q) == 0 or len(c) < 2:
                continue
            if len(q) > int(self.s["query_rows"]):
                q = np.sort(rng.choice(q, size=int(self.s["query_rows"]), replace=False))
            if len(c) > int(self.s["context_rows"]):
                c = np.sort(rng.choice(c, size=int(self.s["context_rows"]), replace=False))
            self.counts[kind] += 1
            self._digest.update(f"{kind}|{key}|{target}|".encode() + c.tobytes() + b"|" + q.tobytes())
            return Task(kind, key, target, c, q)
        raise MethodError("no task with a labelled query and context could be drawn")

    def task_hash(self) -> str:
        return self._digest.hexdigest()


# -- the fine-tuning backend ----------------------------------------------------------------


def _estimator(model_path: str, n_estimators: int, seed: int, device: str):
    """The baseline's constructor in batched mode, with no inference overrides, so a saved
    checkpoint carries the published inference config."""
    from tabpfn import TabPFNRegressor

    est = TabPFNRegressor(model_path=model_path, n_estimators=n_estimators, device=device, random_state=seed,
                          ignore_pretraining_limits=True, fit_mode="batched", differentiable_input=False)
    est._initialize_model_variables()
    return est


def _build_batch(est, X_ctx, y_ctx, X_q, y_q, seed: int):
    """One task as the package's regressor batch: context rows first, query rows after."""
    from tabpfn.finetuning.data_util import get_preprocessed_dataset_chunks, meta_dataset_collator

    n_ctx, n_all = len(y_ctx), len(y_ctx) + len(y_q)
    X = np.concatenate([X_ctx, X_q]).astype(np.float64)
    y = np.concatenate([y_ctx, y_q]).astype(np.float64)

    def positional_split(Xa, ya, stratify=None):
        if len(ya) != n_all:
            raise MethodError(f"TabPFN preprocessing changed the row count of a task from {n_all} to {len(ya)}")
        return Xa[:n_ctx], Xa[n_ctx:], ya[:n_ctx], ya[n_ctx:]

    ds = get_preprocessed_dataset_chunks(est, X, y, positional_split, None, "regressor", equal_split_size=False,
                                         data_shuffle_seed=seed, preprocessing_random_state=seed, shuffle=False)
    return meta_dataset_collator([ds[0]])


class TaskBatches:
    """The tasks of one run as a map-style dataset for a torch DataLoader. Each worker
    process preprocesses its tasks on the CPU with its own estimator. Task i uses the
    preprocessing seed `seed + i + 1`, as the in-process loop does, so both paths give
    the same batches."""

    def __init__(self, X: np.ndarray, Y: dict[str, np.ndarray], tasks: list[Task], model_path: str,
                 n_estimators: int, seed: int):
        self.X, self.Y, self.tasks = X, Y, tasks
        self.model_path, self.n_estimators, self.seed = model_path, n_estimators, seed
        self._est = None

    def __len__(self) -> int:
        return len(self.tasks)

    def __getitem__(self, i: int):
        if self._est is None:
            os.environ["TABPFN_MODEL_CACHE_SIZE"] = "0"
            self._est = _estimator(self.model_path, self.n_estimators, self.seed, "cpu")
        t = self.tasks[i]
        y = self.Y[t.target]
        return _build_batch(self._est, self.X[t.context], y[t.context], self.X[t.query], y[t.query], self.seed + i + 1)


def _as_is(batch):
    return batch


def _worker_init(threads: int, _worker_id: int) -> None:
    import torch

    torch.set_num_threads(threads)


def _allocated_cores() -> int:
    """The cores of this job (the Slurm allocation on Linux), not of the whole node."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)


class TabPFNFinetuner:
    """The weights of one TabPFN v2 regressor and their optimizer (P2, P5, P12, P13)."""

    def __init__(self, model_path: str, device: str, seed: int, settings: dict):
        # Built models are shared by reference when this cache is on, so training one
        # would change every later model loaded from the same file.
        os.environ["TABPFN_MODEL_CACHE_SIZE"] = "0"
        import torch
        import tabpfn
        from tabpfn.architectures.interface import PerformanceOptions
        from tabpfn.finetuning._torch_compat import GradScaler, autocast, sdpa_kernel_context
        from tabpfn.finetuning.finetuned_regressor import _compute_regression_loss, _targets_in_estimator_space
        from tabpfn.model_loading import save_tabpfn_model

        from .tabpfn_method import PINNED_VERSION

        if getattr(tabpfn, "__version__", "") != PINNED_VERSION:
            raise MethodError(f"tabpfn {getattr(tabpfn, '__version__', '?')} is installed. The fine-tuning path is pinned to {PINNED_VERSION}")
        self.torch, self.autocast, self.sdpa = torch, autocast, sdpa_kernel_context
        self.loss_fn, self.to_estimator_space, self._save = _compute_regression_loss, _targets_in_estimator_space, save_tabpfn_model
        self.perf = PerformanceOptions(force_recompute_layer=True, use_chunkwise_inference=False)
        self.device, self.model_path, self.seed = device, model_path, seed
        self.n_estimators = int(settings["estimators_per_task"])
        self.workers = int(settings["preprocess_workers"])
        torch.manual_seed(seed)
        self.est = _estimator(model_path, self.n_estimators, seed, device)
        self.est.model_.to(device)
        # The loss and the forward pass always use this estimator's own bar distribution,
        # so a batch preprocessed by a CPU worker cannot bring one on the wrong device.
        # The package moves it to the device in its per-task preprocessing, which the
        # workers run on their own estimators, so it is moved here once.
        self.est.znorm_space_bardist_ = self.est.znorm_space_bardist_.to(self.est.devices_[0])
        self.znorm = self.est.znorm_space_bardist_
        self.params = [p for p in self.est.model_.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=float(settings["learning_rate"]), weight_decay=0.0)
        self.clip = float(settings["grad_clip"])
        self.use_amp = device.startswith("cuda") and torch.cuda.is_available()
        self.scaler = GradScaler() if self.use_amp else None
        # Steps whose float16 gradients overflowed. The scaler skips them while it
        # calibrates its scale, so they leave the weights unchanged.
        self.skipped_steps = 0

    def _loss(self, batch):
        torch, est = self.torch, self.est
        est.raw_space_bardist_ = batch.raw_space_bardist.to(self.znorm.borders.device)
        est.znorm_space_bardist_ = self.znorm
        est.fit_from_preprocessed(batch.X_context, batch.y_context, batch.cat_indices, batch.configs,
                                  performance_options=self.perf, y_train_mean=batch.y_train_mean,
                                  y_train_std=batch.y_train_std)
        with self.autocast(enabled=self.use_amp), self.sdpa():
            _, logits, _ = est.forward(batch.X_query, use_inference_mode=False)
            # A member that saw the negated target has its buckets mirrored by forward().
            logits = [lg.flip(-1) if c[0].flip_target else lg for lg, c in zip(logits, batch.configs, strict=True)]
            stacked = torch.stack(logits, dim=2)  # query, batch, estimator, bars
            q, b, e, n_bars = stacked.shape
            logits_bql = stacked.permute(1, 2, 0, 3).reshape(b * e, q, n_bars)
            targets = torch.stack([self.to_estimator_space(batch.y_query_raw[0], c[0]) for c in batch.configs])
            targets = targets.to(device=self.device, dtype=batch.y_query.dtype)
            return self.loss_fn(logits_BQL=logits_bql, targets_BQ=targets, bardist_loss_fn=self.znorm,
                                ce_loss_weight=1.0, crps_loss_weight=0.0, crls_loss_weight=0.0,
                                mse_loss_weight=0.0, mae_loss_weight=0.0)

    def steps(self, X: np.ndarray, Y: dict[str, np.ndarray], tasks: list[Task]):
        """Yields the loss of each task, in order, after its optimizer step. With
        `preprocess_workers` above 0, worker processes preprocess the next tasks on the
        CPU while the GPU trains on the current one."""
        if self.workers <= 0:
            for i, t in enumerate(tasks):
                y = Y[t.target]
                yield self._train(_build_batch(self.est, X[t.context], y[t.context], X[t.query], y[t.query], self.seed + i + 1))
            return
        from functools import partial

        from torch.utils.data import DataLoader

        threads = max(1, _allocated_cores() // (self.workers + 1))
        # spawn, not fork: this process holds a CUDA context, and a forked child must not use it.
        loader = DataLoader(TaskBatches(X, Y, tasks, self.model_path, self.n_estimators, self.seed),
                            batch_size=None, shuffle=False, num_workers=self.workers, collate_fn=_as_is,
                            worker_init_fn=partial(_worker_init, threads), multiprocessing_context="spawn",
                            prefetch_factor=2)
        for batch in loader:
            yield self._train(batch)

    def _train(self, batch) -> float:
        torch = self.torch
        self.opt.zero_grad()
        loss = self._loss(batch)
        if self.scaler is not None:
            with self.sdpa():
                self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.opt)
            torch.nn.utils.clip_grad_norm_(self.params, self.clip)
            scale = self.scaler.get_scale()
            self.scaler.step(self.opt)
            self.scaler.update()
            self.skipped_steps += int(self.scaler.get_scale() < scale)
        else:
            with self.sdpa():
                loss.backward()
            torch.nn.utils.clip_grad_norm_(self.params, self.clip)
            self.opt.step()
        return float(loss.detach().float().cpu())

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._save(self.est, path)


def make_backend(model_path: str, device: str, seed: int, settings: dict):
    """The fine-tuning backend. Tests replace this function with a stub."""
    return TabPFNFinetuner(model_path, device, seed, settings)


# -- the loop -------------------------------------------------------------------------------


def run_steps(backend, sampler: TaskSampler, n_steps: int, checkpoints: set[int],
              on_checkpoint: Callable[[int], None], rng: np.random.Generator) -> dict:
    """`n_steps` fine-tuning steps, one task each. The tasks are drawn first, in order, so
    the same seed gives the same tasks with or without preprocessing workers.
    `on_checkpoint(n)` runs after step n for every n in `checkpoints`, and before the
    first step for 0. The time of a step includes the wait for its batch, not the
    checkpoint work."""
    if 0 in checkpoints:
        on_checkpoint(0)
    tasks = [sampler.draw(rng) for _ in range(n_steps)]
    losses, seconds = [], []
    t0 = time.perf_counter()
    for s, loss in enumerate(backend.steps(sampler.X, sampler.Y, tasks), start=1):
        losses.append(loss)
        seconds.append(time.perf_counter() - t0)
        if s in checkpoints:
            on_checkpoint(s)
        t0 = time.perf_counter()
    if len(losses) != n_steps:
        raise MethodError(f"the fine-tune ran {len(losses)} of {n_steps} steps")
    curve = [float(np.mean(losses[i:i + LOSS_WINDOW])) for i in range(0, len(losses), LOSS_WINDOW)]
    return {"steps": n_steps, "skipped_steps": getattr(backend, "skipped_steps", 0),
            "loss_per_50_steps": curve, "seconds_per_step": float(np.mean(seconds)) if seconds else None,
            "seconds": float(np.sum(seconds)), "tasks": dict(sampler.counts), "task_hash": sampler.task_hash()}


@contextmanager
def _weights(method, path: str):
    """The baseline protocol of `method` with the weights in `path`."""
    saved = method.model_path
    method.model_path = path
    try:
        yield
    finally:
        method.model_path = saved


def _per_parent_mae(pred: np.ndarray, truth: np.ndarray, parents: np.ndarray) -> float:
    err = np.abs(pred - truth)
    return float(pd.Series(err).groupby(parents).mean().mean())


def _inner_score(method, path: str, X, y_c4, parents, train, score, seed: int) -> dict[int, float]:
    """Per-parent `d_c4` MAE of the inner score units for every n_estimators of the grid,
    the baseline's fit on the inner training units with the weights in `path`."""
    tr = train & np.isfinite(y_c4)
    sc = score & np.isfinite(y_c4)
    out = {}
    with _weights(method, path):
        for n in method.grid:
            Xtr, ytr, _ = method._subsample(X[tr], y_c4[tr], np.random.default_rng(seed))
            pred, _lo, _hi = method._fit_predict_quantiles(Xtr, ytr, X[sc], n, seed)
            out[int(n)] = _per_parent_mae(pred, y_c4[sc], parents[sc])
    return out


def _target_matrix(method, units: pd.DataFrame) -> dict[str, np.ndarray]:
    return {t: method._target_values(units, t) for t in EFFECT_TARGETS}


def model_dir(method, config: dict) -> Path:
    return results_root(config) / "models" / method_dirname(method.full_name) / (getattr(method, "split", "") or "split") / (getattr(method, "fold", "") or "all")


def finetune(method, X: np.ndarray, train_units: pd.DataFrame, config: dict) -> tuple[str, dict]:
    """P6 and P7 for one split and fold. Returns the weights the baseline protocol then
    uses (the published path when zero steps is kept) and the sidecar record."""
    s = settings_for(method.method_config)
    seed = int(config["seed"])
    published = method.model_path
    out_dir = model_dir(method, config)
    # P10: a rerun starts clean, so the folder never holds more than the selected checkpoint.
    if out_dir.exists():
        for stale in [out_dir / CHECKPOINT_NAME, *out_dir.glob(INNER_CHECKPOINT_NAME.format(n="*"))]:
            stale.unlink(missing_ok=True)
    Y = _target_matrix(method, train_units)
    parents = train_units["parent"].astype(str).to_numpy()
    info: dict[str, Any] = {"path": PATH_NAME, "settings": s, "decisions": DECISIONS, "note": IN_SAMPLE_NOTE,
                            "published_checkpoint": published}

    # P6: the step count on the first inner fold. Only its training units are fine-tuned
    # on and only its score units are scored.
    masks = method._inner_masks(train_units)
    if not masks:
        info.update({"selected_steps": 0, "selection": "no usable inner fold, so the published model is kept"})
        return published, info
    train, score = masks[0]
    if s["smoke"]:
        keep = np.sort(np.random.default_rng(seed).choice(np.flatnonzero(score), size=min(int(s["smoke_inner_units"]), int(score.sum())), replace=False))
        score = np.zeros(len(score), dtype=bool)
        score[keep] = True
    inner_units = train_units[train]
    inner_sampler = TaskSampler(inner_units, X[train], {t: v[train] for t, v in Y.items()}, s)
    counts = s["step_counts"]
    by_steps: dict[int, dict[int, float]] = {}

    def score_at(n: int, backend=None) -> None:
        if n == 0:
            by_steps[0] = _inner_score(method, published, X, Y["d_c4"], parents, train, score, seed)
            return
        path = out_dir / INNER_CHECKPOINT_NAME.format(n=n)
        backend.save(path)
        try:
            by_steps[n] = _inner_score(method, str(path), X, Y["d_c4"], parents, train, score, seed)
        finally:
            path.unlink(missing_ok=True)

    max_steps = max(counts)
    if max_steps > 0:
        inner_backend = make_backend(published, method.device, seed, s)
        inner = run_steps(inner_backend, inner_sampler, max_steps, set(counts), lambda n: score_at(n, inner_backend),
                          np.random.default_rng([seed, 1]))
        del inner_backend
    else:
        score_at(0)
        inner = {"steps": 0}
    mae = {n: min(v.values()) for n, v in by_steps.items()}
    best = min(mae, key=lambda n: (mae[n], n))  # ties keep the smaller count
    info.update({"inner_fold": 0, "inner_train_units": int(train.sum()), "inner_score_units": int(score.sum()),
                 "inner_mae_by_steps": {str(n): v for n, v in sorted(mae.items())},
                 "inner_mae_by_steps_and_estimators": {str(n): {str(k): x for k, x in v.items()} for n, v in sorted(by_steps.items())},
                 "inner_run": inner, "selected_steps": int(best)})
    if best == 0:
        info.update({"checkpoint": None, "checkpoint_bytes": None, "final_run": {"steps": 0}})
        if out_dir.exists() and not any(out_dir.iterdir()):
            out_dir.rmdir()
        return published, info

    # P7: the selected number of steps on the full training side.
    final_sampler = TaskSampler(train_units, X, Y, s)
    final_path = out_dir / CHECKPOINT_NAME
    final_backend = make_backend(published, method.device, seed, s)
    final = run_steps(final_backend, final_sampler, best, {best}, lambda n: final_backend.save(final_path),
                      np.random.default_rng([seed, 2]))
    del final_backend
    info.update({"final_run": final, "checkpoint": str(final_path), "checkpoint_bytes": final_path.stat().st_size})
    return str(final_path), info
