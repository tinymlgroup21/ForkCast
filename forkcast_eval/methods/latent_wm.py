"""Method 8: latent world model (spec section 6.8).

Encoder from the standardized source feature vector (model, quality, state and
compression groups, 105 columns) to a latent; action embedding from the
20-column encoding of one action slot; residual transition in the latent;
Gaussian decoder to the 90 standardized state, NLL and accuracy fields.
Trained on training transitions with a two-step consistency term, early
stopping on the inner folds, an ensemble of 5 members for the interval.
Deterministic on CPU. `torch` is imported only when the method is used.
"""

from __future__ import annotations

import json
import math
from itertools import product
from typing import Any

import numpy as np
import pandas as pd

from .. import features as F
from .. import history as H
from ..loader import STATE_FIELDS, TASKS, TEXT_SET_NAMES
from ..predictions import EFFECT_TARGETS, FULL_STATE_TARGETS, make_rows
from .base import Method

Z90 = 1.2816
SOURCE_GROUPS = ("model", "quality", "state", "compression")
SOURCE_COLS: list[str] = [c for g in SOURCE_GROUPS for c in F.GROUPS[g]]  # 105 columns
ACTION_COLS: list[str] = F.slot_identity_cols(1) + F.slot_setting_cols(1)  # 20 columns
FIELDS: list[str] = list(FULL_STATE_TARGETS)  # 90 decoder outputs
DEFAULTS: dict[str, Any] = {
    "latent_grid": [32, 64],
    "hidden_grid": [128, 256],
    "action_dim": 32,
    "dropout": 0.1,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 256,
    "epochs": 200,
    "patience": 20,
    "members": 5,
    "two_step_prob": 0.5,
    "device": "auto",
}


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise ImportError("torch is not installed in this environment; method 8 needs it") from exc
    return torch


def _dst_column(field: str) -> str:
    if field.startswith("state."):
        return "dst." + field[len("state."):]
    if field.startswith("nll."):
        return "dst.nll_" + field[len("nll."):]
    return "dst.acc_" + field[len("acc."):]


def _group_indicators(X: np.ndarray, names: list[str]) -> np.ndarray:
    """One indicator per feature group: 1 when every value of the group is missing."""
    cols = []
    for g in SOURCE_GROUPS:
        idx = [i for i, n in enumerate(names) if n in F.GROUPS[g]]
        cols.append(np.isnan(X[:, idx]).all(axis=1).astype(float))
    return np.column_stack(cols)


class Standardizer:
    """Per-column standardization fitted on the training side. A column that is constant on the
    training side (for example `vocab` when every training parent is Pythia) carries no information,
    so its standardized value is 0 whatever a score row holds; without this, a new family's vocabulary
    entered the network as hundreds of thousands of standard deviations and the predictions diverged
    (new_family, v3). Input values are clipped to [-clip, clip] for the same reason; targets are not
    clipped, so the heavy tail of the effects is learned as measured."""

    def __init__(self, X: np.ndarray, clip: float | None = None):
        self.clip = clip
        self.mean = np.nanmean(X, axis=0)
        self.sd = np.nanstd(X, axis=0)
        self.mean = np.where(np.isfinite(self.mean), self.mean, 0.0)
        self.constant = ~(np.isfinite(self.sd) & (self.sd > 0))
        self.sd = np.where(self.constant, 1.0, self.sd)

    def apply(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mean) / self.sd
        Z = np.where(self.constant, 0.0, Z)
        return np.clip(Z, -self.clip, self.clip) if self.clip else Z

    def invert(self, Z: np.ndarray) -> np.ndarray:
        return Z * self.sd + self.mean


def build_network(torch, n_in: int, n_action: int, latent: int, hidden: int, action_dim: int, dropout: float, n_out: int):
    nn = torch.nn

    def mlp(i, o):
        return nn.Sequential(nn.Linear(i, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, o))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = mlp(n_in, latent)
            self.action = mlp(n_action, action_dim)
            self.transition = mlp(latent + action_dim, latent)
            self.decoder = mlp(latent, 2 * n_out)

        def step(self, z, a):
            return z + self.transition(torch.cat([z, self.action(a)], dim=-1))

        def decode(self, z):
            out = self.decoder(z)
            mean, logvar = out[..., :n_out], out[..., n_out:]
            return mean, logvar.clamp(-10.0, 6.0)

    return Net()


def gaussian_nll(mean, logvar, target, mask):
    """Masked Gaussian negative log likelihood, averaged over available entries."""
    nll = 0.5 * (logvar + (target - mean) ** 2 / logvar.exp())
    nll = nll * mask
    return nll.sum() / mask.sum().clamp(min=1.0)


class LatentWorldModel(Method):
    name = "latent_wm"
    targets = list(EFFECT_TARGETS) + list(FULL_STATE_TARGETS)
    modes = ["one_shot", "rollout", "last_step_measured"]
    provides_oof = True

    def __init__(self, method_config=None, variant=""):
        super().__init__(method_config, variant)
        self.cfg = {**DEFAULTS, **(self.method_config or {})}
        self.members: list[Any] = []
        self.selected: dict[str, int] = {}

    # -- data ----------------------------------------------------------------------------------

    def _source_matrix(self, frame: pd.DataFrame, kind: str) -> np.ndarray:
        if kind == "unit":
            X, names = F.unit_features(frame, self.model_cards, "without", "full")
        else:
            X, names = F.transition_features(frame, self.model_cards, "without", "full")
        idx = [names.index(c) for c in SOURCE_COLS]
        return X[:, idx]

    @staticmethod
    def _action_matrix(actions: list[dict], eta0: np.ndarray) -> np.ndarray:
        cols = F._slot_block([[a] for a in actions], eta0, 1)
        return np.column_stack([cols[c] for c in ACTION_COLS])

    def _inputs(self, X_source: np.ndarray) -> np.ndarray:
        Z = self.x_std.apply(X_source)
        ind = _group_indicators(X_source, SOURCE_COLS)
        return np.concatenate([np.nan_to_num(Z, nan=0.0), ind], axis=1)

    def _transition_arrays(self, trans: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X = self._source_matrix(trans, "transition")
        actions = [json.loads(a) for a in trans["action_json"]]
        A = self._action_matrix(actions, trans["h.eta0"].to_numpy(dtype=float))
        Y = np.column_stack([trans[_dst_column(f)].to_numpy(dtype=float) for f in FIELDS])
        return X, A, Y, trans["dst_node"].to_numpy()

    def _pairs(self, trans: pd.DataFrame) -> np.ndarray:
        """Indices (i, j) of consecutive training transitions: edge i ends where edge j starts."""
        by_src: dict[tuple[str, str], list[int]] = {}
        for j, (p, s) in enumerate(zip(trans["parent"], trans["src_node"])):
            by_src.setdefault((p, s), []).append(j)
        pairs = []
        for i, (p, d) in enumerate(zip(trans["parent"], trans["dst_node"])):
            for j in by_src.get((p, d), []):
                pairs.append((i, j))
        return np.array(pairs, dtype=int).reshape(-1, 2)

    # -- training -------------------------------------------------------------------------------

    def _train_member(self, latent: int, hidden: int, seed: int, Xi, A, Yz, M, pairs, valid=None, epochs=None, rng=None):
        """One network. With `valid` (Xi, A, Yz, M) early stopping on its loss."""
        torch = _torch()
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        gen = rng if rng is not None else np.random.default_rng(seed)
        net = build_network(torch, Xi.shape[1], A.shape[1], latent, hidden, int(self.cfg["action_dim"]), float(self.cfg["dropout"]), len(FIELDS)).to(self.device)
        opt = torch.optim.AdamW(net.parameters(), lr=float(self.cfg["lr"]), weight_decay=float(self.cfg["weight_decay"]))
        t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=self.device)  # noqa: E731
        Xi_t, A_t, Y_t, M_t = t(Xi), t(A), t(Yz), t(M)
        n = len(Xi)
        batch = int(self.cfg["batch_size"])
        max_epochs = int(epochs or self.cfg["epochs"])
        patience = int(self.cfg["patience"])
        two_step = float(self.cfg["two_step_prob"])
        next_of = {}
        for i, j in pairs:
            next_of.setdefault(int(i), []).append(int(j))
        best, best_epoch, bad, best_state = math.inf, 0, 0, None
        for epoch in range(1, max_epochs + 1):
            net.train()
            order = gen.permutation(n)
            for start in range(0, n, batch):
                idx = order[start:start + batch]
                z = net.encoder(Xi_t[idx])
                z1 = net.step(z, A_t[idx])
                mean, logvar = net.decode(z1)
                loss = gaussian_nll(mean, logvar, Y_t[idx], M_t[idx])
                # two-step consistency: continue from the predicted latent along a following edge
                seconds = [(k, next_of[int(i)][int(gen.integers(len(next_of[int(i)])))]) for k, i in enumerate(idx) if int(i) in next_of and gen.random() < two_step]
                if seconds:
                    k_idx = torch.as_tensor([k for k, _ in seconds], device=self.device)
                    j_idx = torch.as_tensor([j for _, j in seconds], device=self.device)
                    z2 = net.step(z1[k_idx], A_t[j_idx])
                    mean2, logvar2 = net.decode(z2)
                    loss = loss + gaussian_nll(mean2, logvar2, Y_t[j_idx], M_t[j_idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            if valid is None:
                continue
            net.eval()
            with torch.no_grad():
                vX, vA, vY, vM = (t(v) for v in valid)
                mean, logvar = net.decode(net.step(net.encoder(vX), vA))
                vloss = float(gaussian_nll(mean, logvar, vY, vM))
            if vloss < best - 1e-6:
                best, best_epoch, bad = vloss, epoch, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        if valid is not None and best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        return net, (best_epoch if valid is not None else max_epochs), best

    def _predict_members(self, members, Xi: np.ndarray, actions_per_row: list[list[dict]], eta0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Roll every member through the action lists. Returns (mean, variance) in
        standardized target space, averaged over members with the mixture variance."""
        torch = _torch()
        n = len(Xi)
        means, vars_ = [], []
        max_len = max((len(a) for a in actions_per_row), default=0)
        with torch.no_grad():
            for net in members:
                z = net.encoder(torch.as_tensor(np.asarray(Xi, dtype=np.float32), device=self.device))
                out_mean = np.zeros((n, len(FIELDS)))
                out_var = np.zeros((n, len(FIELDS)))
                for k in range(max_len):
                    rows = [i for i, a in enumerate(actions_per_row) if len(a) > k]
                    acts = [actions_per_row[i][k] for i in rows]
                    A = torch.as_tensor(self._action_matrix(acts, eta0[rows]).astype(np.float32), device=self.device)
                    idx = torch.as_tensor(rows, device=self.device)
                    z_rows = net.step(z[idx], A)
                    z = z.clone()
                    z[idx] = z_rows
                    ends = [i for i in rows if len(actions_per_row[i]) == k + 1]
                    if ends:
                        e_idx = torch.as_tensor(ends, device=self.device)
                        mean, logvar = net.decode(z[e_idx])
                        out_mean[ends] = mean.cpu().numpy()
                        out_var[ends] = logvar.exp().cpu().numpy()
                means.append(out_mean)
                vars_.append(out_var)
        means_arr = np.stack(means)
        mean = means_arr.mean(axis=0)
        var = np.stack(vars_).mean(axis=0) + means_arr.var(axis=0)
        return mean, var

    def fit(self, train_units, train_transitions, config, rng) -> None:
        torch = _torch()
        if self.model_cards is None:
            raise RuntimeError("the latent world model needs the model cards; the runner sets them")
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if self.cfg["device"] == "auto" else str(self.cfg["device"])
        seed = int(config["seed"])
        trans = train_transitions[train_transitions["avail_src_state"] | (train_transitions["src_node"] == "root")].reset_index(drop=True)
        X, A, Y, dst_ids = self._transition_arrays(trans)
        self.x_std = Standardizer(X, clip=5.0)
        self.y_std = Standardizer(Y)
        Xi = self._inputs(X)
        Yz = np.nan_to_num(self.y_std.apply(Y), nan=0.0)
        M = np.isfinite(Y).astype(float)
        pairs = self._pairs(trans)
        parents = trans["parent"].to_numpy()

        # inner folds by parent, from the manifest's inner score units
        unit_parent = dict(zip(train_units["unit_id"], train_units["parent"]))
        fold_parents = [{unit_parent.get(u) for u in f["score_units"]} - {None} for f in self.inner_folds]
        masks = []
        for ps in fold_parents:
            score = np.isin(parents, list(ps))
            if score.sum() and (~score).sum() >= 2:
                masks.append((~score, score))

        # unit-level d_c4 for the selection: one-shot rollouts of the inner score units
        unit_par = train_units["parent"].to_numpy()
        grid = list(product([int(x) for x in self.cfg["latent_grid"]], [int(x) for x in self.cfg["hidden_grid"]]))
        scores: dict[str, float] = {}
        best_epochs: dict[str, list[int]] = {}
        oof_best: dict[str, Any] = {}
        X_units = self._source_matrix(train_units, "unit")
        Xi_units = self._inputs(X_units)
        programs = [json.loads(pj) for pj in train_units["program_json"]]
        eta0_units = train_units["h.eta0"].to_numpy(dtype=float)
        d_c4 = train_units["d_c4"].to_numpy(dtype=float)
        y0 = train_units["y0_c4"].to_numpy(dtype=float)
        nll_idx = FIELDS.index("nll.c4")
        for latent, hidden in grid:
            key = f"{latent}x{hidden}"
            fold_mae, epochs_k = [], []
            oof_pred = np.full(len(train_units), np.nan)
            oof_q10 = np.full(len(train_units), np.nan)
            oof_q90 = np.full(len(train_units), np.nan)
            for k, (tr, sc) in enumerate(masks):
                net, best_epoch, _ = self._train_member(latent, hidden, seed, Xi[tr], A[tr], Yz[tr], M[tr], self._pairs(trans[tr].reset_index(drop=True)),
                                                        valid=(Xi[sc], A[sc], Yz[sc], M[sc]), rng=np.random.default_rng(seed + 100 + k))
                epochs_k.append(best_epoch)
                score_units = np.isin(unit_par, list(fold_parents[k]))
                if not score_units.any():
                    continue
                rows = np.flatnonzero(score_units)
                mean, var = self._predict_members([net], Xi_units[rows], [programs[i] for i in rows], eta0_units[rows])
                pred_nll = self.y_std.invert(mean)[:, nll_idx]
                sd = np.sqrt(var[:, nll_idx]) * self.y_std.sd[nll_idx]
                oof_pred[rows] = pred_nll - y0[rows]
                oof_q10[rows] = oof_pred[rows] - Z90 * sd
                oof_q90[rows] = oof_pred[rows] + Z90 * sd
                err = np.abs(oof_pred[rows] - d_c4[rows])
                ok = np.isfinite(err)
                if ok.any():
                    fold_mae.append(float(pd.Series(err[ok]).groupby(unit_par[rows][ok]).mean().mean()))
            if fold_mae:
                scores[key] = float(np.mean(fold_mae))
                best_epochs[key] = epochs_k
                oof_best[key] = (oof_pred, oof_q10, oof_q90)
        if scores:
            best_key = min(scores, key=scores.get)
            latent, hidden = (int(v) for v in best_key.split("x"))
            n_epochs = max(1, int(round(float(np.mean(best_epochs[best_key])))))
        else:
            latent, hidden = grid[0]
            n_epochs = int(self.cfg["epochs"])
            self.notes["selection"] = "no usable inner fold; first grid point and the maximum epochs"
        self.selected = {"latent": latent, "hidden": hidden, "epochs": n_epochs}

        # final ensemble on the full training side
        self.members = []
        for i in range(int(self.cfg["members"])):
            net, _, _ = self._train_member(latent, hidden, seed + i, Xi, A, Yz, M, pairs, valid=None, epochs=n_epochs, rng=np.random.default_rng(seed + i))
            self.members.append(net)
        if scores:
            pred, q10, q90 = oof_best[best_key]
            ok = np.isfinite(pred)
            self.oof = pd.DataFrame({"unit_id": train_units["unit_id"].to_numpy()[ok], "target": "d_c4", "mode": "one_shot",
                                     "pred": pred[ok], "q10": q10[ok], "q90": q90[ok]})
        self.n_train = int(len(trans))
        self.selected_hyperparameters = {"one_shot": {**self.selected, "grid_scores": scores, "best_epochs": best_epochs.get(best_key if scores else "", []),
                                                      "members": int(self.cfg["members"]), "device": self.device, "n_transitions": self.n_train,
                                                      "n_two_step_pairs": int(len(pairs))}}
        self.compute = "gpu" if self.device.startswith("cuda") else "cpu"

    # -- prediction ----------------------------------------------------------------------------

    def _rows_from(self, score_units: pd.DataFrame, mean_z: np.ndarray, var_z: np.ndarray, mode: str, base_nll: dict[str, np.ndarray] | None = None) -> pd.DataFrame:
        mean = self.y_std.invert(mean_z)
        sd = np.sqrt(var_z) * self.y_std.sd
        frames = []
        for target in self.targets:
            if target in EFFECT_TARGETS:
                t = target[2:]
                j = FIELDS.index(f"nll.{t}")
                pred = mean[:, j] - score_units[f"y0_{t}"].to_numpy(dtype=float)
                s = sd[:, j]
            else:
                j = FIELDS.index(target)
                pred, s = mean[:, j], sd[:, j]
            frames.append(make_rows(score_units, target, mode, pred, pred - Z90 * s, pred + Z90 * s, self.n_train))
        return pd.concat(frames, ignore_index=True)

    def predict(self, score_units, transitions, mode) -> pd.DataFrame:
        if mode in ("one_shot", "rollout"):
            X = self._source_matrix(score_units, "unit")
            programs = [json.loads(pj) for pj in score_units["program_json"]]
            mean, var = self._predict_members(self.members, self._inputs(X), programs, score_units["h.eta0"].to_numpy(dtype=float))
            return self._rows_from(score_units, mean, var, mode)
        trans = transitions.set_index("dst_node")
        ok = score_units["unit_id"].isin(trans.index).to_numpy()
        n = len(score_units)
        mean = np.full((n, len(FIELDS)), np.nan)
        var = np.full((n, len(FIELDS)), np.nan)
        if ok.any():
            sub = trans.loc[score_units.loc[ok, "unit_id"]].reset_index()
            X = self._source_matrix(sub, "transition")
            actions = [[json.loads(a)] for a in sub["action_json"]]
            m, v = self._predict_members(self.members, self._inputs(X), actions, sub["h.eta0"].to_numpy(dtype=float))
            mean[ok], var[ok] = m, v
        return self._rows_from(score_units, mean, var, mode)
