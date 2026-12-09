"""Method 5: scaling laws (spec section 6.5 and Appendix C).

Law Q (quantization alone), law P (pruning alone), law PR (pruning then
recovery) and law PQ (pruning then quantization, additive). Every other program
is unavailable (Q7). One fit per text set, pruning or quantization method, and
recovery kind, on the training side. Units without tokens seen are not covered.
"""

from __future__ import annotations

import json
import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from ..history import BUDGET_1_TOKENS, is_nm, sparsity_num
from ..predictions import EFFECT_TARGETS, make_rows
from .base import Method

Z90 = 1.2816
MIN_UNITS = 10
GAMMA_GRID = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)
KNM_GRID = (-0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
RIDGE = 1e-3
Q_BOUNDS = ([1e-12, 0.0, 0.0, 0.1], [1e6, 5.0, 5.0, 20.0])
Q_P0 = [1.0, 0.5, 0.5, 2.0]


def program_shape(program: list[dict]) -> str | None:
    """`Q`, `P`, `PQ`, `PR` or None for an uncovered program."""
    ops = [a.get("op") for a in program]
    if ops == ["quant"]:
        return "Q"
    if ops == ["prune"]:
        return "P"
    if ops == ["prune", "quant"]:
        return "PQ"
    if ops == ["prune", "train"] and program[1].get("kind") in ("ft", "lora"):
        return "PR"
    return None


def law_q_log(X: np.ndarray, C: float, a: float, b: float, g: float) -> np.ndarray:
    """log d_Q for X = (log D, log N, P) stacked as rows."""
    logD, logN, P = X
    return np.log(C) + a * logD - b * logN - P / g


def fit_law_q(N: np.ndarray, D: np.ndarray, P: np.ndarray, d: np.ndarray) -> dict[str, Any]:
    """Least squares on log d over units with d > 0. Returns the parameters and
    `s_log`, or `fallback` true when the fit fails or has too few units."""
    keep = np.isfinite(d) & (d > 0) & np.isfinite(N) & np.isfinite(D) & np.isfinite(P)
    out: dict[str, Any] = {"n_used": int(keep.sum()), "n_dropped_nonpositive": int(np.isfinite(d).sum() - keep.sum()), "fallback": False}
    if keep.sum() < MIN_UNITS:
        out["fallback"] = True
        return out
    X = np.vstack([np.log(D[keep]), np.log(N[keep]), P[keep].astype(float)])
    y = np.log(d[keep])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            params, _ = curve_fit(law_q_log, X, y, p0=Q_P0, bounds=Q_BOUNDS, maxfev=20000)
    except (RuntimeError, ValueError):
        out["fallback"] = True
        out["error"] = "no convergence"
        return out
    resid = y - law_q_log(X, *params)
    out.update({"C": float(params[0]), "a": float(params[1]), "b": float(params[2]), "g": float(params[3]),
                "s_log": float(np.std(resid, ddof=1)) if resid.size > 1 else 0.0})
    return out


def predict_law_q(fit: dict[str, Any], N: np.ndarray, D: np.ndarray, P: np.ndarray) -> np.ndarray:
    X = np.vstack([np.log(N * 0 + D), np.log(N), P.astype(float)])
    return np.exp(law_q_log(X, fit["C"], fit["a"], fit["b"], fit["g"]))


def _standardizer(values: np.ndarray) -> tuple[float, float]:
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=0))
    return mean, (sd if sd > 0 else 1.0)


def fit_law_p(N: np.ndarray, L0: np.ndarray, D: np.ndarray, s: np.ndarray, nm: np.ndarray, d: np.ndarray) -> dict[str, Any]:
    """Grid over gamma and k_nm, ridge regression for the four beta in raw units."""
    keep = np.isfinite(d) & np.isfinite(N) & np.isfinite(L0) & np.isfinite(D) & np.isfinite(s)
    out: dict[str, Any] = {"n_used": int(keep.sum()), "fallback": False}
    if keep.sum() < MIN_UNITS:
        out["fallback"] = True
        return out
    lnN, L0k, lnD = np.log(N[keep]), L0[keep], np.log(D[keep])
    stats = {"lnN": _standardizer(lnN), "L0": _standardizer(L0k), "lnD": _standardizer(lnD)}
    Z = np.column_stack([np.ones(keep.sum()), (lnN - stats["lnN"][0]) / stats["lnN"][1], (L0k - stats["L0"][0]) / stats["L0"][1],
                         (lnD - stats["lnD"][0]) / stats["lnD"][1]])
    y = d[keep]
    best = None
    for gamma in GAMMA_GRID:
        for knm in KNM_GRID:
            factor = (s[keep] / 0.3) ** gamma * (1.0 + knm * nm[keep])
            Xg = Z * factor[:, None]
            beta = np.linalg.solve(Xg.T @ Xg + RIDGE * np.eye(4), Xg.T @ y)
            pred = Xg @ beta
            mae = float(np.mean(np.abs(pred - y)))
            if best is None or mae < best["mae"]:
                best = {"gamma": gamma, "k_nm": knm, "beta": beta.tolist(), "mae": mae, "s_raw": float(np.std(y - pred, ddof=1)) if y.size > 1 else 0.0}
    out.update(best)
    out["standardizers"] = {k: list(v) for k, v in stats.items()}
    return out


def predict_law_p(fit: dict[str, Any], N: np.ndarray, L0: np.ndarray, D: np.ndarray, s: np.ndarray, nm: np.ndarray) -> np.ndarray:
    st = fit["standardizers"]
    Z = np.column_stack([np.ones(len(N)), (np.log(N) - st["lnN"][0]) / st["lnN"][1], (L0 - st["L0"][0]) / st["L0"][1],
                         (np.log(D) - st["lnD"][0]) / st["lnD"][1]])
    factor = (s / 0.3) ** fit["gamma"] * (1.0 + fit["k_nm"] * nm)
    return (Z @ np.asarray(fit["beta"])) * factor


def fit_law_pr(d_p: np.ndarray, d_post: np.ndarray, d: np.ndarray) -> dict[str, Any]:
    """`m >= 0` by least squares on log d given the fitted d_P."""
    keep = np.isfinite(d) & (d > 0) & np.isfinite(d_p) & (d_p > 0) & np.isfinite(d_post)
    out: dict[str, Any] = {
        "n_used": int(keep.sum()),
        "n_dropped_nonpositive": int((np.isfinite(d) & (d <= 0)).sum()),
        "n_dropped_dp_nonpositive": int((np.isfinite(d_p) & (d_p <= 0) & np.isfinite(d) & (d > 0)).sum()),
        "fallback": False,
    }
    if keep.sum() < MIN_UNITS:
        out["fallback"] = True
        return out
    x = -np.log(1.0 + d_post[keep] / BUDGET_1_TOKENS)
    y = np.log(d[keep]) - np.log(d_p[keep])
    denom = float(np.sum(x * x))
    m = max(0.0, float(np.sum(x * y) / denom)) if denom > 0 else 0.0
    resid = y - m * x
    out.update({"m": m, "s_log": float(np.std(resid, ddof=1)) if resid.size > 1 else 0.0})
    return out


class ScalingLaw(Method):
    name = "scaling_law"
    targets = list(EFFECT_TARGETS)
    modes = ["one_shot"]

    def __init__(self, method_config=None, variant=""):
        super().__init__(method_config, variant)
        self.fits: dict[str, dict[str, dict[str, Any]]] = {}  # target -> law key -> fit
        self.setting_means: dict[str, dict[str, float]] = {}  # target -> setting key -> mean d (fallback)

    # -- unit decomposition ------------------------------------------------------------------

    @staticmethod
    def _decompose(units: pd.DataFrame) -> pd.DataFrame:
        programs = [json.loads(pj) for pj in units["program_json"]]
        rows = []
        for program in programs:
            shape = program_shape(program)
            prune = next((a for a in program if a.get("op") == "prune"), None)
            quant = next((a for a in program if a.get("op") == "quant"), None)
            train = next((a for a in program if a.get("op") == "train"), None)
            rows.append({
                "shape": shape or "",
                "prune_method": prune.get("method", "") if prune else "",
                "s": sparsity_num(prune["sparsity"]) if prune else float("nan"),
                "nm": float(is_nm(prune["sparsity"])) if prune else 0.0,
                "quant_method": quant.get("method", "") if quant else "",
                "bits": float(quant["bits"]) if quant else float("nan"),
                "kind": train.get("kind", "") if train else "",
            })
        out = pd.DataFrame(rows, index=units.index)
        out["N"] = units["params_exact"].to_numpy(dtype=float)
        out["D"] = units["h.tokens_seen"].to_numpy(dtype=float)
        out["L0"] = units["y0_c4"].to_numpy(dtype=float)
        out["D_post"] = units["h.tokens_since_parent"].to_numpy(dtype=float)
        return out

    # -- fit ---------------------------------------------------------------------------------------

    def fit(self, train_units, train_transitions, config, rng) -> None:
        dec = self._decompose(train_units)
        covered = (dec["shape"] != "") & np.isfinite(dec["D"])
        self.notes["train_units_covered"] = int(covered.sum())
        self.notes["train_units_without_tokens_seen"] = int((dec["shape"] != "").sum() - covered.sum())
        for target in self.targets:
            d_all = train_units[target].to_numpy(dtype=float)
            avail = train_units[f"avail_{target}"].to_numpy(dtype=bool) & covered.to_numpy()
            fits: dict[str, dict[str, Any]] = {}
            means: dict[str, float] = {}
            # Law Q per quantization method
            q_mask = avail & (dec["shape"] == "Q").to_numpy()
            for method in sorted(dec.loc[q_mask, "quant_method"].unique()):
                m = q_mask & (dec["quant_method"] == method).to_numpy()
                fit = fit_law_q(dec["N"].to_numpy()[m], dec["D"].to_numpy()[m], dec["bits"].to_numpy()[m], d_all[m])
                fit["distinct"] = self._distinct(dec[m])
                fits[f"Q:{method}"] = fit
                for bits in sorted(dec.loc[m, "bits"].unique()):
                    mb = m & (dec["bits"] == bits).to_numpy()
                    means[f"Q:{method}:{bits:g}"] = float(np.mean(d_all[mb]))
            # Law P per pruning method
            p_mask = avail & (dec["shape"] == "P").to_numpy()
            for method in sorted(dec.loc[p_mask, "prune_method"].unique()):
                m = p_mask & (dec["prune_method"] == method).to_numpy()
                fit = fit_law_p(dec["N"].to_numpy()[m], dec["L0"].to_numpy()[m], dec["D"].to_numpy()[m], dec["s"].to_numpy()[m], dec["nm"].to_numpy()[m], d_all[m])
                fit["distinct"] = self._distinct(dec[m])
                fits[f"P:{method}"] = fit
                for s in sorted(dec.loc[m, "s"].unique()):
                    for nm in (0.0, 1.0):
                        ms = m & (dec["s"] == s).to_numpy() & (dec["nm"] == nm).to_numpy()
                        if ms.any():
                            means[f"P:{method}:{s:g}:{nm:g}"] = float(np.mean(d_all[ms]))
            # Law PR per (pruning method, kind)
            pr_mask = avail & (dec["shape"] == "PR").to_numpy()
            for (method, kind), _g in dec[pr_mask].groupby(["prune_method", "kind"], sort=True):
                m = pr_mask & (dec["prune_method"] == method).to_numpy() & (dec["kind"] == kind).to_numpy()
                p_fit = fits.get(f"P:{method}")
                if p_fit is None or p_fit.get("fallback"):
                    fit = {"fallback": True, "n_used": 0, "reason": "law P unavailable"}
                else:
                    d_p = predict_law_p(p_fit, dec["N"].to_numpy()[m], dec["L0"].to_numpy()[m], dec["D"].to_numpy()[m], dec["s"].to_numpy()[m], dec["nm"].to_numpy()[m])
                    fit = fit_law_pr(d_p, dec["D_post"].to_numpy()[m], d_all[m])
                fit["distinct"] = self._distinct(dec[m])
                fits[f"PR:{method}:{kind}"] = fit
                for budget_tokens in sorted(dec.loc[m, "D_post"].unique()):
                    mb = m & (dec["D_post"] == budget_tokens).to_numpy()
                    means[f"PR:{method}:{kind}:{budget_tokens:g}"] = float(np.mean(d_all[mb]))
            # PQ fallback means
            pq_mask = avail & (dec["shape"] == "PQ").to_numpy()
            for (pm, qm, bits, s), _g in dec[pq_mask].groupby(["prune_method", "quant_method", "bits", "s"], sort=True):
                m = pq_mask & (dec["prune_method"] == pm).to_numpy() & (dec["quant_method"] == qm).to_numpy() & (dec["bits"] == bits).to_numpy() & (dec["s"] == s).to_numpy()
                means[f"PQ:{pm}:{qm}:{bits:g}:{s:g}"] = float(np.mean(d_all[m]))
            self.fits[target] = fits
            self.setting_means[target] = means
        self.selected_hyperparameters = {"laws": {t: {k: {kk: vv for kk, vv in f.items() if kk != "standardizers"} for k, f in fits.items()} for t, fits in self.fits.items()}}
        self.n_train = int(covered.sum())

    @staticmethod
    def _distinct(dec: pd.DataFrame) -> dict[str, int]:
        return {"N": int(dec["N"].nunique()), "D": int(dec["D"].nunique()), "P": int(dec["bits"].dropna().nunique()), "s": int(dec["s"].dropna().nunique())}

    # -- predict ---------------------------------------------------------------------------------

    def predict(self, score_units, transitions, mode) -> pd.DataFrame:
        dec = self._decompose(score_units)
        frames = []
        n = len(score_units)
        for target in self.targets:
            fits = self.fits[target]
            means = self.setting_means[target]
            pred = np.full(n, np.nan)
            q10 = np.full(n, np.nan)
            q90 = np.full(n, np.nan)
            n_train = np.zeros(n)
            no_recovery_factor = 0
            for i in range(n):
                row = dec.iloc[i]
                shape = row["shape"]
                if not shape or not np.isfinite(row["D"]):
                    continue
                value, lo, hi, used = self._predict_one(fits, means, row, shape)
                if value is None:
                    continue
                if used == "PR_no_recovery_factor":
                    no_recovery_factor += 1
                pred[i], q10[i], q90[i], n_train[i] = value, lo, hi, used if isinstance(used, (int, float)) else 0
            frames.append(make_rows(score_units, target, mode, pred, q10, q90, n_train))
            if no_recovery_factor:
                self.notes[f"{target}_rows_without_recovery_factor"] = no_recovery_factor
        return pd.concat(frames, ignore_index=True)

    def _predict_q(self, fits, means, row) -> tuple[float, float, float, Any] | None:
        fit = fits.get(f"Q:{row['quant_method']}")
        if fit is None:
            return None
        if fit.get("fallback"):
            mean = means.get(f"Q:{row['quant_method']}:{row['bits']:g}")
            if mean is None:
                return None
            lo, hi = self.fallback_interval("d_c4", np.array([mean]))
            return mean, float(lo[0]), float(hi[0]), fit["n_used"]
        value = float(predict_law_q(fit, np.array([row["N"]]), np.array([row["D"]]), np.array([row["bits"]]))[0])
        return value, value * math.exp(-Z90 * fit["s_log"]), value * math.exp(Z90 * fit["s_log"]), fit["n_used"]

    def _predict_p(self, fits, means, row) -> tuple[float, float, float, Any] | None:
        fit = fits.get(f"P:{row['prune_method']}")
        if fit is None:
            return None
        if fit.get("fallback"):
            mean = means.get(f"P:{row['prune_method']}:{row['s']:g}:{row['nm']:g}")
            if mean is None:
                return None
            lo, hi = self.fallback_interval("d_c4", np.array([mean]))
            return mean, float(lo[0]), float(hi[0]), fit["n_used"]
        value = float(predict_law_p(fit, np.array([row["N"]]), np.array([row["L0"]]), np.array([row["D"]]), np.array([row["s"]]), np.array([row["nm"]]))[0])
        return value, value - Z90 * fit["s_raw"], value + Z90 * fit["s_raw"], fit["n_used"]

    def _predict_one(self, fits, means, row, shape) -> tuple[float | None, float, float, Any]:
        if shape == "Q":
            r = self._predict_q(fits, means, row)
            return (None, 0.0, 0.0, 0) if r is None else r
        if shape == "P":
            r = self._predict_p(fits, means, row)
            return (None, 0.0, 0.0, 0) if r is None else r
        if shape == "PQ":
            p = self._predict_p(fits, means, row)
            q = self._predict_q(fits, means, row)
            if p is None or q is None:
                mean = means.get(f"PQ:{row['prune_method']}:{row['quant_method']}:{row['bits']:g}:{row['s']:g}")
                if mean is None:
                    return None, 0.0, 0.0, 0
                lo, hi = self.fallback_interval("d_c4", np.array([mean]))
                return mean, float(lo[0]), float(hi[0]), 0
            value = p[0] + q[0]
            half = math.sqrt(((p[2] - p[1]) / 2) ** 2 + ((q[2] - q[1]) / 2) ** 2)
            return value, value - half, value + half, p[3]
        if shape == "PR":
            fit = fits.get(f"PR:{row['prune_method']}:{row['kind']}")
            if fit is None:
                return None, 0.0, 0.0, 0
            if fit.get("fallback"):
                mean = means.get(f"PR:{row['prune_method']}:{row['kind']}:{row['D_post']:g}")
                if mean is None:
                    return None, 0.0, 0.0, 0
                lo, hi = self.fallback_interval("d_c4", np.array([mean]))
                return mean, float(lo[0]), float(hi[0]), fit["n_used"]
            p = self._predict_p(fits, means, row)
            if p is None:
                return None, 0.0, 0.0, 0
            d_p = p[0]
            if not d_p > 0:
                return d_p, p[1], p[2], "PR_no_recovery_factor"
            value = d_p * (1.0 + row["D_post"] / BUDGET_1_TOKENS) ** (-fit["m"])
            return value, value * math.exp(-Z90 * fit["s_log"]), value * math.exp(Z90 * fit["s_log"]), fit["n_used"]
        return None, 0.0, 0.0, 0
