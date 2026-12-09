"""LLM features for TabPFN and GBDT (TabPFN LLM-features build prompt, section 2).

`tabpfn:llm` and `gbdt:llm` use the tabular features of `features.unit_features`
followed by m principal components of the unit-text embeddings of
`forkcast_eval.llm_features`. The PCA is fitted on the training units of the
split only and whitened (L4). Everything else of the two methods stays as it is.

Variant parts, right after `llm` and in this order (L1, L5 and open question 1):

- `cardonly`: the text is the Model card and Program blocks only (L5).
- `adapter`: the split's `forkcast:effects:oneshot` adapter is loaded on the base
  model. The adapter has fitted the labels of the training units, so the
  features of training rows may carry those labels. The method refuses an
  adapter trained on any unit outside the training side of the split.

The base parts (`reduced`, `with_history`) follow, for example
`tabpfn:llm:with_history` or `gbdt:llm:adapter:reduced`. With m = 0 no model is
loaded and the features are those of the base method, so the prediction files
equal the base method's (L5).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import features as F
from .. import llm_features as LF

LLM_PART = "llm"
LLM_OPTIONS = ("cardonly", "adapter")

DEFAULTS: dict[str, Any] = {
    "m": 16,
    "model": "Qwen/Qwen3.5-9B",
    "revision": None,
    "dtype": "bfloat16",
    "whiten": True,
    "max_batch_tokens": 16384,
    "cache_dir": None,
    # True on a node without a GPU: a cache miss is an error instead of a model load.
    "require_cached": False,
    "adapter_method": "forkcast:effects:oneshot",
    "adapter_paths": {},
}

# Section 0.3 of the build prompt, recorded in every sidecar.
DECISIONS: dict[str, str] = {
    "L1": "method names tabpfn:llm and gbdt:llm. The parts cardonly and adapter come right after llm, then reduced and with_history",
    "L2": "text: the root state record and the Program block of the one-shot ForkCast prompt, without the system sentence and the Change line",
    "L3": "Qwen/Qwen3.5-9B, no adapter, bf16. The mean over the text tokens of the last hidden state, the output of the final norm",
    "L4": "PCA fitted on the training units of the split only, whitened, m = 16 components appended to the tabular features",
    "L5": "m = 0 gives the base method's features. tabpfn:llm:cardonly (Model card and Program blocks only) runs on new_family only",
    "L6": "cache content-addressed by the SHA256 of (text, model id, resolved revision, pooling, adapter) under "
          "results/features/llm_embeddings/, one cache for both results roots, no label in it",
    "L7": "embeddings only for the units of the frames the method receives. The text reads root and program columns only",
    "L8": "hyperparameters as the base methods (TabPFN n_estimators in (4, 8), the GBDT grid of section 6.4), selected on the "
          "inner folds with the added features",
    "L9": "the five development splits, loso, the five single-action views",
    "L10": "paired differences tabpfn:llm - tabpfn, gbdt:llm - gbdt and tabpfn:llm - gbdt:llm per split, bootstrap over parents",
    "Q1": "the adapter part loads the split's forkcast:effects:oneshot adapter, built next to the base-model variant",
    "confirmed": "L1 to L10 accepted and open question 1 answered (both variants) on 29 Nov 2026",
}


@dataclass(frozen=True)
class LLMSpec:
    cardonly: bool = False
    adapter: bool = False

    @property
    def text(self) -> str:
        return "cardonly" if self.cardonly else "full"


def split_llm_parts(feature_parts: str, model_part: str = "") -> tuple[str, LLMSpec | None]:
    """Remove `llm` and its options from a variant before `features.variant_modes`
    reads it. Returns the remaining parts and the LLM spec, or None without `llm`."""
    parts = [p for p in feature_parts.split(":") if p]
    if LLM_PART not in parts:
        stray = [p for p in parts if p in LLM_OPTIONS]
        if stray:
            raise ValueError(f"variant parts {stray} need llm before them, as in :llm:{stray[0]}")
        return feature_parts, None
    if model_part:
        raise ValueError(f"llm does not combine with {model_part}")
    if parts[0] != LLM_PART:
        raise ValueError("llm comes first among the feature parts, as in tabpfn:llm:with_history: the name sets the results folder")
    k = 1
    options: list[str] = []
    while k < len(parts) and parts[k] in LLM_OPTIONS:
        options.append(parts[k])
        k += 1
    rest = parts[k:]
    misplaced = [p for p in rest if p in LLM_OPTIONS or p == LLM_PART]
    if misplaced or options != [o for o in LLM_OPTIONS if o in options] or len(set(options)) != len(options):
        raise ValueError(f"write the llm options right after llm and in the order {':'.join(LLM_OPTIONS)}")
    return ":".join(rest), LLMSpec(cardonly="cardonly" in options, adapter="adapter" in options)


# ---------------------------------------------------------------------------
# PCA (L4)
# ---------------------------------------------------------------------------

@dataclass
class PCA:
    mean: np.ndarray
    components: np.ndarray  # (k, d), unit rows
    scale: np.ndarray  # (k,), the standard deviation of each component when whitened, else 1
    explained_variance_ratio: np.ndarray
    m: int
    n_fit: int
    notes: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def fit(cls, E: np.ndarray, m: int, whiten: bool = True) -> "PCA":
        E = np.asarray(E, dtype=np.float64)
        n, d = E.shape
        mean = E.mean(axis=0)
        _U, S, Vt = np.linalg.svd(E - mean, full_matrices=False)
        # Sign convention: the largest loading of each component is positive, so the
        # components do not flip between runs.
        idx = np.argmax(np.abs(Vt), axis=1)
        signs = np.sign(Vt[np.arange(Vt.shape[0]), idx])
        signs[signs == 0] = 1.0
        Vt = Vt * signs[:, None]
        var = S ** 2 / max(n - 1, 1)
        total = float(var.sum())
        k = int(min(m, Vt.shape[0]))
        notes: dict[str, Any] = {}
        if k < m:
            notes["components_padded_with_zero"] = int(m - k)
        ev = var[:k]
        scale = np.sqrt(ev) if whiten else np.ones(k)
        # A component with no variance (fewer distinct texts than m) is left unscaled.
        flat = ev <= (float(var[0]) * 1e-12 if var.size else 0.0)
        if whiten and flat.any():
            notes["components_without_variance"] = int(flat.sum())
            scale = np.where(flat, 1.0, scale)
        ratio = ev / total if total > 0 else np.zeros(k)
        return cls(mean, Vt[:k], scale, ratio, int(m), int(n), notes)

    def transform(self, E: np.ndarray) -> np.ndarray:
        Z = ((np.asarray(E, dtype=np.float64) - self.mean) @ self.components.T) / self.scale
        if Z.shape[1] < self.m:
            Z = np.column_stack([Z, np.zeros((Z.shape[0], self.m - Z.shape[1]))])
        return Z


# ---------------------------------------------------------------------------
# The adapter of the split (open question 1)
# ---------------------------------------------------------------------------

def check_adapter(adapter_path: str | Path, train_ids: list[str] | set[str]) -> int:
    """Refuse an adapter trained on a unit outside the training side. ForkCast writes
    its training examples next to the epoch folders (`train_examples.jsonl`)."""
    path = Path(adapter_path)
    examples = path.parent / "train_examples.jsonl"
    if not examples.is_file():
        raise RuntimeError(f"no {examples.name} next to the adapter {path}: its training units cannot be checked")
    allowed = set(train_ids)
    names = []
    with open(examples) as f:
        for line in f:
            if line.strip():
                names.append(str(json.loads(line)["name"]))
    outside = sorted(set(names) - allowed)
    if outside:
        raise RuntimeError(f"the adapter {path} was trained on {len(outside)} units outside the training side, for example "
                           f"{outside[0]}; it could carry score labels")
    return len(names)


def resolve_adapter(config: dict, cfg: dict[str, Any], split: str | None, fold: str | None) -> dict[str, Any]:
    """`llm.adapter_paths` (keys `split/fold` or `split`), else the adapter the
    split's `forkcast:effects:oneshot` run kept, from its sidecar."""
    from ..predictions import read_sidecar, sidecar_path

    paths = cfg.get("adapter_paths") or {}
    explicit = paths.get(f"{split}/{fold}") or paths.get(str(split))
    if explicit:
        return {"adapter_path": str(explicit), "adapter_source": "config"}
    method = str(cfg["adapter_method"])
    side = sidecar_path(config, str(split), method, str(fold or "all"))
    if not side.is_file():
        raise RuntimeError(f"no {method} sidecar for {split}/{fold} ({side}): run it first or set llm.adapter_paths")
    meta = read_sidecar(side)
    if meta.get("split") != split or meta.get("fold") != (fold or "all"):
        raise RuntimeError(f"{side} is for {meta.get('split')}/{meta.get('fold')}, not {split}/{fold}")
    sel = meta.get("selected_hyperparameters") or {}
    if not sel.get("adapter"):
        raise RuntimeError(f"{side} names no adapter")
    return {"adapter_path": str(sel["adapter"]), "adapter_source": str(side), "adapter_epoch_kept": sel.get("epoch_kept"),
            "adapter_config_hash": meta.get("config_hash")}


# ---------------------------------------------------------------------------
# The feature function
# ---------------------------------------------------------------------------

class LLMFeatures:
    """The PCA of L4 and the feature function that appends its components to
    `unit_features`. `fit` sees the training units only. `info` goes to the
    sidecar under `notes.llm_features`."""

    def __init__(self, method_config: dict[str, Any], spec: LLMSpec):
        cfg = {**DEFAULTS, "adapter_paths": {}, **(method_config.get("llm") or {})}
        m = cfg["m"]
        if isinstance(m, bool) or not isinstance(m, int) or m < 0:
            raise ValueError(f"llm.m is a whole number of at least 0, not {m!r}")
        # The resolved settings go into the method config, so the sidecar and the
        # config hash record them.
        method_config["llm"] = dict(cfg)
        self.cfg = cfg
        self.spec = spec
        self.m = int(m)
        self.names = [f"llm.pc{k}" for k in range(1, self.m + 1)]
        self.pca: PCA | None = None
        self.settings: dict[str, Any] | None = None
        self.root: Path | None = None
        self._fit_ids: list[str] | None = None
        self._fit_Z: np.ndarray | None = None
        self.info: dict[str, Any] = {"m": self.m, "text": spec.text, "adapter": spec.adapter, "pooling": LF.POOLING,
                                     "whiten": bool(cfg["whiten"]), "model": cfg["model"], "decisions": dict(DECISIONS)}

    def settings_for(self, config: dict, split: str | None, fold: str | None, train_ids: list[str]) -> dict[str, Any]:
        s = {k: self.cfg[k] for k in ("model", "revision", "dtype", "max_batch_tokens", "cache_dir", "require_cached")}
        s["text"] = self.spec.text
        s["adapter_path"] = None
        if self.spec.adapter:
            s.update(resolve_adapter(config, self.cfg, split, fold))
            s["adapter_training_units"] = check_adapter(s["adapter_path"], train_ids)
        return s

    def fit(self, train_units: pd.DataFrame, model_cards: pd.DataFrame, config: dict, split: str | None, fold: str | None) -> None:
        self.pca, self._fit_ids, self._fit_Z = None, None, None
        self.info.pop("predict", None)
        if self.m == 0:
            self.info["note"] = "m = 0: no model loaded, the features are those of the base method"
            return
        ids = train_units["unit_id"].astype(str).tolist()
        self.settings = self.settings_for(config, split, fold, ids)
        self.root = LF.cache_root(config, self.settings)
        E, stats = LF.embed_units(train_units, model_cards, self.settings, self.root)
        self.pca = PCA.fit(E, self.m, bool(self.cfg["whiten"]))
        self._fit_ids = ids
        self._fit_Z = self.pca.transform(E)
        ratio = self.pca.explained_variance_ratio
        self.info.update({
            "fit": stats, "cache_root": str(self.root), "n_fit_units": self.pca.n_fit,
            "explained_variance_ratio": [float(x) for x in ratio], "explained_variance_ratio_sum": float(ratio.sum()),
            **{k: v for k, v in self.settings.items() if k.startswith("adapter")}, **self.pca.notes,
        })

    def features(self, units: pd.DataFrame, model_cards: pd.DataFrame, history_mode: str, state_mode: str) -> tuple[np.ndarray, list[str]]:
        X, names = F.unit_features(units, model_cards, history_mode, state_mode)
        self.info["n_features_tabular"] = len(names)
        if self.m == 0:
            self.info["n_features"] = len(names)
            return X, names
        if self.pca is None or self.settings is None or self.root is None:
            raise RuntimeError("the LLM features are fitted on the training units first")
        ids = units["unit_id"].astype(str).tolist()
        if ids == self._fit_ids:
            Z = self._fit_Z
        else:
            E, stats = LF.embed_units(units, model_cards, self.settings, self.root)
            self.info.setdefault("predict", []).append({k: stats[k] for k in ("rows", "distinct_texts", "cache_hits", "cache_misses",
                                                                                "seconds", "tokens_per_second") if k in stats})
            Z = self.pca.transform(E)
        self.info["n_features"] = len(names) + self.m
        return np.column_stack([X, Z]), names + self.names
