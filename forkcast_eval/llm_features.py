"""Embeddings of the unit text by the ForkCast base model (TabPFN LLM-features build
prompt, sections 2 and 3, decisions L2, L3, L6 and L7).

The unit text is the root state record and the Program block of the one-shot
ForkCast prompt, without the system sentence and without the `Change` line (L2).
The `cardonly` text keeps the Model card block and the Program block only (L5).
The texts are built from the identity, root and program columns that
`predictions.predict_view` keeps, so no label column is ever read (L7).

The embedding of a text is the mean over its tokens of the last hidden state of
the model, the output of the final norm, in float32 and stored as float16 (L3).
The model is loaded once per process, in bf16, with no adapter by default. The
adapter variant loads one LoRA adapter on top of it.

The cache is content-addressed (L6). A key is the SHA256 of the text, the model
id, the resolved revision, the pooling and the adapter hash. The keys of one
embedding space (the same model, revision, pooling and adapter) live in one
folder under the cache root, in shard files of `keys` and `vectors`. A process
only adds new shards, written atomically, so parallel jobs never write the same
file. The cache holds no label.

`torch`, `transformers` and `peft` are imported only when a model is loaded, so
the module imports anywhere. The tests replace `ModelEmbedder` with a stub.

Command line (from the repository root):

    python -m forkcast_eval.llm_features fill --config CFG --method tabpfn:llm --split all [--limit N]

fills the cache for the training and score units of the named splits and prints
the throughput.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import results_root
from .methods import forkcast_text as T

log = logging.getLogger(__name__)

POOLING = "mean_last_hidden_state"
TEXT_VARIANTS = ("full", "cardonly")
SHARD_PREFIX = "shard_"


# ---------------------------------------------------------------------------
# The unit text (L2)
# ---------------------------------------------------------------------------

def card_dicts(model_cards: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Model card per parent in the fields of the state record. The same mapping
    as `ForkCast._cards`, so the text equals the one-shot ForkCast text."""
    out: dict[str, dict[str, Any]] = {}
    for _, row in model_cards.iterrows():
        out[row["parent"]] = {"family": row.get("model_family"), "params": row.get("params_exact"),
                              **{k: row.get(k) for k in T.CARD_FIELDS[2:]}}
    return out


def card_block(card: dict[str, Any]) -> str:
    """The Model card block of the state record."""
    return "\n".join(["Model card"] + [f"{k}: {T.card_value(card.get(k))}" for k in T.CARD_FIELDS]) + "\n"


def unit_text(unit: pd.Series, card: dict[str, Any], text: str = "full") -> str:
    """The text of one unit: the one-shot ForkCast prompt without its first and its
    last line (L2), or the Model card and Program blocks (`cardonly`, L5)."""
    program = json.loads(unit["program_json"])
    if text == "cardonly":
        return card_block(card) + "\n" + T.program_text(program)
    if text != "full":
        raise ValueError(f"unknown text variant {text!r}; known: {', '.join(TEXT_VARIANTS)}")
    return T.state_record(T.record_from_root(unit, card), "without") + "\n" + T.program_text(program)


def unit_texts(units: pd.DataFrame, model_cards: pd.DataFrame, text: str = "full") -> list[str]:
    cards = card_dicts(model_cards)
    missing = sorted(set(units["parent"]) - set(cards))
    if missing:
        raise KeyError(f"no model card for parents {missing[:3]}")
    return [unit_text(unit, cards[unit["parent"]], text) for _, unit in units.iterrows()]


# ---------------------------------------------------------------------------
# Hashes
# ---------------------------------------------------------------------------

def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def adapter_sha256(path: str | Path | None) -> str:
    """SHA256 of an adapter's weights and config, or `none` without an adapter."""
    if path is None:
        return "none"
    p = Path(path)
    h = hashlib.sha256()
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        f = p / name
        if not f.is_file():
            raise FileNotFoundError(f"adapter file {f} is missing")
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def space_of(model_id: str, resolved_revision: str, pooling: str, adapter_hash: str) -> dict[str, str]:
    return {"model": str(model_id), "resolved_revision": str(resolved_revision), "pooling": str(pooling), "adapter_sha256": str(adapter_hash)}


def text_key(text: str, space: dict[str, str]) -> str:
    """L6: SHA256 of (text, model id, resolved revision, pooling, adapter)."""
    return _sha256(json.dumps({"text": text, **space}, sort_keys=True, ensure_ascii=False).encode("utf-8"))


# ---------------------------------------------------------------------------
# The cache
# ---------------------------------------------------------------------------

class EmbeddingCache:
    """Content-addressed embeddings of one embedding space."""

    def __init__(self, root: str | Path, space: dict[str, str]):
        self.space = dict(space)
        self.space_id = _sha256(json.dumps(self.space, sort_keys=True).encode("utf-8"))[:16]
        self.dir = Path(root) / self.space_id
        self._store: dict[str, np.ndarray] | None = None

    def _load(self) -> dict[str, np.ndarray]:
        if self._store is None:
            store: dict[str, np.ndarray] = {}
            # Shards in name order and the first occurrence of a key wins, so the
            # value read for a key does not depend on the order the shards were written.
            for shard in sorted(self.dir.glob(f"{SHARD_PREFIX}*.npz")):
                with np.load(shard, allow_pickle=False) as data:
                    for k, v in zip(data["keys"].tolist(), data["vectors"]):
                        store.setdefault(str(k), np.asarray(v, dtype=np.float16))
            self._store = store
        return self._store

    def __contains__(self, key: str) -> bool:
        return key in self._load()

    def __len__(self) -> int:
        return len(self._load())

    def get(self, key: str) -> np.ndarray:
        return self._load()[key]

    def put(self, keys: list[str], vectors: np.ndarray, provenance: dict[str, Any]) -> Path | None:
        """Write one new shard with the keys not yet stored. Returns its path."""
        store = self._load()
        vectors = np.asarray(vectors, dtype=np.float16)
        new = [(k, v) for k, v in zip(keys, vectors) if k not in store]
        if not new:
            return None
        self.dir.mkdir(parents=True, exist_ok=True)
        space_file = self.dir / "space.json"
        if not space_file.is_file():
            tmp = space_file.with_suffix(f".tmp{os.getpid()}")
            tmp.write_text(json.dumps({**self.space, "hidden_size": int(vectors.shape[1])}, indent=1, sort_keys=True) + "\n")
            os.replace(tmp, space_file)
        ks = sorted(k for k, _ in new)
        order = {k: i for i, (k, _) in enumerate(new)}
        arr = np.stack([new[order[k]][1] for k in ks]).astype(np.float16)
        name = f"{SHARD_PREFIX}{_sha256(''.join(ks).encode('ascii'))[:16]}"
        path = self.dir / f"{name}.npz"
        tmp = self.dir / f".{name}.tmp{os.getpid()}.npz"
        np.savez(tmp, keys=np.array(ks), vectors=arr)
        os.replace(tmp, path)
        meta = {**provenance, "n": len(ks), "hidden_size": int(arr.shape[1]), "dtype": "float16"}
        (self.dir / f"{name}.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
        for k, v in zip(ks, arr):
            store[k] = v
        return path


def cache_root(config: dict, settings: dict[str, Any]) -> Path:
    """`settings.cache_dir` (relative paths from the repository root), else
    `features/llm_embeddings/` next to the results root, which is
    `results/features/llm_embeddings/` for both `results/v3` and
    `results/v3_single_action` (L6)."""
    d = settings.get("cache_dir")
    if d:
        p = Path(d)
        return p if p.is_absolute() else Path(config.get("repo_root") or ".") / p
    return results_root(config).parent / "features" / "llm_embeddings"


# ---------------------------------------------------------------------------
# The model (L3)
# ---------------------------------------------------------------------------

def _backbone(model):
    """The decoder without the language-model head: `model.model` of a causal LM,
    and of a peft model the same module of its base model (LoRA layers inside)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner = getattr(base, "model", None)
    return inner if inner is not None else base


class ModelEmbedder:
    """The base model (and optionally one LoRA adapter) on the GPU. Texts are
    sorted by length and batched up to `max_batch_tokens` tokens with right
    padding, so the valid tokens of a causal model never read a pad token."""

    def __init__(self, settings: dict[str, Any]):
        self.model_id = str(settings["model"])
        self.revision = settings.get("revision")
        self.dtype_name = str(settings.get("dtype", "bfloat16"))
        self.adapter = settings.get("adapter_path")
        self.max_batch_tokens = int(settings.get("max_batch_tokens", 16384))
        self._tok = None
        self._model = None
        self._resolved: str | None = None
        self.hidden_size: int | None = None

    @property
    def tokenizer(self):
        if self._tok is None:
            from transformers import AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
        return self._tok

    @property
    def resolved_revision(self) -> str:
        """The commit of the cached snapshot. Refuses an unresolved revision, since the
        cache key must pin the weights (L6)."""
        if self._resolved is None:
            from huggingface_hub import snapshot_download

            try:
                path = snapshot_download(self.model_id, revision=self.revision, local_files_only=True)
            except Exception as exc:  # pragma: no cover - depends on the cache
                raise RuntimeError(f"{self.model_id} is not in the local Hugging Face cache; the embedding cache needs the "
                                   "resolved revision") from exc
            self._resolved = Path(path).name
        return self._resolved

    @property
    def adapter_hash(self) -> str:
        return adapter_sha256(self.adapter)

    def device_name(self) -> str:
        try:
            import torch

            return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        except ImportError:  # pragma: no cover
            return "unknown"

    def count_tokens(self, texts: list[str]) -> list[int]:
        return [len(ids) for ids in self.tokenizer(texts, add_special_tokens=False)["input_ids"]]

    def load(self) -> None:
        """Load the weights now, so that the throughput excludes the load time."""
        self._load()

    def _load(self):
        if self._model is None:
            import torch

            from .methods.forkcast_train import load_base

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[self.dtype_name]
            model = load_base(self.model_id, self.revision, dtype, device)
            if self.adapter is not None:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, str(self.adapter))
            model.eval()
            self._model = model
            self._device = device
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        import torch

        model = self._load()
        backbone = _backbone(model)
        tok = self.tokenizer
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        ids = tok(texts, add_special_tokens=False)["input_ids"]
        order = sorted(range(len(ids)), key=lambda i: (len(ids[i]), i))
        out: list[np.ndarray | None] = [None] * len(ids)
        b0 = 0
        with torch.inference_mode():
            while b0 < len(order):
                # Sorted by length: the batch grows while the padded size stays in budget.
                b1 = b0 + 1
                while b1 < len(order) and len(ids[order[b1]]) * (b1 - b0 + 1) <= self.max_batch_tokens:
                    b1 += 1
                batch = order[b0:b1]
                L = max(len(ids[i]) for i in batch)
                x = torch.tensor([ids[i] + [pad] * (L - len(ids[i])) for i in batch], device=self._device)
                lengths = torch.tensor([len(ids[i]) for i in batch], device=self._device)
                att = (torch.arange(L, device=self._device)[None, :] < lengths[:, None]).long()
                h = backbone(input_ids=x, attention_mask=att, use_cache=False).last_hidden_state.float()
                mask = att.unsqueeze(-1).float()
                mean = (h * mask).sum(dim=1) / lengths[:, None].float()
                for j, i in enumerate(batch):
                    out[i] = mean[j].cpu().numpy()
                b0 = b1
        arr = np.stack(out).astype(np.float32)
        self.hidden_size = int(arr.shape[1])
        return arr


# One embedder per process and settings: the model loads once (section 2). Only the
# last one is kept, so a process never holds two 9B models.
_EMBEDDERS: dict[str, Any] = {}
_CACHES: dict[tuple[str, str], EmbeddingCache] = {}


def _embedder_key(settings: dict[str, Any]) -> str:
    return json.dumps({k: settings.get(k) for k in ("model", "revision", "dtype", "adapter_path", "max_batch_tokens")}, sort_keys=True, default=str)


def get_embedder(settings: dict[str, Any]):
    key = _embedder_key(settings)
    if key not in _EMBEDDERS:
        _EMBEDDERS.clear()
        _EMBEDDERS[key] = ModelEmbedder(settings)
    return _EMBEDDERS[key]


def get_cache(root: Path, space: dict[str, str]) -> EmbeddingCache:
    key = (str(root), json.dumps(space, sort_keys=True))
    if key not in _CACHES:
        _CACHES[key] = EmbeddingCache(root, space)
    return _CACHES[key]


def embed_units(units: pd.DataFrame, model_cards: pd.DataFrame, settings: dict[str, Any], root: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """One embedding per row of `units` (float64), reading and filling the cache.
    Hits and misses count distinct texts."""
    t0 = time.time()
    texts = unit_texts(units, model_cards, str(settings.get("text", "full")))
    emb = get_embedder(settings)
    space = space_of(emb.model_id, emb.resolved_revision, POOLING, emb.adapter_hash)
    cache = get_cache(root, space)
    keys = [text_key(t, space) for t in texts]
    first: dict[str, int] = {}
    for i, k in enumerate(keys):
        first.setdefault(k, i)
    missing = [k for k in first if k not in cache]
    stats: dict[str, Any] = {"rows": int(len(units)), "distinct_texts": len(first), "cache_hits": len(first) - len(missing),
                             "cache_misses": len(missing), "space_id": cache.space_id, **space}
    if missing and settings.get("require_cached"):
        raise RuntimeError(f"{len(missing)} of {len(first)} texts are not in the cache {cache.dir} and require_cached is set; "
                           "fill the cache on a GPU node first")
    if missing:
        miss_texts = [texts[first[k]] for k in missing]
        t1 = time.time()
        if hasattr(emb, "load"):
            emb.load()
        load_seconds = time.time() - t1
        t1 = time.time()
        vectors = emb.embed(miss_texts)
        seconds = time.time() - t1
        tokens = int(sum(emb.count_tokens(miss_texts)))
        stats.update({"tokens_embedded": tokens, "load_seconds": round(load_seconds, 3), "embed_seconds": round(seconds, 3),
                      "tokens_per_second": round(tokens / seconds, 1) if seconds > 0 else None,
                      "texts_per_second": round(len(missing) / seconds, 3) if seconds > 0 else None,
                      "device": emb.device_name(), "max_batch_tokens": getattr(emb, "max_batch_tokens", None)})
        cache.put(missing, vectors, {**space, "tokens": tokens, "seconds": round(seconds, 3), "device": emb.device_name(),
                                     "job": os.environ.get("SLURM_JOB_ID"), "created_unix": int(time.time())})
    E = np.stack([cache.get(k) for k in keys]).astype(np.float64)
    stats["hidden_size"] = int(E.shape[1])
    stats["seconds"] = round(time.time() - t0, 3)
    return E, stats


# ---------------------------------------------------------------------------
# Cache fill (run order, steps 2 and 3)
# ---------------------------------------------------------------------------

def fill(config: dict, method_name: str, splits: list[str] | None, limit: int | None = None) -> dict[str, Any]:
    """Fill the cache for the training and score units of the splits, through the
    frames of `predict_view` (identity, root and program columns only). The units
    are those the method will receive, with the settings it will use."""
    from .methods.base import load_model_cards, make_method
    from .predictions import predict_view
    from .splits import read_manifest
    from .tableio import read_parquet

    data_dir = results_root(config) / "data"
    units = read_parquet(data_dir / "unit_table.parquet")
    transitions = read_parquet(data_dir / "transition_table.parquet")
    cards = load_model_cards(config)
    manifest, _ = read_manifest(config)
    names = sorted(manifest) if not splits or splits == ["all"] else splits
    groups: dict[str, dict[str, Any]] = {}
    for split in names:
        for fold, entry in sorted(manifest[split].items()):
            method = make_method(config, method_name)
            llm = getattr(method, "llm", None)
            if llm is None:
                raise ValueError(f"{method_name} has no LLM features")
            # The fill computes what is missing, whatever `require_cached` says.
            settings = dict(llm.settings_for(config, split, fold, entry["train_units"]), require_cached=False)
            ids = sorted(set(entry["train_units"]) | set(entry["score_units"]))
            g = groups.setdefault(_embedder_key(settings) + str(settings.get("text")), {"settings": settings, "ids": set(), "splits": []})
            g["ids"] |= set(ids)
            g["splits"].append(f"{split}/{fold}")
    report: dict[str, Any] = {"method": method_name, "results_root": str(results_root(config)), "groups": []}
    for g in groups.values():
        ids = sorted(g["ids"])
        if limit is not None:
            ids = ids[: int(limit)]
        frame, _ = predict_view(units, transitions, ids, "one_shot")
        root = cache_root(config, g["settings"])
        _E, stats = embed_units(frame, cards, g["settings"], root)
        report["groups"].append({"splits": g["splits"], "units": len(ids), "cache_root": str(root), "text": g["settings"].get("text"),
                                 "adapter_path": g["settings"].get("adapter_path"), **stats})
        log.info("filled %s: %s", g["splits"], json.dumps(stats))
    return report


def main(argv: list[str] | None = None) -> int:
    from .config import load_config

    p = argparse.ArgumentParser(prog="python -m forkcast_eval.llm_features")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fill", help="fill the embedding cache for the units of the splits")
    f.add_argument("--config", required=True)
    f.add_argument("--method", default="tabpfn:llm")
    f.add_argument("--split", default="all", help="comma-separated split names, or all")
    f.add_argument("--limit", type=int, default=None, help="only the first N unit ids of each group (smoke run)")
    f.add_argument("--report", default=None, help="write the report as JSON to this path")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    report = fill(config, args.method, args.split.split(","), args.limit)
    text = json.dumps(report, indent=1, sort_keys=True, default=str)
    print(text)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
