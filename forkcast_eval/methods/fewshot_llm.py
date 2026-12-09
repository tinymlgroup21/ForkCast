"""Method 7: few-shot LLM (spec section 6.7). Prompt builder and parser.

The model itself is not run here. `build_prompts` writes every prompt to
results/prompts/<split>/<method>/<fold>/<unit_id>.txt for review. A model client
can be added behind `fewshot.run_model` once the compute target is decided.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import results_root
from ..history import sparsity_label
from ..loader import STATE_FIELDS, TEXT_SET_NAMES
from ..predictions import EFFECT_TARGETS, make_rows
from .base import Method

K_EXAMPLES = 16
TASK_STATEMENT = (
    "You predict how a program of compression and recovery actions changes the held-out next-token loss "
    "of a language model checkpoint. Effects are in nats per token, positive means worse. "
    "Answer with one JSON object and nothing else."
)
OUTPUT_KEYS = ("d_c4", "d_fwe", "d_wiki26", "d_wikitext", "q10_c4", "q90_c4")
OUTPUT_FORMAT = (
    'Answer with one JSON object with exactly these keys and numeric values: '
    '{"d_c4": float, "d_fwe": float, "d_wiki26": float, "d_wikitext": float, "q10_c4": float, "q90_c4": float}. '
    "q10_c4 and q90_c4 are the 10th and 90th percentiles of your uncertainty about d_c4."
)
TEXT_SET_LABELS = {"c4": "C4", "fwe": "FineWeb-Edu", "wiki26": "Wiki26", "wikitext": "WikiText"}


def action_text(action: dict) -> str:
    op = action.get("op")
    if op == "prune":
        return f"prune {action.get('method')} {sparsity_label(action.get('sparsity'))}"
    if op == "quant":
        return f"quant {action.get('method')} {action.get('bits')} bit"
    kind = action.get("kind")
    parts = [f"train {kind}"]
    if "rank" in action:
        parts.append(f"rank {action['rank']}")
    if "r" in action:
        parts.append(f"r {action['r']}")
    parts.append(f"budget {action.get('budget')}")
    return " ".join(parts)


def program_text(program: list[dict]) -> str:
    return " then ".join(action_text(a) for a in program)


def _sig4(value: float) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "unavailable"
    return f"{value:.4g}"


def _last_action_json(program_json: str) -> str:
    return json.dumps(json.loads(program_json)[-1], sort_keys=True)


def retrieve_examples(score_unit: pd.Series, train_units: pd.DataFrame, k: int = K_EXAMPLES) -> pd.DataFrame:
    """The k training units of section 6.7: tiers, same parent first, stage distance, unit id."""
    pj = score_unit["program_json"]
    last = _last_action_json(pj)
    size = score_unit["size_label"]
    sf = float(score_unit["stage_frac"]) if pd.notna(score_unit["stage_frac"]) else float("nan")
    train_last = train_units["program_json"].map(_last_action_json)
    tier = np.where(train_units["program_json"] == pj, 1,
                    np.where((train_last == last) & (train_units["size_label"] == size), 2,
                             np.where(train_last == last, 3, 4)))
    same_parent = np.where(train_units["parent"] == score_unit["parent"], 0, 1)
    tsf = train_units["stage_frac"].to_numpy(dtype=float)
    dist = np.abs(np.where(np.isfinite(tsf), tsf, 1.0) - (sf if math.isfinite(sf) else 1.0))
    order = pd.DataFrame({"tier": tier, "same_parent": same_parent, "dist": dist, "unit_id": train_units["unit_id"].to_numpy()})
    idx = order.sort_values(["tier", "same_parent", "dist", "unit_id"], kind="mergesort").index[:k]
    return train_units.loc[idx]


def split_prompt(text: str) -> tuple[str, str]:
    """(system message, user message) of a prompt text written by `build_prompt`."""
    first, _, rest = text.partition("\n\n")
    return first[len("System: "):], rest.rstrip("\n")


def build_prompt(score_unit: pd.Series, examples: pd.DataFrame, model_card: dict[str, Any], history_mode: str = "without") -> str:
    lines = [f"System: {TASK_STATEMENT}", ""]
    lines.append("Model card:")
    for key in ("family", "params", "layers", "width", "heads", "kv_heads", "mlp_type", "vocab"):
        lines.append(f"  {key}: {model_card.get(key, 'unavailable')}")
    lines.append("")
    lines.append("Parent checkpoint:")
    lines.append(f"  family: {score_unit['family']}")
    lines.append(f"  size: {score_unit['size_label']}")
    lines.append(f"  stage: {score_unit['stage']}")
    if history_mode == "with":
        lines.append(f"  stage fraction: {_sig4(float(score_unit['stage_frac']) if pd.notna(score_unit['stage_frac']) else float('nan'))}")
        lines.append(f"  tokens seen: {_sig4(float(score_unit['h.tokens_seen']))}")
    for t in TEXT_SET_NAMES:
        lines.append(f"  root NLL on {TEXT_SET_LABELS[t]}: {_sig4(float(score_unit[f'y0_{t}']))}")
    for f in STATE_FIELDS:
        lines.append(f"  {f}: {_sig4(float(score_unit[f's0.{f}']))}")
    lines.append("")
    lines.append(f"Examples ({len(examples)} measured programs on similar checkpoints):")
    for _, ex in examples.iterrows():
        effects = ", ".join(f"on {TEXT_SET_LABELS[t]}: {float(ex[f'd_{t}']):.3f}" for t in TEXT_SET_NAMES)
        effects = effects.replace("on C4:", "effect on C4:", 1)
        lines.append(f"  program: {program_text(json.loads(ex['program_json']))}, {effects}")
    lines.append("")
    lines.append(f"Query program: {program_text(json.loads(score_unit['program_json']))}")
    lines.append("")
    lines.append(OUTPUT_FORMAT)
    return "\n".join(lines) + "\n"


def parse_response(text: str) -> dict[str, float] | None:
    """Strict parse of the model answer. None on any deviation from the format."""
    try:
        obj = json.loads(text.strip())
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(obj, dict) or set(obj) != set(OUTPUT_KEYS):
        return None
    out: dict[str, float] = {}
    for key in OUTPUT_KEYS:
        v = obj[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return None
        out[key] = float(v)
    if out["q10_c4"] > out["q90_c4"]:
        return None
    return out


RETRY_NOTE = "Your previous answer was not a valid JSON object with the six required numeric keys. Answer with the JSON object only."

# One loaded model per process, whichever folds and splits are run (the model is
# the expensive part; a GPU job runs every split in one process).
_MODEL_CACHE: dict[str, Any] = {}


class ModelClient:
    """Batched generation through vLLM (preferred) or transformers.

    Decoding follows section 6.7: temperature 0 and at most 200 new tokens, or
    `samples` draws at temperature 0.7 for the sampling variant. Thinking modes
    of chat models are disabled so the answer is the JSON object.
    """

    def __init__(self, cfg: dict[str, Any], seed: int):
        self.model_id = str(cfg.get("model", "Qwen/Qwen3-8B"))
        self.revision = cfg.get("revision")
        self.backend = str(cfg.get("backend", "vllm"))
        self.max_new_tokens = int(cfg.get("max_new_tokens", 200))
        self.samples = int(cfg.get("samples", 1))
        self.temperature = float(cfg.get("temperature", 0.7 if self.samples > 1 else 0.0))
        self.max_model_len = int(cfg.get("max_model_len", 8192))
        self.batch_size = int(cfg.get("batch_size", 16))
        self.seed = seed
        key = f"{self.backend}:{self.model_id}:{self.revision}"
        if key not in _MODEL_CACHE:
            _MODEL_CACHE[key] = self._load()
        self.engine = _MODEL_CACHE[key]

    def _load(self):
        if self.backend == "vllm":
            from vllm import LLM

            return LLM(model=self.model_id, revision=self.revision, dtype="bfloat16", max_model_len=self.max_model_len,
                       seed=self.seed, gpu_memory_utilization=0.9)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(self.model_id, revision=self.revision, torch_dtype=torch.bfloat16,
                                                     device_map="cuda" if torch.cuda.is_available() else "cpu")
        model.eval()
        return (tok, model)

    def settings(self) -> dict[str, Any]:
        return {"model": self.model_id, "revision": self.revision, "backend": self.backend, "temperature": self.temperature,
                "max_new_tokens": self.max_new_tokens, "samples": self.samples, "max_model_len": self.max_model_len}

    def generate(self, prompts: list[str]) -> list[list[str]]:
        """One list of completions per prompt (length `samples`)."""
        messages = [[{"role": "system", "content": s}, {"role": "user", "content": u}] for s, u in map(split_prompt, prompts)]
        if self.backend == "vllm":
            from vllm import SamplingParams

            params = SamplingParams(temperature=self.temperature, max_tokens=self.max_new_tokens, n=self.samples, seed=self.seed)
            outputs = self.engine.chat(messages, params, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
            return [[o.text for o in out.outputs] for out in outputs]
        import torch

        tok, model = self.engine
        results: list[list[str]] = []
        for start in range(0, len(messages), self.batch_size):
            batch = messages[start:start + self.batch_size]
            texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False) for m in batch]
            enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
            kwargs: dict[str, Any] = {"max_new_tokens": self.max_new_tokens, "pad_token_id": tok.pad_token_id or tok.eos_token_id}
            if self.temperature > 0:
                kwargs.update({"do_sample": True, "temperature": self.temperature, "num_return_sequences": self.samples})
                torch.manual_seed(self.seed)
            else:
                kwargs["do_sample"] = False
            with torch.no_grad():
                gen = model.generate(**enc, **kwargs)
            new = gen[:, enc["input_ids"].shape[1]:]
            decoded = tok.batch_decode(new, skip_special_tokens=True)
            n = self.samples if self.temperature > 0 else 1
            for i in range(len(batch)):
                results.append(decoded[i * n:(i + 1) * n])
        return results


class FewShotLLM(Method):
    name = "fewshot_llm"
    targets = list(EFFECT_TARGETS)
    modes = ["one_shot"]
    compute = "gpu"

    def __init__(self, method_config=None, variant=""):
        super().__init__(method_config, variant)
        self.history_mode = "with" if "with_history" in variant.split(":") else self.method_config.get("history_mode", "without")
        self.k = int(self.method_config.get("k", K_EXAMPLES))
        self.prompt_dir: Path | None = None
        self.split = ""
        self.fold = ""
        self.main_units_only = bool(self.method_config.get("main_units_only", True))
        folds = self.method_config.get("residual_inner_folds")
        self.max_inner_folds = int(folds) if folds is not None else None
        self.client: ModelClient | None = None

    def fit(self, train_units, train_transitions, config, rng) -> None:
        self.train_units = train_units[train_units["avail_d_c4"]].reset_index(drop=True)
        self.seed = int(config["seed"])

    def prompts_for(self, score_units: pd.DataFrame) -> dict[str, str]:
        cards = self.model_cards.set_index("parent") if self.model_cards is not None else None
        out = {}
        for _, unit in score_units.iterrows():
            card = cards.loc[unit["parent"]].to_dict() if cards is not None else {}
            card = {"family": card.get("model_family"), "params": card.get("params_exact"), **{k: card.get(k) for k in ("layers", "width", "heads", "kv_heads", "mlp_type", "vocab")}}
            examples = retrieve_examples(unit, self.train_units, self.k)
            out[unit["unit_id"]] = build_prompt(unit, examples, card, self.history_mode)
        return out

    def _answers(self, prompts: dict[str, str]) -> dict[str, dict[str, float] | None]:
        """Parsed answer per unit, with one retry for parse failures."""
        if self.client is None:
            self.client = ModelClient(self.method_config, self.seed)
        ids = list(prompts)
        completions = self.client.generate([prompts[u] for u in ids])
        parsed: dict[str, dict[str, float] | None] = {}
        for uid, outs in zip(ids, completions):
            parsed[uid] = self._aggregate(outs)
        failed = [u for u in ids if parsed[u] is None]
        if failed:
            retry = self.client.generate([prompts[u] + "\n" + RETRY_NOTE + "\n" for u in failed])
            for uid, outs in zip(failed, retry):
                parsed[uid] = self._aggregate(outs)
        self.notes["parse_failures_first_pass"] = len(failed)
        self.notes["parse_failures_final"] = sum(1 for u in ids if parsed[u] is None)
        return parsed

    @staticmethod
    def _aggregate(outs: list[str]) -> dict[str, float] | None:
        """One completion: its parse. Several (sampling variant): the median of the
        parsed effects and the 10th and 90th percentiles of the d_c4 samples."""
        parsed = [p for p in (parse_response(o) for o in outs) if p is not None]
        if not parsed:
            return None
        if len(parsed) == 1:
            return parsed[0]
        d = {k: float(np.median([p[k] for p in parsed])) for k in ("d_c4", "d_fwe", "d_wiki26", "d_wikitext")}
        c4 = np.array([p["d_c4"] for p in parsed])
        d["q10_c4"], d["q90_c4"] = float(np.percentile(c4, 10)), float(np.percentile(c4, 90))
        return d

    def predict(self, score_units, transitions, mode) -> pd.DataFrame:
        units = score_units[~score_units["tag_cpt"]] if self.main_units_only else score_units
        prompts = self.prompts_for(units)
        if self.prompt_dir is not None:
            self.prompt_dir.mkdir(parents=True, exist_ok=True)
            for uid, text in prompts.items():
                (self.prompt_dir / f"{uid}.txt").write_text(text)
        self.notes["prompts_written"] = len(prompts)
        n = len(score_units)
        nan = np.full(n, np.nan)
        if not self.method_config.get("run_model", False):
            self.notes["model_run"] = False
            return pd.concat([make_rows(score_units, t, mode, nan, nan, nan, self.k) for t in self.targets], ignore_index=True)
        answers = self._answers(prompts)
        self.notes["model_run"] = True
        self.notes["sampling"] = self.client.settings() if self.client else {}
        frames = []
        ids = score_units["unit_id"].tolist()
        for target in self.targets:
            pred = np.array([answers.get(u, None)[target] if answers.get(u) else np.nan for u in ids], dtype=float)
            if target == "d_c4":
                q10 = np.array([answers[u]["q10_c4"] if answers.get(u) else np.nan for u in ids], dtype=float)
                q90 = np.array([answers[u]["q90_c4"] if answers.get(u) else np.nan for u in ids], dtype=float)
            else:
                q10, q90 = self.fallback_interval(target, pred)
            frames.append(make_rows(score_units, target, mode, pred, q10, q90, self.k))
        return pd.concat(frames, ignore_index=True)


def build_prompts(config: dict, split: str, fold: str = "all", variant: str = "") -> dict[str, Any]:
    """Write every prompt of a split and fold for review. Writes no prediction file."""
    from ..predictions import fit_view, predict_view
    from ..splits import read_manifest
    from ..tableio import read_parquet
    from .base import load_method_config, load_model_cards

    data_dir = results_root(config) / "data"
    units = read_parquet(data_dir / "unit_table.parquet")
    transitions = read_parquet(data_dir / "transition_table.parquet")
    manifest, _ = read_manifest(config)
    entry = manifest[split][fold]
    method_config = load_method_config(config, "fewshot_llm")
    method_config.update(config.get("methods", {}).get("fewshot_llm", {}) or {})  # the same overrides as make_method
    method = FewShotLLM(method_config, variant)
    method.model_cards = load_model_cards(config)
    method.fit(fit_view(units, entry["train_units"]), transitions.iloc[:0], config, np.random.default_rng(int(config["seed"])))
    ids = entry["main_units"] if method.main_units_only else entry["score_units"]
    score, _ = predict_view(units, transitions, ids, "one_shot")
    prompts = method.prompts_for(score)
    out_dir = results_root(config) / "prompts" / split / method.full_name.replace(":", "__") / fold
    out_dir.mkdir(parents=True, exist_ok=True)
    for uid, text in prompts.items():
        (out_dir / f"{uid}.txt").write_text(text)
    lengths = [len(t) for t in prompts.values()]
    return {"split": split, "fold": fold, "prompts": len(prompts), "dir": str(out_dir), "mean_chars": float(np.mean(lengths)) if lengths else 0.0,
            "k": method.k, "history_mode": method.history_mode}
