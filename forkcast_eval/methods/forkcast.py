"""The ForkCast method (spec section 6.9, build prompt sections 2 and 3): a
fine-tuned LLM that reads a checkpoint state and one action as text and writes
the change of every predicted field. Rolled out action by action from the root
it predicts the endpoint of a program.

Variants: `forkcast:effects` (the four NLL changes only, the team's stepwise
arm run through this harness), `forkcast:with_history` (the History block in
the record), `forkcast:greedy` (temperature 0, one sample, interval from the
residual percentiles), `forkcast:fullft` (full fine-tuning, not built).

One-shot variants (one-shot build prompt): `forkcast:effects:oneshot` and
`forkcast:oneshot` read the root record and the whole program in one prompt and
write the endpoint change from the root. They differ from `forkcast:effects` and
`forkcast` in that one thing: training examples are units instead of
transitions, and prediction is one prompt per unit instead of a rollout. The
training loop, sampling, parsing, epoch selection and sidecar are shared.

The heavy work goes through a `Backend`: token counts, training (a subprocess
running `forkcast_train`) and sampling (vLLM with the LoRA adapter, or
`transformers` with `peft`). The tests inject a stub backend, so nothing here
imports torch, transformers, peft or vllm at module level.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import results_root
from ..loader import STATE_FIELDS, TASKS, TEXT_SET_NAMES
from ..predictions import ACC_TARGETS, EFFECT_TARGETS, FULL_STATE_TARGETS, NLL_TARGETS, STATE_TARGETS, make_rows, method_dirname
from ..splits import training_targets
from . import forkcast_text as T
from .base import Method, MethodError

log = logging.getLogger(__name__)

DEFAULTS: dict[str, Any] = {
    "model": "Qwen/Qwen3.5-9B",
    "revision": None,
    "backend": "vllm",
    "adaptation": "lora",
    "lora_rank": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.0,
    "dtype": "bfloat16",
    "epochs": 3,
    "lr": 1.0e-4,
    "lr_fullft": 1.0e-5,
    "global_batch": 64,
    "micro_batch": 8,
    "micro_batch_full": 2,
    "warmup_divisor": 30,
    "grad_clip": 1.0,
    "max_len": 4096,
    "samples": 32,
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 0,
    "min_parsed_samples": 3,
    "max_new_tokens_margin": 8,
    "min_rate": 0.99,
    "history_mode": "without",
    "two_step": False,
    "epoch_selection": True,
    "inner_eval_units": 300,
    "residual_inner_folds": 1,
    "smoke": False,
    "smoke_steps": 20,
    "smoke_units": 10,
    "max_model_len": 5120,
    "gpu_memory_utilization": 0.85,
    "dry_run": False,
    "prompt_format": "section2",
    "team_prompt": dict(T.TEAM_PROMPT_DEFAULTS),
    "adapter_path": None,
    "adapter_paths": {},
    "oneshot_quantized_state": "unavailable",
    "keep_adapters": "kept",
}
VARIANTS = ("effects", "with_history", "fullft", "greedy", "oneshot")

# The one-shot decisions of the one-shot build prompt section 0.3, recorded in every
# one-shot sidecar as the stepwise runs record F1 to F14.
ONESHOT_DECISIONS: dict[str, str] = {
    "O1": "method names forkcast:effects:oneshot and forkcast:oneshot. Any other order of the parts is refused",
    "O2": "oneshot combines with effects only. with_history, greedy and fullft with oneshot are refused",
    "O3": "the root state record of the stepwise method (record_from_root)",
    "O4": "a Program block with one numbered step per action, each the stepwise action text",
    "O5": "target: the endpoint change from the root. Accuracies unavailable without downstream labels. "
          "State fields of a quantized endpoint as set by oneshot_quantized_state",
    "O6": "one example per training-side unit with an available d_c4, continued-training units included",
    "O7": "one prompt per score unit. pred is the per-field median, q10 and q90 the 10th and 90th percentiles of the "
          "parsed samples, no quadrature. A field with fewer than min_parsed_samples is unavailable",
    "O8": "one_shot mode only",
    "O9": "the five development splits, then the five single-action views for forkcast:effects:oneshot only",
    "O10": "prompt_format team for forkcast:effects:oneshot, off by default",
    "O11": "max_len and max_model_len as the stepwise methods. An example over max_len is refused",
    "O12": "micro_batch for forkcast:effects:oneshot, micro_batch_full for forkcast:oneshot, global batch 64",
    "O13": "job names hx-rollout-forkcast-os-a-<split> and hx-rollout-forkcast-os-b-<split>",
}


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

@dataclass
class Sample:
    text: str
    tokens: int
    stopped: bool  # ended with a stop token rather than at the cap


class Backend:
    """What the method needs from the model: token counts, a training run and
    sampled completions. A stub implements the same three calls."""

    name = "backend"

    def count_tokens(self, text: str) -> int:
        raise NotImplementedError

    def train(self, spec: dict[str, Any]) -> dict[str, Any]:
        """Run `forkcast_train` on `spec` and return its log (see that module)."""
        raise NotImplementedError

    def complete(self, prompts: list[str], contexts: list[dict[str, Any]], adapter: str | None, n: int, temperature: float,
                 top_p: float, top_k: int, max_tokens: int, seed: int) -> list[list[Sample]]:
        """`n` completions per prompt. `contexts` carries the unit, parent and prefix of
        every prompt for logging and for stubs; the real backends ignore it."""
        raise NotImplementedError

    def device_name(self) -> str:
        return "cpu"

    def settings(self) -> dict[str, Any]:
        return {"backend": self.name}


class DryRunBackend(Backend):
    """No model: counts tokens roughly, trains nothing, samples nothing. Lets the
    examples and prompts of a real split be written and inspected on a laptop."""

    name = "dry_run"

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 3)

    def train(self, spec: dict[str, Any]) -> dict[str, Any]:
        return {"n_examples": spec["n_examples"], "epochs": [], "steps": 0, "dry_run": True}

    def complete(self, prompts, contexts, adapter, n, temperature, top_p, top_k, max_tokens, seed):
        return [[] for _ in prompts]


_ENGINES: dict[str, Any] = {}


class ModelBackend(Backend):
    """vLLM (preferred) or transformers with peft, on the GPU target. One engine
    per process and model id; the LoRA adapter is given per request."""

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.model_id = str(cfg["model"])
        self.revision = cfg.get("revision")
        self.name = str(cfg.get("backend", "vllm"))
        self._tok = None
        self._lora_ids: dict[str, int] = {}
        self._hf_models: dict[str | None, Any] = {}

    @property
    def tokenizer(self):
        if self._tok is None:
            from transformers import AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
        return self._tok

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def stop_ids(self) -> list[int]:
        """code/wm/predictor.py stop_ids(): the tokenizer's end token plus the
        checkpoint's own end tokens from its generation config."""
        from transformers import GenerationConfig

        try:
            g = GenerationConfig.from_pretrained(self.model_id, revision=self.revision).eos_token_id
        except OSError:
            g = None
        g = [] if g is None else [g] if isinstance(g, int) else list(g)
        return sorted({self.tokenizer.eos_token_id, *g})

    def device_name(self) -> str:
        try:
            import torch

            return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        except ImportError:  # pragma: no cover
            return "unknown"

    def resolved_revision(self) -> str | None:
        """The commit hash of the cached snapshot the run reads, so that a run with
        `revision: null` is still pinned in its sidecar."""
        try:
            from huggingface_hub import snapshot_download

            path = snapshot_download(self.model_id, revision=self.revision, local_files_only=True)
            return Path(path).name
        except Exception:  # pragma: no cover - no cache or no hub library
            return None

    def settings(self) -> dict[str, Any]:
        return {"backend": self.name, "model": self.model_id, "revision": self.revision, "resolved_revision": self.resolved_revision(),
                "stop_ids": self.stop_ids(), "max_model_len": int(self.cfg["max_model_len"])}

    def train(self, spec: dict[str, Any]) -> dict[str, Any]:
        out_dir = Path(spec["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        spec_path = out_dir / "train_spec.json"
        with open(spec_path, "w") as f:
            json.dump(spec, f, indent=1)
        cmd = [sys.executable, "-m", "forkcast_eval.methods.forkcast_train", str(spec_path)]
        log.info("training: %s", " ".join(cmd))
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            raise MethodError(f"forkcast training failed with code {proc.returncode}; spec {spec_path}")
        with open(out_dir / "train_log.json") as f:
            return json.load(f)

    # -- sampling ---------------------------------------------------------------------

    def _engine(self):
        key = f"vllm:{self.model_id}:{self.revision}"
        if key not in _ENGINES:
            from vllm import LLM

            _ENGINES[key] = LLM(model=self.model_id, revision=self.revision, dtype="bfloat16", max_model_len=int(self.cfg["max_model_len"]),
                                seed=int(self.cfg.get("seed", 0)), gpu_memory_utilization=float(self.cfg["gpu_memory_utilization"]),
                                enable_lora=True, max_lora_rank=int(self.cfg["lora_rank"]))
        return _ENGINES[key]

    def complete(self, prompts, contexts, adapter, n, temperature, top_p, top_k, max_tokens, seed):
        if self.name == "vllm":
            return self._complete_vllm(prompts, adapter, n, temperature, top_p, top_k, max_tokens, seed)
        return self._complete_hf(prompts, adapter, n, temperature, top_p, top_k, max_tokens, seed)

    def _complete_vllm(self, prompts, adapter, n, temperature, top_p, top_k, max_tokens, seed):
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        params = SamplingParams(n=n, temperature=temperature, top_p=top_p, top_k=(-1 if top_k == 0 else top_k), max_tokens=max_tokens,
                                stop_token_ids=self.stop_ids(), seed=seed, skip_special_tokens=True)
        request = None
        if adapter is not None:
            lora_id = self._lora_ids.setdefault(str(adapter), len(self._lora_ids) + 1)
            request = LoRARequest(f"forkcast-{lora_id}", lora_id, str(adapter))
        outputs = self._engine().generate(prompts, params, lora_request=request, use_tqdm=False)
        return [[Sample(o.text, len(o.token_ids), o.finish_reason == "stop") for o in out.outputs] for out in outputs]

    def _hf_model(self, adapter):
        key = str(adapter) if adapter is not None else None
        if key not in self._hf_models:
            import torch

            from .forkcast_train import load_base

            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = load_base(self.model_id, self.revision, torch.bfloat16, device)
            if adapter is not None:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, str(adapter))
            model.eval()
            self._hf_models = {key: model}  # one model at a time
        return self._hf_models[key]

    def _complete_hf(self, prompts, adapter, n, temperature, top_p, top_k, max_tokens, seed):
        import torch

        tok = self.tokenizer
        tok.padding_side = "left"
        model = self._hf_model(adapter)
        stop = self.stop_ids()
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        bs = max(1, 128 // n)
        out: list[list[Sample]] = []
        for i in range(0, len(prompts), bs):
            chunk = prompts[i:i + bs]
            enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            torch.manual_seed(seed + i)
            kwargs: dict[str, Any] = {"max_new_tokens": max_tokens, "eos_token_id": stop, "pad_token_id": pad, "num_return_sequences": n}
            if temperature > 0:
                kwargs.update({"do_sample": True, "temperature": temperature, "top_p": top_p, "top_k": top_k})
            else:
                kwargs["do_sample"] = False
            with torch.no_grad():
                gen = model.generate(**enc, **kwargs)
            new = gen[:, enc["input_ids"].shape[1]:].tolist()
            for k in range(len(chunk)):
                samples = []
                for g in new[k * n:(k + 1) * n]:
                    kept = T.until_stop(g, stop)
                    samples.append(Sample(tok.decode(kept, skip_special_tokens=True), len(kept), bool(len(kept) < len(g) or (g and g[-1] in stop))))
                out.append(samples)
        return out


# ---------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------

def _state_target(field: str) -> str:
    return f"state.{field}"


class ForkCast(Method):
    name = "forkcast"
    modes = ["one_shot", "rollout", "last_step_measured"]
    compute = "gpu"
    provides_oof = True

    def __init__(self, method_config: dict[str, Any] | None = None, variant: str = ""):
        super().__init__(method_config, variant)
        self.cfg: dict[str, Any] = {**DEFAULTS, **(self.method_config or {})}
        parts = [p for p in variant.split(":") if p]
        unknown = [p for p in parts if p not in VARIANTS]
        if unknown:
            raise MethodError(f"unknown forkcast variant parts {unknown}; known: {', '.join(VARIANTS)}")
        if str(self.cfg["keep_adapters"]) not in ("kept", "all"):
            raise MethodError(f"keep_adapters is kept or all, not {self.cfg['keep_adapters']!r}")
        self.oneshot = "oneshot" in parts
        if self.oneshot:
            self._check_oneshot_name(parts)
            self.modes = ["one_shot"]  # O8: the rollout and last-step rows are never written
            if str(self.cfg["history_mode"]) == "with":
                raise MethodError("the one-shot variants read no History block (O2); set history_mode to without")
            if str(self.cfg["oneshot_quantized_state"]) not in ("unavailable", "measured"):
                raise MethodError(f"oneshot_quantized_state is unavailable or measured, not {self.cfg['oneshot_quantized_state']!r}")
        self.effects_only = "effects" in parts
        self.greedy = "greedy" in parts
        self.history_mode = "with" if "with_history" in parts else str(self.cfg["history_mode"])
        if "fullft" in parts:
            self.cfg["adaptation"] = "full"
            self.cfg["lr"] = self.cfg["lr_fullft"]
        if self.greedy:
            self.cfg["samples"], self.cfg["temperature"] = 1, 0.0
        self.fields: tuple[str, ...] = T.EFFECT_CHANGE_FIELDS if self.effects_only else T.FULL_CHANGE_FIELDS
        # Accuracies in the record. The full method predicts accuracy changes from the
        # root, so its record shows the root accuracies at every step. The effects
        # variant predicts no accuracy and keeps the text its milestone 1 runs used:
        # the source node's own accuracies, unavailable at internal nodes.
        self.acc_from_root = not self.effects_only
        self.acc0: dict[str, dict[str, float]] = {}
        self.targets = list(EFFECT_TARGETS) + ([] if self.effects_only else list(FULL_STATE_TARGETS))
        self.prompt_format = str(self.cfg["prompt_format"])
        self.team_opts: dict[str, Any] = {**T.TEAM_PROMPT_DEFAULTS, **(self.cfg.get("team_prompt") or {})}
        self._team = None  # wm.predictor, imported in fit when the format is the team's
        if self.prompt_format == "team":
            if not self.effects_only:
                raise MethodError("the team's text format holds the NLL effects only; use forkcast:effects with prompt_format team")
            self.fields = T.team_fields(self.team_opts)
            self.targets = [f"d_{f[len('nll_'):]}" for f in self.fields]
        elif self.prompt_format != "section2":
            raise MethodError(f"unknown prompt_format {self.prompt_format!r}; section2 or team")
        self.backend: Backend | None = None  # the tests inject a stub before fit
        self.split = ""
        self.fold = ""
        self.adapter: str | None = None
        self.max_new_tokens = 0
        self.n_train = 0
        self.rates: dict[str, Any] = {"prompts": 0, "prompts_parsed": 0, "samples": 0, "samples_parsed": 0, "samples_stopped": 0,
                                      "unparsed_examples": [], "prompt_tokens": [], "completion_tokens": []}
        self.rollout_trace: list[dict[str, Any]] = []
        self._rollout_cache: dict[tuple[str, ...], dict[str, Any]] = {}

    # -- setup ------------------------------------------------------------------------

    @staticmethod
    def _check_oneshot_name(parts: list[str]) -> None:
        """O1 and O2: `oneshot` combines with `effects` only, and the parts come in the
        canonical order, because the order sets the results folder."""
        others = [p for p in parts if p != "oneshot"]
        bad = sorted(set(others) - {"effects"})
        if bad:
            raise MethodError(f"forkcast one-shot combines with effects only (O2): {', '.join(bad)} with oneshot is not built")
        canonical = "effects:oneshot" if others else "oneshot"
        if ":".join(parts) != canonical:
            raise MethodError(f"write forkcast:{canonical}, not forkcast:{':'.join(parts)} (O1): the order of the parts sets the results folder")

    def _backend(self) -> Backend:
        if self.backend is None:
            self.backend = DryRunBackend() if self.cfg["dry_run"] else ModelBackend({**self.cfg, "seed": self.seed})
        return self.backend

    def _cards(self) -> dict[str, dict[str, Any]]:
        if self.model_cards is None:
            raise MethodError("forkcast needs the model cards; the runner sets them")
        out = {}
        for _, row in self.model_cards.iterrows():
            out[row["parent"]] = {"family": row.get("model_family"), "params": row.get("params_exact"), **{k: row.get(k) for k in T.CARD_FIELDS[2:]}}
        return out

    def _model_dir(self) -> Path:
        return results_root(self.config) / "models" / method_dirname(self.full_name) / (self.split or "split") / (self.fold or "all")

    def _configured_adapter(self) -> str | None:
        """A pretrained adapter for this split, if the config names one."""
        paths = self.cfg.get("adapter_paths") or {}
        return paths.get(self.split) or self.cfg.get("adapter_path")

    # -- text: the build prompt's format or the team's --------------------------------------

    def _prompt(self, record: dict[str, Any], action: dict) -> str:
        if self.prompt_format == "team":
            return T.team_prompt(self._team, record, action, self.team_opts)
        return T.prompt_text(record, action, self.history_mode)

    def _prompt_program(self, record: dict[str, Any], program: list[dict]) -> str:
        """The one-shot prompt: the root record and the whole program."""
        if self.prompt_format == "team":
            return T.team_program_prompt(self._team, record, program, self.team_opts)
        return T.oneshot_prompt_text(record, program)

    def _target(self, changes: dict[str, float]) -> str:
        if self.prompt_format == "team":
            return T.team_target(self._team, changes, self.team_opts)
        return T.change_record(changes, self.fields)

    def _parse(self, text: str) -> dict[str, float | None] | None:
        if self.prompt_format == "team":
            return T.parse_team(self._team, text, self.team_opts, strict=True)
        return T.parse_change(text, self.fields, strict=True)

    # -- training examples -------------------------------------------------------------

    def _usable(self, trans: pd.DataFrame) -> pd.DataFrame:
        """Training transitions whose source is measured: the root or a node with a
        state and an NLL (F4). Quantization is always last, so every source qualifies
        in the real data; the filter guards the rule."""
        ok = (trans["avail_src_state"] | (trans["src_node"] == "root")) & np.isfinite(trans["src.nll_c4"].to_numpy(dtype=float))
        return trans[ok].sort_values("edge_id", kind="mergesort").reset_index(drop=True)

    @staticmethod
    def _acc0_map(units: pd.DataFrame) -> dict[str, dict[str, float]]:
        """Root accuracies per parent from a units frame (`acc0_*` columns)."""
        out: dict[str, dict[str, float]] = {}
        for _, row in units.drop_duplicates("parent").iterrows():
            out[row["parent"]] = {f"acc_{task}": float(row[f"acc0_{task}"]) for task in TASKS}
        return out

    def _changes(self, edge: pd.Series, acc0: dict[str, float]) -> dict[str, float]:
        """The target changes of one transition. NLL and state fields change from the
        source; accuracies change from the last measured accuracies, the root's,
        because internal nodes have none (an unavailable destination accuracy stays
        unavailable)."""
        out: dict[str, float] = {}
        for t in TEXT_SET_NAMES:
            out[f"nll_{t}"] = float(edge[f"dst.nll_{t}"]) - float(edge[f"src.nll_{t}"])
        for task in TASKS:
            out[f"acc_{task}"] = float(edge[f"dst.acc_{task}"]) - acc0[f"acc_{task}"]
        for f in T.PREDICTED_STATE_FIELDS:
            out[f] = float(edge[f"dst.{f}"]) - float(edge[f"src.{f}"])
        return out

    def examples(self, trans: pd.DataFrame, cards: dict[str, dict[str, Any]]) -> list[dict[str, str]]:
        """One transition example per usable training transition (section 1)."""
        out = []
        for _, edge in trans.iterrows():
            prefix = json.loads(edge["prefix_json"])
            acc0 = self.acc0[edge["parent"]]
            record = T.record_from_source(edge, cards[edge["parent"]], prefix[:-1], acc=acc0 if self.acc_from_root else None)
            out.append({"name": str(edge["dst_node"]), "parent": str(edge["parent"]), "prompt": self._prompt(record, prefix[-1]),
                        "target": self._target(self._changes(edge, acc0))})
        return out

    # -- one-shot training examples -------------------------------------------------------

    def _usable_units(self, units: pd.DataFrame) -> pd.DataFrame:
        """O6: training-side units with an available `d_c4`, main and continued-training
        units alike, sorted by id. The team's target format has no word for a missing
        value, so with it every asked effect must be available too."""
        need = ["d_c4"]
        if self.prompt_format == "team":
            need += [f"d_{f[len('nll_'):]}" for f in self.fields]
        ok = np.ones(len(units), dtype=bool)
        for col in dict.fromkeys(need):
            ok &= np.isfinite(units[col].to_numpy(dtype=float))
        return units[ok].sort_values("unit_id", kind="mergesort").reset_index(drop=True)

    def _unit_changes(self, unit: pd.Series) -> dict[str, float]:
        """O5: the endpoint change from the root of one training unit, from the fit-view
        columns only. NLL: `d_<set>`, which is `y_<set> - y0_<set>`. Accuracy:
        `acc_<task> - acc0_<task>`, NaN without downstream labels. State: `sn.<f> - s0.<f>`,
        NaN when the endpoint has no state. A quantized endpoint's state is NaN under
        `oneshot_quantized_state: unavailable` even where it was measured."""
        out: dict[str, float] = {f"nll_{t}": float(unit[f"d_{t}"]) for t in TEXT_SET_NAMES}
        for task in TASKS:
            out[f"acc_{task}"] = float(unit[f"acc_{task}"]) - float(unit[f"acc0_{task}"])
        quantized = any(a.get("op") == "quant" for a in json.loads(unit["program_json"]))
        drop_state = quantized and self.cfg["oneshot_quantized_state"] == "unavailable"
        for f in T.PREDICTED_STATE_FIELDS:
            out[f] = float("nan") if drop_state else float(unit[f"sn.{f}"]) - float(unit[f"s0.{f}"])
        return out

    def unit_examples(self, units: pd.DataFrame, cards: dict[str, dict[str, Any]]) -> list[dict[str, str]]:
        """One unit example per usable training unit (O6): the root record and the whole
        program as the prompt, the endpoint change record as the target."""
        out = []
        for _, unit in units.iterrows():
            program = json.loads(unit["program_json"])
            record = T.record_from_root(unit, cards[unit["parent"]])
            out.append({"name": str(unit["unit_id"]), "parent": str(unit["parent"]), "prompt": self._prompt_program(record, program),
                        "target": self._target(self._unit_changes(unit))})
        return out

    def _check_lengths(self, examples: list[dict[str, str]], backend: Backend) -> dict[str, float]:
        max_len = int(self.cfg["max_len"])
        prompt_tokens, target_tokens = [], []
        for ex in examples:
            p, t = backend.count_tokens(ex["prompt"]), backend.count_tokens(ex["target"]) + 1
            if p + t > max_len:
                raise MethodError(f"training example {ex['name']} is {p + t} tokens, over max_len {max_len} (never cut)")
            prompt_tokens.append(p)
            target_tokens.append(t)
        return {"prompt_tokens_mean": float(np.mean(prompt_tokens)) if prompt_tokens else 0.0, "prompt_tokens_max": int(max(prompt_tokens, default=0)),
                "target_tokens_mean": float(np.mean(target_tokens)) if target_tokens else 0.0, "target_tokens_max": int(max(target_tokens, default=0))}

    def _write_examples(self, examples: list[dict[str, str]], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for ex in examples:
                f.write(json.dumps(ex) + "\n")

    def _train_spec(self, examples_path: Path, out_dir: Path, n_examples: int) -> dict[str, Any]:
        c = self.cfg
        return {"model": c["model"], "revision": c["revision"], "adaptation": c["adaptation"], "lora_rank": int(c["lora_rank"]),
                "lora_alpha": int(c["lora_alpha"]), "lora_dropout": float(c["lora_dropout"]), "dtype": c["dtype"], "epochs": int(c["epochs"]),
                "lr": float(c["lr"]), "global_batch": int(c["global_batch"]),
                "micro_batch": int(c["micro_batch"] if self.effects_only else c["micro_batch_full"]), "warmup_divisor": int(c["warmup_divisor"]),
                "grad_clip": float(c["grad_clip"]), "max_len": int(c["max_len"]), "seed": self.seed,
                "max_steps": int(c["smoke_steps"]) if c["smoke"] else None, "examples_path": str(examples_path), "out_dir": str(out_dir),
                "n_examples": n_examples}

    # -- fit ---------------------------------------------------------------------------

    def fit(self, train_units, train_transitions, config, rng) -> None:
        self.config = config
        self.seed = int(config["seed"])
        if self.prompt_format == "team":
            self._team = T.team_module(config["repo_root"])
        backend = self._backend()
        cards = self._cards()
        if self.cfg["two_step"]:
            raise MethodError("forkcast.two_step is not built (F4 default is off)")
        self.acc0 = self._acc0_map(train_units)
        if self.oneshot:
            trans = None
            usable_units = self._usable_units(train_units)
            examples = self.unit_examples(usable_units, cards)
        else:
            trans = self._usable(train_transitions)
            examples = self.examples(trans, cards)
        if not examples:
            raise MethodError("no usable training unit" if self.oneshot else "no usable training transition")
        lengths = self._check_lengths(examples, backend)
        self.n_train = len(examples)
        self.max_new_tokens = lengths["target_tokens_max"] + int(self.cfg["max_new_tokens_margin"])
        model_dir = self._model_dir()
        self._write_examples(examples, model_dir / "train_examples.jsonl")
        sel: dict[str, Any] = {
            "base_model": self.cfg["model"], "revision": self.cfg["revision"], "adaptation": self.cfg["adaptation"],
            "lora": {"rank": int(self.cfg["lora_rank"]), "alpha": int(self.cfg["lora_alpha"]), "dropout": float(self.cfg["lora_dropout"])},
            "dtype": self.cfg["dtype"], "lr": float(self.cfg["lr"]), "global_batch": int(self.cfg["global_batch"]), "epochs": int(self.cfg["epochs"]),
            "max_len": int(self.cfg["max_len"]), "n_train_examples": self.n_train, "fields": len(self.fields), "history_mode": self.history_mode,
            "smoke": bool(self.cfg["smoke"]), "dry_run": bool(self.cfg["dry_run"]), "prompt_format": self.prompt_format,
            "team_prompt": dict(self.team_opts) if self.prompt_format == "team" else None, **lengths,
            "sampling": {"samples": int(self.cfg["samples"]), "temperature": float(self.cfg["temperature"]), "top_p": float(self.cfg["top_p"]),
                         "top_k": int(self.cfg["top_k"]), "max_new_tokens": self.max_new_tokens, "min_parsed_samples": int(self.cfg["min_parsed_samples"]),
                         **backend.settings()},
            "decisions": "F1 to F14 of the build prompt as confirmed on 28 Nov 2026",
        }
        if self.oneshot:
            sel.update({"oneshot": True, "n_train_units": self.n_train, "n_train_units_skipped": int(len(train_units) - len(usable_units)),
                        "oneshot_quantized_state": str(self.cfg["oneshot_quantized_state"]), "decisions_oneshot": dict(ONESHOT_DECISIONS)})
        if self.cfg["dry_run"]:
            self.selected_hyperparameters = sel
            self.notes["dry_run"] = "examples written, no model trained or run"
            self.compute = "cpu"
            return

        pretrained = self._configured_adapter()
        if pretrained:
            # A pretrained adapter (the team's): no training, no epoch selection, no
            # out-of-fold residuals. Its base model is read from its own config.
            self.adapter = str(pretrained)
            sel.update({"adapter": self.adapter, "adapter_source": "pretrained", "epochs_run": [], "epoch_kept": None})
            adapter_cfg = Path(self.adapter) / "adapter_config.json"
            if adapter_cfg.is_file():
                with open(adapter_cfg) as f:
                    acfg = json.load(f)
                sel["adapter_config"] = {k: acfg.get(k) for k in ("base_model_name_or_path", "r", "lora_alpha", "target_modules", "revision")}
                if acfg.get("base_model_name_or_path") not in (None, self.cfg["model"]):
                    self.notes["adapter_base_model_mismatch"] = f"{acfg.get('base_model_name_or_path')} differs from {self.cfg['model']}"
            self.notes["pretrained_adapter"] = "no training in this run; residual percentiles unavailable"
            self.selected_hyperparameters = sel
            self.compute = f"gpu ({backend.device_name()})"
            return

        # One inner fold (F8, F13): the epoch is chosen on its score units and the
        # same rollouts (one-shot: the same predictions) give the out-of-fold residuals.
        inner = self.inner_folds[0] if (self.inner_folds and self.cfg["epoch_selection"]) else None
        inner_log = None
        if inner is not None:
            if self.oneshot:
                inner_units = usable_units[usable_units["unit_id"].isin(set(inner["train_units"]))].reset_index(drop=True)
                inner_examples = self.unit_examples(inner_units, cards)
            else:
                targets = set(training_targets(train_units, inner["train_units"], inner["score_units"]))
                inner_trans = trans[trans["dst_node"].isin(targets)].reset_index(drop=True)
                inner_examples = self.examples(inner_trans, cards)
            inner_dir = model_dir / "inner"
            self._write_examples(inner_examples, inner_dir / "train_examples.jsonl")
            inner_log = backend.train(self._train_spec(inner_dir / "train_examples.jsonl", inner_dir, len(inner_examples)))
        final_log = backend.train(self._train_spec(model_dir / "train_examples.jsonl", model_dir, self.n_train))
        epochs_run = [e["epoch"] for e in final_log["epochs"]]
        if not epochs_run:
            raise MethodError("training saved no adapter")
        sel["training"] = {k: v for k, v in final_log.items() if k != "epochs"}
        sel["training_loss_per_epoch"] = {str(e["epoch"]): e["loss"] for e in final_log["epochs"]}
        sel["epochs_run"] = epochs_run

        kept = epochs_run[-1]
        if inner is not None and inner_log is not None and inner_log["epochs"]:
            units = self._inner_units(train_units, inner)
            mae: dict[str, float] = {}
            oof_frames: dict[int, pd.DataFrame] = {}
            for e in inner_log["epochs"]:
                rates_before = copy.deepcopy(self.rates)
                result = self._predict_units(units, cards, e["adapter"], record_trace=False)
                frame = self._rows(units, result, "one_shot")
                d = frame[frame["target"] == "d_c4"].set_index("unit_id")
                truth = train_units.set_index("unit_id").loc[d.index, "d_c4"].to_numpy(dtype=float)
                err = np.abs(d["pred"].to_numpy(dtype=float) - truth)
                parents = train_units.set_index("unit_id").loc[d.index, "parent"].to_numpy()
                ok = np.isfinite(err)
                mae[str(e["epoch"])] = float(pd.Series(err[ok]).groupby(parents[ok]).mean().mean()) if ok.any() else float("nan")
                oof_frames[int(e["epoch"])] = frame[frame["target"].isin(EFFECT_TARGETS)][["unit_id", "target", "mode", "pred", "q10", "q90"]]
                self.rates = rates_before  # the score-side rates are reported apart
            finite = {k: v for k, v in mae.items() if math.isfinite(v)}
            kept = int(min(finite, key=finite.get)) if finite else epochs_run[-1]
            kept = kept if kept in epochs_run else epochs_run[-1]
            self.oof = oof_frames.get(kept)
            sel["inner"] = {"n_train_examples": len(inner_examples), "n_eval_units": int(len(units)), "d_c4_mae_per_epoch": mae,
                            "training_loss_per_epoch": {str(e["epoch"]): e["loss"] for e in inner_log["epochs"]}, "steps": inner_log.get("steps")}
        else:
            self.notes["epoch_selection"] = "off: the last epoch is kept and there are no out-of-fold residuals"
        sel["epoch_kept"] = kept
        self.adapter = next(e["adapter"] for e in final_log["epochs"] if e["epoch"] == kept)
        sel["adapter"] = self.adapter
        sel["keep_adapters"] = str(self.cfg["keep_adapters"])
        sel["adapters_removed"] = self._prune_adapters([inner_log, final_log], model_dir)
        self.selected_hyperparameters = sel
        self.compute = f"gpu ({backend.device_name()})"

    def _prune_adapters(self, logs: list[dict[str, Any] | None], model_dir: Path) -> list[str]:
        """Delete the adapters no later step reads, once the epoch is chosen: every
        inner-fold epoch, which served only the epoch selection, and the final epochs
        other than the kept one. Their training loss and inner MAE are in the sidecar.
        Only folders inside this run's model folder are removed. `keep_adapters: all`
        keeps every epoch."""
        if str(self.cfg["keep_adapters"]) == "all":
            return []
        removed = []
        root = model_dir.resolve()
        for log in logs:
            for e in (log or {}).get("epochs", []):
                path = Path(e["adapter"])
                if str(path) == str(self.adapter) or not path.is_dir() or root not in path.resolve().parents:
                    continue
                shutil.rmtree(path)
                removed.append(str(path))
        return removed

    def _inner_units(self, train_units: pd.DataFrame, inner: dict[str, list[str]]) -> pd.DataFrame:
        """The inner score units the epochs are compared on: main units, capped at
        `inner_eval_units` by a seeded permutation of the sorted ids."""
        ids = sorted(set(inner["score_units"]) & set(train_units["unit_id"]))
        sub = train_units[train_units["unit_id"].isin(ids) & ~train_units["tag_cpt"]].sort_values("unit_id", kind="mergesort")
        cap = int(self.cfg["smoke_units"]) if self.cfg["smoke"] else int(self.cfg["inner_eval_units"])
        if cap and len(sub) > cap:
            take = np.sort(np.random.default_rng(self.seed).permutation(len(sub))[:cap])
            sub = sub.iloc[take]
        return sub.reset_index(drop=True)

    # -- sampling and rollout -----------------------------------------------------------

    def _sample(self, prompts: list[str], contexts: list[dict[str, Any]], adapter: str | None) -> list[list[dict[str, float | None]]]:
        """Strictly parsed samples per prompt, with the rate bookkeeping of the team's `rates()`."""
        c = self.cfg
        backend = self._backend()
        completions = backend.complete(prompts, contexts, adapter, int(c["samples"]), float(c["temperature"]), float(c["top_p"]), int(c["top_k"]),
                                       self.max_new_tokens, self.seed)
        parsed_all = []
        for prompt, samples in zip(prompts, completions):
            parsed = []
            for s in samples:
                p = self._parse(s.text)
                self.rates["samples"] += 1
                self.rates["samples_stopped"] += int(s.stopped)
                self.rates["completion_tokens"].append(s.tokens)
                if p is None:
                    if len(self.rates["unparsed_examples"]) < 5:
                        self.rates["unparsed_examples"].append(s.text[:200])
                    continue
                self.rates["samples_parsed"] += 1
                parsed.append(p)
            self.rates["prompts"] += 1
            self.rates["prompts_parsed"] += int(bool(parsed))
            self.rates["prompt_tokens"].append(backend.count_tokens(prompt))
            parsed_all.append(parsed)
        return parsed_all

    def _advance(self, record: dict[str, Any], cum: dict[str, float], root: dict[str, float], action: dict, k: int) -> None:
        """The record after a step: NLL and, for the full method, state fields are the
        root plus the cumulative change; the `effects` variant carries the state
        fields forward; the accuracies stay the root's, the last measured ones
        (internal nodes have none); `sparsity.*` and the compression are rule-filled;
        after a quantization step the state fields are unavailable."""
        record["prefix"] = record["prefix"] + [action]
        for f in T.NLL_FIELDS:
            record["nll"][f] = root[f] + cum[f]
        if not self.acc_from_root:
            for f in T.ACC_FIELDS:
                record["acc"][f] = float("nan")
        if not self.effects_only:
            for f in T.PREDICTED_STATE_FIELDS:
                record["state"][f] = root[f] + cum[f]
        comp = T.compression_of(record["prefix"])
        if comp["pattern"] != "none":
            for f in T.SPARSITY_FIELDS:
                record["state"][f] = comp["sparsity"] if f.endswith(".mean") else 0.0
        if any(a.get("op") == "quant" for a in record["prefix"]):
            # Quantized checkpoints have no state, and a later step does not bring it back.
            for f in STATE_FIELDS:
                record["state"][f] = float("nan")

    def _rollout(self, units: pd.DataFrame, cards: dict[str, dict[str, Any]], adapter: str | None, record_trace: bool) -> dict[str, Any]:
        """Roll the model from the measured root of every unit along its program, all
        units of a step in one batch. Returns per unit the cumulative change and the
        quadrature half width of every field, and the endpoint record."""
        ids = units["unit_id"].tolist()
        programs = {u: json.loads(pj) for u, pj in zip(ids, units["program_json"])}
        paths = {u: json.loads(pj) for u, pj in zip(ids, units["path_json"])}
        parent_of = dict(zip(ids, units["parent"]))
        records: dict[str, dict[str, Any]] = {}
        roots: dict[str, dict[str, float]] = {}
        cum: dict[str, dict[str, float]] = {}
        half_sq: dict[str, dict[str, float]] = {}
        for _, unit in units.iterrows():
            u = unit["unit_id"]
            rec = T.record_from_root(unit, cards[unit["parent"]])
            records[u] = rec
            roots[u] = {**rec["nll"], **rec["acc"], **rec["state"]}
            cum[u] = {f: 0.0 for f in roots[u]}
            half_sq[u] = {f: 0.0 for f in roots[u]}
        longest = max((len(p) for p in programs.values()), default=0)
        for k in range(1, longest + 1):
            active = [u for u in ids if len(programs[u]) >= k]
            prompts = [self._prompt(records[u], programs[u][k - 1]) for u in active]
            contexts = [{"unit_id": u, "parent_id": parent_of[u], "prefix": records[u]["prefix"], "action": programs[u][k - 1], "fields": self.fields,
                         "format": self.prompt_format} for u in active]
            parsed = self._sample(prompts, contexts, adapter)
            for u, samples in zip(active, parsed):
                summary = T.summarize_samples(samples, self.fields, int(self.cfg["min_parsed_samples"]))
                for f, s in summary.items():
                    if f in T.ACC_FIELDS:
                        # An accuracy change is from the root, so the last step's value stands alone.
                        cum[u][f] = s["median"]
                        half_sq[u][f] = ((s["q90"] - s["q10"]) / 2.0) ** 2
                    else:
                        cum[u][f] += s["median"]
                        half_sq[u][f] += ((s["q90"] - s["q10"]) / 2.0) ** 2
                self._advance(records[u], cum[u], roots[u], programs[u][k - 1], k)
                if record_trace:
                    rec = records[u]
                    row = {"unit_id": u, "parent": parent_of[u], "step": k, "node_id": paths[u][k - 1]}
                    row.update({f"nll.{t}": rec["nll"][f"nll_{t}"] for t in TEXT_SET_NAMES})
                    if not self.effects_only:
                        row.update({f"state.{f}": rec["state"][f] for f in STATE_FIELDS})
                        row.update({f"acc.{task}": roots[u][f"acc_{task}"] + cum[u][f"acc_{task}"] for task in TASKS})
                    self.rollout_trace.append(row)
        return {"ids": ids, "cum": cum, "half": {u: {f: math.sqrt(v) for f, v in h.items()} for u, h in half_sq.items()}, "records": records, "roots": roots}

    def _predict_units(self, units: pd.DataFrame, cards: dict[str, dict[str, Any]], adapter: str | None, record_trace: bool) -> dict[str, Any]:
        """The endpoint prediction of every unit: a rollout for the stepwise methods,
        one prompt per unit for the one-shot variants."""
        if self.oneshot:
            return self._predict_oneshot(units, cards, adapter)
        return self._rollout(units, cards, adapter, record_trace)

    def _predict_oneshot(self, units: pd.DataFrame, cards: dict[str, dict[str, Any]], adapter: str | None) -> dict[str, Any]:
        """O7: one prompt per unit, all units in one batch. The median of the parsed
        samples is the endpoint change from the root. The interval runs from the 10th
        to the 90th sample percentile, kept as distances below and above the median,
        with no quadrature. The endpoint record follows the rule of a rollout's last
        step (`_advance`): NLL and state fields are the root plus the change,
        `sparsity.*` and the compression come from the program, and a quantized
        endpoint has no state."""
        ids = units["unit_id"].tolist()
        records: dict[str, dict[str, Any]] = {}
        roots: dict[str, dict[str, float]] = {}
        programs: dict[str, list[dict]] = {}
        prompts, contexts = [], []
        for _, unit in units.iterrows():
            u = unit["unit_id"]
            programs[u] = json.loads(unit["program_json"])
            records[u] = T.record_from_root(unit, cards[unit["parent"]])
            roots[u] = {**records[u]["nll"], **records[u]["acc"], **records[u]["state"]}
            prompts.append(self._prompt_program(records[u], programs[u]))
            contexts.append({"unit_id": u, "parent_id": unit["parent"], "prefix": [], "action": None, "program": programs[u], "oneshot": True,
                             "fields": self.fields, "format": self.prompt_format})
        parsed = self._sample(prompts, contexts, adapter)
        cum: dict[str, dict[str, float]] = {}
        below: dict[str, dict[str, float]] = {}
        above: dict[str, dict[str, float]] = {}
        for u, samples in zip(ids, parsed):
            summary = T.summarize_samples(samples, self.fields, int(self.cfg["min_parsed_samples"]))
            cum[u] = {f: 0.0 for f in roots[u]}
            below[u] = {f: 0.0 for f in roots[u]}
            above[u] = {f: 0.0 for f in roots[u]}
            for f, s in summary.items():
                cum[u][f] = s["median"]
                below[u][f] = s["median"] - s["q10"]
                above[u][f] = s["q90"] - s["median"]
            program = programs[u]
            records[u]["prefix"] = program[:-1]
            self._advance(records[u], cum[u], roots[u], program[-1], len(program))
        return {"ids": ids, "cum": cum, "half": below, "below": below, "above": above, "records": records, "roots": roots}

    def _rows(self, units: pd.DataFrame, result: dict[str, Any], mode: str) -> pd.DataFrame:
        """Prediction rows of a rollout (one_shot and rollout) or of a one-shot
        prediction, for every target. The interval is `pred - below` to `pred + above`:
        the quadrature half width on both sides for a rollout, the distances from the
        median to the sample percentiles for a one-shot prediction."""
        ids = units["unit_id"].tolist()
        n = len(ids)
        below_of = result.get("below", result["half"])
        above_of = result.get("above", result["half"])
        frames = []
        for target in self.targets:
            pred = np.full(n, np.nan)
            below = np.full(n, np.nan)
            above = np.full(n, np.nan)
            for i, u in enumerate(ids):
                cum, lo, hi, rec, root = result["cum"][u], below_of[u], above_of[u], result["records"][u], result["roots"][u]
                if target in EFFECT_TARGETS:
                    f = f"nll_{target[2:]}"
                    pred[i] = cum[f]
                elif target in NLL_TARGETS:
                    f = f"nll_{target[len('nll.'):]}"
                    pred[i] = rec["nll"][f]
                elif target in ACC_TARGETS:
                    f = f"acc_{target[len('acc.'):]}"
                    pred[i] = root[f] + cum[f]
                else:
                    f = target[len("state."):]
                    pred[i] = rec["state"][f]
                    if f in T.SPARSITY_FIELDS:
                        below[i] = above[i] = 0.0
                        continue
                below[i], above[i] = lo[f], hi[f]
            q10, q90 = pred - below, pred + above
            if self.greedy and target in EFFECT_TARGETS:
                q10, q90 = self.fallback_interval(target, pred)
            frames.append(make_rows(units, target, mode, pred, q10, q90, self.n_train))
        return pd.concat(frames, ignore_index=True)

    def _predict_last_step(self, score_units: pd.DataFrame, transitions: pd.DataFrame, cards: dict[str, dict[str, Any]]) -> pd.DataFrame:
        n = len(score_units)
        trans = transitions.set_index("dst_node")
        ok = score_units["unit_id"].isin(trans.index).to_numpy()
        preds = {t: np.full(n, np.nan) for t in self.targets}
        halves = {t: np.full(n, np.nan) for t in self.targets}
        if ok.any():
            sub = trans.loc[score_units.loc[ok, "unit_id"]].reset_index()
            rows = np.flatnonzero(ok)
            acc0 = self._acc0_map(score_units)
            prompts, contexts, sources, actions = [], [], [], []
            for _, edge in sub.iterrows():
                prefix = json.loads(edge["prefix_json"])
                rec = T.record_from_source(edge, cards[edge["parent"]], prefix[:-1], acc=acc0[edge["parent"]] if self.acc_from_root else None)
                prompts.append(self._prompt(rec, prefix[-1]))
                contexts.append({"unit_id": edge["dst_node"], "parent_id": edge["parent"], "prefix": prefix[:-1], "action": prefix[-1], "fields": self.fields,
                                 "format": self.prompt_format})
                sources.append(rec)
                actions.append(prefix[-1])
            parsed = self._sample(prompts, contexts, self.adapter)
            for i, (edge_i, samples, rec, action) in enumerate(zip(rows, parsed, sources, actions)):
                summary = T.summarize_samples(samples, self.fields, int(self.cfg["min_parsed_samples"]))
                y0 = {t: float(sub.iloc[i][f"y0_{t}"]) for t in TEXT_SET_NAMES}
                cum = {f: s["median"] for f, s in summary.items()}
                half = {f: (s["q90"] - s["q10"]) / 2.0 for f, s in summary.items()}
                quantized = action.get("op") == "quant"
                for target in self.targets:
                    if target in EFFECT_TARGETS:
                        t = target[2:]
                        preds[target][edge_i] = (rec["nll"][f"nll_{t}"] - y0[t]) + cum[f"nll_{t}"]
                        halves[target][edge_i] = half[f"nll_{t}"]
                    elif target in NLL_TARGETS:
                        f = f"nll_{target[len('nll.'):]}"
                        preds[target][edge_i], halves[target][edge_i] = rec["nll"][f] + cum[f], half[f]
                    elif target in ACC_TARGETS:
                        f = f"acc_{target[len('acc.'):]}"
                        preds[target][edge_i], halves[target][edge_i] = rec["acc"][f] + cum[f], half[f]
                    else:
                        f = target[len("state."):]
                        if quantized:
                            continue
                        if f in T.SPARSITY_FIELDS:
                            comp = T.compression_of(rec["prefix"] + [action])
                            preds[target][edge_i] = (comp["sparsity"] if f.endswith(".mean") else 0.0) if comp["pattern"] != "none" else rec["state"][f]
                            halves[target][edge_i] = 0.0
                        else:
                            preds[target][edge_i], halves[target][edge_i] = rec["state"][f] + cum[f], half[f]
        frames = []
        for target in self.targets:
            pred, half = preds[target], halves[target]
            q10, q90 = pred - half, pred + half
            if self.greedy and target in EFFECT_TARGETS:
                q10, q90 = self.fallback_interval(target, pred)
            frames.append(make_rows(score_units, target, "last_step_measured", pred, q10, q90, self.n_train))
        return pd.concat(frames, ignore_index=True)

    # -- predict -------------------------------------------------------------------------

    def _score_subset(self, score_units: pd.DataFrame) -> pd.DataFrame:
        """In smoke mode the first `smoke_units` main units by id; otherwise every score unit."""
        if not self.cfg["smoke"]:
            return score_units
        main = score_units[~score_units["tag_cpt"]].sort_values("unit_id", kind="mergesort")
        return main.head(int(self.cfg["smoke_units"])).reset_index(drop=True)

    def predict(self, score_units, transitions, mode) -> pd.DataFrame:
        if self.cfg["dry_run"]:
            self.notes["model_run"] = False
            nan = np.full(len(score_units), np.nan)
            return pd.concat([make_rows(score_units, t, mode, nan, nan, nan, self.n_train) for t in self.targets], ignore_index=True)
        cards = self._cards()
        units = self._score_subset(score_units)
        if self.oneshot:
            if mode != "one_shot":
                raise MethodError(f"the forkcast one-shot variants write one_shot rows only (O8), not {mode}")
            frame = self._rows(units, self._predict_oneshot(units, cards, self.adapter), mode)
        elif mode in ("one_shot", "rollout"):
            key = tuple(units["unit_id"])
            if key not in self._rollout_cache:
                self._rollout_cache = {key: self._rollout(units, cards, self.adapter, record_trace=True)}
            frame = self._rows(units, self._rollout_cache[key], mode)
        else:
            frame = self._predict_last_step(units, transitions, cards)
        self._record_rates()
        return frame

    def _record_rates(self) -> None:
        r = self.rates
        if r["samples"] == 0:
            return
        rates = {"parse_units": r["prompts_parsed"] / max(1, r["prompts"]), "parse_samples": r["samples_parsed"] / r["samples"],
                 "eos_samples": r["samples_stopped"] / r["samples"], "prompts": r["prompts"], "samples": r["samples"],
                 "unparsed_examples": list(r["unparsed_examples"]),
                 "prompt_tokens_mean": float(np.mean(r["prompt_tokens"])) if r["prompt_tokens"] else float("nan"),
                 "completion_tokens_mean": float(np.mean(r["completion_tokens"])) if r["completion_tokens"] else float("nan")}
        gate = min(rates["parse_units"], rates["parse_samples"], rates["eos_samples"]) >= float(self.cfg["min_rate"])
        rates["gate_min_rate"] = float(self.cfg["min_rate"])
        rates["gate_passed"] = bool(gate)
        self.selected_hyperparameters["rates"] = rates
        self.notes["parse_gate"] = "passed" if gate else "failed"
        if not gate:
            log.warning("forkcast parse or stop rate below %.2f: %s", float(self.cfg["min_rate"]), {k: rates[k] for k in ("parse_units", "parse_samples", "eos_samples")})
