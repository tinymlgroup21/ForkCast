"""TabPFN and GBDT with LLM features (TabPFN LLM-features build prompt, section 4).

Every test runs on the synthetic fixture with a stub embedder (a vector expanded
from the SHA256 of the text) and, for TabPFN, a stub regressor (least squares on
the features). No model is loaded. Every test writes into its own copy of the
fixture results folder and its own cache folder."""

from __future__ import annotations

import hashlib
import json
import shutil
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import make_synthetic as S
from conftest import REPO_ROOT
from forkcast_eval import llm_features as LF
from forkcast_eval import predictions as P
from forkcast_eval.methods import forkcast_text as T
from forkcast_eval.methods import tabpfn_llm as LLM
from forkcast_eval.methods import tabpfn_method as TM
from forkcast_eval.methods.base import load_model_cards, make_method, run_method

FIXTURES = REPO_ROOT / "tests" / "fixtures"
GOLDEN_UNIT = S.node_id("fakeia-10m-seed1@step100", ["sgpt50", "lora16", "gptq4"])
SMALL_GRID = [{"num_leaves": 7, "learning_rate": 0.1, "min_child_samples": 5, "lambda_l2": 0},
              {"num_leaves": 15, "learning_rate": 0.1, "min_child_samples": 5, "lambda_l2": 1}]
DIM = 24
M = 4


class StubEmbedder:
    """A deterministic function of the text, with the interface of ModelEmbedder."""

    calls: list[int] = []

    def __init__(self, settings):
        self.model_id = str(settings["model"])
        self.revision = settings.get("revision")
        self.adapter = settings.get("adapter_path")
        self.max_batch_tokens = int(settings.get("max_batch_tokens", 16384))
        self.resolved_revision = "stub-revision"
        self.hidden_size = DIM

    @property
    def adapter_hash(self) -> str:
        return LF.adapter_sha256(self.adapter)

    def device_name(self) -> str:
        return "stub"

    def count_tokens(self, texts):
        return [len(t.split()) for t in texts]

    def embed(self, texts):
        StubEmbedder.calls.append(len(texts))
        out = []
        for t in texts:
            seed = int(hashlib.sha256((t + "|" + str(self.adapter)).encode()).hexdigest()[:15], 16)
            out.append(np.random.default_rng(seed).normal(size=DIM))
        return np.asarray(out, dtype=np.float32)


class StubRegressor:
    """Least squares on the features with NaN as 0, a constant interval."""

    def __init__(self, n_estimators=4, device="cpu", random_state=0, ignore_pretraining_limits=True, model_path=None):
        self.n_estimators = n_estimators

    def fit(self, X, y):
        A = np.column_stack([np.nan_to_num(np.asarray(X, dtype=float)), np.ones(len(X))])
        self.coef = np.linalg.lstsq(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ np.asarray(y, dtype=float), rcond=None)[0]
        return self

    def predict(self, X, output_type="quantiles", quantiles=None):
        A = np.column_stack([np.nan_to_num(np.asarray(X, dtype=float)), np.ones(len(X))])
        p = A @ self.coef
        return [p - 0.05 * self.n_estimators, p, p + 0.05 * self.n_estimators]


@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    monkeypatch.setattr(LF, "ModelEmbedder", StubEmbedder)
    monkeypatch.setattr(TM, "_import_tabpfn", lambda: (types.SimpleNamespace(__version__="stub"), StubRegressor))
    LF._EMBEDDERS.clear()
    LF._CACHES.clear()
    StubEmbedder.calls = []
    yield
    LF._EMBEDDERS.clear()
    LF._CACHES.clear()


def _isolated(pipeline: dict, tmp: Path, m: int = M, **llm) -> dict:
    root = tmp / "results"
    shutil.copytree(pipeline["results_root"], root, ignore=shutil.ignore_patterns("predictions", "models"))
    cfg = dict(pipeline, results_root=str(root))
    llm_cfg = {"m": m, "cache_dir": str(tmp / "cache"), **llm}
    cfg["methods"] = {"gbdt": {"grid": SMALL_GRID, "max_rounds": 200, "early_stopping": 20, "llm": llm_cfg},
                      "tabpfn": {"device": "cpu", "llm": llm_cfg}}
    return cfg


def _manifest(cfg: dict) -> dict:
    return json.load(open(f"{cfg['results_root']}/data/splits.json"))


def _csv(cfg: dict, method: str, split: str = "heldout_seed") -> str:
    return P.prediction_path(cfg, split, method, "all").read_text()


def _meta(cfg: dict, method: str, split: str = "heldout_seed") -> dict:
    return P.read_sidecar(P.sidecar_path(cfg, split, method, "all"))


def _as(text: str, method: str, other: str) -> str:
    """The prediction file of `method` with its method column renamed to `other`."""
    return text.replace(f",{method},", f",{other},")


# -- names ----------------------------------------------------------------------------------

def test_names_build_and_unknown_parts_are_refused(pipeline):
    for name in ("tabpfn:llm", "gbdt:llm", "tabpfn:llm:with_history", "tabpfn:llm:cardonly", "gbdt:llm:reduced:with_history",
                 "tabpfn:llm:adapter", "gbdt:llm:cardonly:adapter"):
        m = make_method(pipeline, name)
        assert m.llm is not None and m.full_name == name, name
        assert m.notes["llm_features"]["decisions"] == LLM.DECISIONS
    m = make_method(pipeline, "tabpfn:llm:cardonly:with_history")
    assert m.llm.spec == LLM.LLMSpec(cardonly=True) and m.history_mode == "with" and m.state_mode == "full"
    assert m.method_config["llm"]["m"] == 16 and m.method_config["llm"]["model"] == "Qwen/Qwen3.5-9B", "the defaults are recorded"
    assert make_method(pipeline, "tabpfn").llm is None and make_method(pipeline, "gbdt:with_history").llm is None
    for name in ("tabpfn:llm:unknown", "gbdt:llm:pca", "tabpfn:cardonly", "gbdt:adapter", "tabpfn:with_history:llm",
                 "tabpfn:llm:with_history:cardonly", "gbdt:llm:adapter:cardonly", "tabpfn:fullstate:llm", "tabpfn:stepwise:llm"):
        with pytest.raises(ValueError):
            make_method(pipeline, name)
    with pytest.raises(ValueError, match="one-step"):
        make_method({**pipeline, "methods": {"gbdt": {"one_step": True}}}, "gbdt:llm")
    with pytest.raises(ValueError, match="llm.m"):
        make_method({**pipeline, "methods": {"gbdt": {"llm": {"m": -1}}}}, "gbdt:llm")


# -- text -------------------------------------------------------------------------------------

def test_unit_text_is_the_oneshot_prompt_without_its_first_and_last_lines(pipeline, unit_table, transition_table):
    golden = (FIXTURES / "golden_forkcast_oneshot_prompt.txt").read_text()
    head, tail = f"System: {T.SYSTEM_ONESHOT}\n\n", "\nChange\n"
    assert golden.startswith(head) and golden.endswith(tail)
    frame, _ = P.predict_view(unit_table, transition_table, [GOLDEN_UNIT], "one_shot")
    cards = load_model_cards(pipeline)
    text = LF.unit_texts(frame, cards)[0]
    assert text == golden[len(head):-len(tail)]
    assert text.endswith(".\n") and "Change" not in text and "System" not in text
    card_only = LF.unit_texts(frame, cards, "cardonly")[0]
    record = (FIXTURES / "golden_forkcast_record.txt").read_text()
    program = (FIXTURES / "golden_forkcast_oneshot_program.txt").read_text()
    assert card_only == record.split("\n\n")[0] + "\n\n" + program
    assert "Quality" not in card_only and "State" not in card_only


# -- firewall ---------------------------------------------------------------------------------

def test_label_columns_change_nothing(pipeline, tmp_path, unit_table, transition_table):
    """NaN in every label column of the score units leaves the embeddings, the
    features and the prediction files unchanged."""
    cfg = _isolated(pipeline, tmp_path)
    manifest = _manifest(cfg)
    score_ids = manifest["heldout_seed"]["all"]["score_units"]
    blanked = unit_table.copy()
    score = blanked["unit_id"].isin(score_ids)
    for col in P.DROPPED_UNIT_COLUMNS:
        if blanked[col].dtype.kind == "f":
            blanked.loc[score, col] = np.nan
    cards = load_model_cards(cfg)
    settings = make_method(cfg, "gbdt:llm").llm.settings_for(cfg, "heldout_seed", "all", [])
    a, _ = P.predict_view(unit_table, transition_table, score_ids, "one_shot")
    b, _ = P.predict_view(blanked, transition_table, score_ids, "one_shot")
    Ea, _ = LF.embed_units(a, cards, settings, tmp_path / "cache")
    Eb, _ = LF.embed_units(b, cards, settings, tmp_path / "cache")
    assert np.array_equal(Ea, Eb)
    for method in ("gbdt:llm", "tabpfn:llm"):
        run_method(cfg, method, "heldout_seed", "all")
        first = _csv(cfg, method)
        run_method(cfg, method, "heldout_seed", "all", units=blanked, transitions=transition_table, manifest=manifest)
        assert _csv(cfg, method) == first, method
    m = make_method(cfg, "gbdt:llm")
    m.model_cards = cards
    train = P.fit_view(unit_table, manifest["heldout_seed"]["all"]["train_units"])
    m.llm.fit(train, cards, cfg, "heldout_seed", "all")
    Xa, names = m.llm.features(a, cards, "without", "full")
    Xb, _ = m.llm.features(b, cards, "without", "full")
    assert np.array_equal(Xa, Xb, equal_nan=True) and names[-M:] == [f"llm.pc{k}" for k in range(1, M + 1)]


# -- PCA --------------------------------------------------------------------------------------

def test_pca_is_fitted_on_the_training_units_only(pipeline, tmp_path, unit_table):
    cfg = _isolated(pipeline, tmp_path)
    manifest = _manifest(cfg)
    entry = manifest["heldout_seed"]["all"]
    run_method(cfg, "gbdt:llm", "heldout_seed", "all")
    full = P.read_predictions(P.prediction_path(cfg, "heldout_seed", "gbdt:llm", "all"))
    info = _meta(cfg, "gbdt:llm")["notes"]["llm_features"]
    fewer = json.loads(json.dumps(manifest))
    kept = sorted(entry["score_units"])[: len(entry["score_units"]) // 2]
    fewer["heldout_seed"]["all"]["score_units"] = kept
    run_method(cfg, "gbdt:llm", "heldout_seed", "all", manifest=fewer)
    half = P.read_predictions(P.prediction_path(cfg, "heldout_seed", "gbdt:llm", "all"))
    info_half = _meta(cfg, "gbdt:llm")["notes"]["llm_features"]
    assert info_half["explained_variance_ratio"] == info["explained_variance_ratio"]
    assert info["n_fit_units"] == len(entry["train_units"]) and info["n_features"] == info["n_features_tabular"] + M
    common = full[full["unit_id"].isin(kept)].reset_index(drop=True)
    pd.testing.assert_frame_equal(common, half.reset_index(drop=True))

    # The transform: whitened components with unit variance on the fit rows, a fixed sign.
    rng = np.random.default_rng(0)
    E = rng.normal(size=(50, 10)) @ rng.normal(size=(10, 10))
    pca = LLM.PCA.fit(E, 3)
    Z = pca.transform(E)
    assert np.allclose(Z.mean(axis=0), 0) and np.allclose(Z.std(axis=0, ddof=1), 1)
    assert np.allclose(LLM.PCA.fit(E[::-1], 3).transform(E), Z), "the row order of the fit does not matter"
    assert np.all(pca.components[np.arange(3), np.argmax(np.abs(pca.components), axis=1)] > 0)
    assert np.all(np.diff(pca.explained_variance_ratio) <= 0) and pca.explained_variance_ratio.sum() < 1
    assert LLM.PCA.fit(E[:3], 5).transform(E).shape == (50, 5), "fewer rows than m: zero columns keep the width"


# -- m = 0 -----------------------------------------------------------------------------------

def test_m_zero_gives_the_base_method_files(pipeline, tmp_path):
    cfg = _isolated(pipeline, tmp_path, m=0)
    for base in ("gbdt", "tabpfn"):
        run_method(cfg, base, "heldout_seed", "all")
        run_method(cfg, f"{base}:llm", "heldout_seed", "all")
        assert _as(_csv(cfg, f"{base}:llm"), f"{base}:llm", base) == _csv(cfg, base), base
        info = _meta(cfg, f"{base}:llm")["notes"]["llm_features"]
        assert info["m"] == 0 and "fit" not in info
    assert StubEmbedder.calls == [] and not (tmp_path / "cache").exists(), "m = 0 loads no model and writes no cache"


# -- cache ------------------------------------------------------------------------------------

def test_second_run_reads_the_cache_and_gives_the_same_bytes(pipeline, tmp_path):
    cfg = _isolated(pipeline, tmp_path)
    run_method(cfg, "tabpfn:llm", "heldout_seed", "all")
    first = _csv(cfg, "tabpfn:llm")
    info = _meta(cfg, "tabpfn:llm")["notes"]["llm_features"]
    assert info["fit"]["cache_misses"] > 0 and StubEmbedder.calls
    LF._EMBEDDERS.clear()
    LF._CACHES.clear()  # read from the files, not from this process
    StubEmbedder.calls = []
    run_method(cfg, "tabpfn:llm", "heldout_seed", "all")
    assert _csv(cfg, "tabpfn:llm") == first
    info = _meta(cfg, "tabpfn:llm")["notes"]["llm_features"]
    assert info["fit"]["cache_misses"] == 0 and all(p["cache_misses"] == 0 for p in info["predict"]) and StubEmbedder.calls == []
    # The other base method reads the same cache.
    run_method(cfg, "gbdt:llm", "heldout_seed", "all")
    assert StubEmbedder.calls == []
    # The cache holds keys and vectors, no label.
    spaces = [d for d in (tmp_path / "cache").iterdir() if d.is_dir()]
    assert len(spaces) == 1
    for shard in spaces[0].glob("shard_*.npz"):
        with np.load(shard) as data:
            assert sorted(data.files) == ["keys", "vectors"] and data["vectors"].dtype == np.float16
    space = json.loads((spaces[0] / "space.json").read_text())
    assert space == {"model": "Qwen/Qwen3.5-9B", "resolved_revision": "stub-revision", "pooling": LF.POOLING,
                     "adapter_sha256": "none", "hidden_size": DIM}


def test_cache_key_and_default_folder(pipeline):
    space = LF.space_of("m", "r", LF.POOLING, "none")
    k = LF.text_key("text", space)
    assert len(k) == 64 and k != LF.text_key("text ", space)
    for changed in (LF.space_of("m2", "r", LF.POOLING, "none"), LF.space_of("m", "r2", LF.POOLING, "none"),
                    LF.space_of("m", "r", "last_token", "none"), LF.space_of("m", "r", LF.POOLING, "abc")):
        assert LF.text_key("text", changed) != k
    v3 = dict(pipeline, results_root="/x/results/v3")
    sa = dict(pipeline, results_root="/x/results/v3_single_action")
    assert LF.cache_root(v3, {}) == LF.cache_root(sa, {}) == Path("/x/results/features/llm_embeddings"), "one cache for both roots"


def test_fill_then_run_has_no_miss(pipeline, tmp_path):
    cfg = _isolated(pipeline, tmp_path, require_cached=True)
    with pytest.raises(RuntimeError, match="require_cached"):
        run_method(cfg, "gbdt:llm", "new_family", "all")
    assert StubEmbedder.calls == [], "a CPU job never loads the model"
    report = LF.fill(cfg, "tabpfn:llm", ["heldout_seed", "new_family"], None)
    entry = _manifest(cfg)
    want = set()
    for s in ("heldout_seed", "new_family"):
        want |= set(entry[s]["all"]["train_units"]) | set(entry[s]["all"]["score_units"])
    assert len(report["groups"]) == 1 and report["groups"][0]["units"] == len(want), "one embedding space for every split"
    StubEmbedder.calls = []
    run_method(cfg, "gbdt:llm", "new_family", "all")
    assert StubEmbedder.calls == []
    small = LF.fill(_isolated(pipeline, tmp_path / "b"), "tabpfn:llm", ["heldout_seed"], 5)
    assert small["groups"][0]["units"] == 5 and small["groups"][0]["cache_misses"] <= 5


# -- the adapter variant (open question 1) ----------------------------------------------------------

def _fake_adapter(cfg: dict, split: str, names: list[str]) -> Path:
    model_dir = Path(cfg["results_root"]) / "models" / "forkcast__effects__oneshot" / split / "all"
    adapter = model_dir / "ep2"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text('{"r": 16}\n')
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    with open(model_dir / "train_examples.jsonl", "w") as f:
        for n in names:
            f.write(json.dumps({"name": n, "prompt": "p", "target": "t"}) + "\n")
    side = P.sidecar_path(cfg, split, "forkcast:effects:oneshot", "all")
    side.parent.mkdir(parents=True, exist_ok=True)
    side.write_text(json.dumps({"split": split, "fold": "all", "config_hash": "h",
                                "selected_hyperparameters": {"adapter": str(adapter), "epoch_kept": 2}}))
    return adapter


def test_adapter_variant_reads_the_split_adapter_and_refuses_a_foreign_one(pipeline, tmp_path):
    cfg = _isolated(pipeline, tmp_path)
    entry = _manifest(cfg)["heldout_seed"]["all"]
    with pytest.raises(RuntimeError, match="sidecar"):
        run_method(cfg, "gbdt:llm:adapter", "heldout_seed", "all")
    adapter = _fake_adapter(cfg, "heldout_seed", sorted(entry["train_units"])[:10])
    run_method(cfg, "gbdt:llm:adapter", "heldout_seed", "all")
    info = _meta(cfg, "gbdt:llm:adapter")["notes"]["llm_features"]
    assert info["adapter_path"] == str(adapter) and info["adapter_epoch_kept"] == 2 and info["adapter_training_units"] == 10
    assert info["fit"]["adapter_sha256"] == LF.adapter_sha256(adapter) != "none"
    run_method(cfg, "gbdt:llm", "heldout_seed", "all")
    assert _csv(cfg, "gbdt:llm") != _as(_csv(cfg, "gbdt:llm:adapter"), "gbdt:llm:adapter", "gbdt:llm"), "another embedding space"
    assert len([d for d in (tmp_path / "cache").iterdir() if d.is_dir()]) == 2
    # An adapter that saw a score unit is refused.
    with open(adapter.parent / "train_examples.jsonl", "a") as f:
        f.write(json.dumps({"name": entry["score_units"][0]}) + "\n")
    with pytest.raises(RuntimeError, match="outside the training side"):
        run_method(cfg, "gbdt:llm:adapter", "heldout_seed", "all")


# -- the m = 0 check on the GPU (scripts/tabpfn_llm/gpu_noise.py) -------------------------------------

def test_gpu_noise_rules(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("gpu_noise", REPO_ROOT / "scripts" / "tabpfn_llm" / "gpu_noise.py")
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    rng = np.random.default_rng(0)
    base = pd.DataFrame({"unit_id": [f"u{i}" for i in range(50)], "target": "d_c4", "mode": "one_shot"})
    pred = rng.uniform(0.5, 3.0, size=50)

    def write(name, noise, n_estimators=8):
        d = tmp_path / name
        d.mkdir()
        f = base.assign(pred=pred + noise, q10=pred - 0.1 + noise, q90=pred + 0.1 + noise)
        f.to_csv(d / "all.csv", index=False)
        (d / "all.meta.json").write_text(json.dumps({"selected_hyperparameters": {"one_shot": {
            "n_estimators": n_estimators, "grid_scores": {"4": 0.05, "8": 0.049}, "n_features": 193}}}))
        return d

    first = write("first", 0.0)
    m0 = write("m0", rng.normal(scale=3e-4, size=50))
    rerun = write("rerun", rng.normal(scale=3e-4, size=50))
    r = G.check(first, m0, rerun)
    assert r["rule1"] and r["rule2"] and r["m0_vs_first"]["same_rows"]
    assert "PASS" in G.render(r) and "FAIL" not in G.render(r)
    assert not G.check(first, write("big", rng.normal(scale=0.05, size=50)))["rule1"], "relative noise above 1e-3 fails rule 1"
    assert not G.check(first, write("flip", 0.0, n_estimators=4))["rule1"], "another n_estimators fails"
    same = G.check(first, m0, write("same", 0.0))
    assert same["rerun_vs_first"]["identical"] == 1.0 and not same["rule2"], "a bit-identical rerun leaves no room for an m = 0 difference"
    assert "rule2" not in G.check(first, m0, tmp_path / "missing"), "without a rerun only rule 1 applies"
