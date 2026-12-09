"""step 2 of wm/tabpfn_baseline.py: fit TabPFN v2 on every exported view. Runs in the TabPFN venv with -I, imports
nothing from the project.

  the tabpfn environment/bin/python -I wm/tabpfn_fit.py DIR [CKPT]
  the tabular environment/bin/python -I wm/tabpfn_fit.py --v3.5 DIR [CKPT35]    # TabPFN-3.5, tabular venv

At most 10,000 training rows per fit; with more, the mean prediction over 4 random subsamples of 10,000 (seed k).
Every feature is numeric (model fields, probe values, the program encoding), so TabPFN is told not to infer categorical
columns: by default a column with fewer than 4 distinct training values is one-hot encoded, and an unseen value at
prediction (410M in the size view, the other families in the family view) becomes all zeros.

TabPFN-3.5 (`main35`, tabpfn 9.2.0 in the tabular environment, env/tabular.lock.txt), on the same exports
(the gbdt-probe features of wm.tabpfn_baseline export), untuned like v2: the package defaults (8 estimators, the
number the checkpoint declares; autocast), mean as the point prediction, the same 19 quantile levels for CRPS (both
from one forward pass, output_type="main"), every feature numeric as above (MIN_UNIQUE_FOR_NUMERICAL_FEATURES = 1).
- Checkpoint selection in 9.2.0: TabPFNRegressor.create_default_for_version(ModelVersion.V3_5) sets model_path to
  ModelSource.get_v3_5.default_filename, "tabpfn-v3.5-20260909.safetensors" (repo Prior-Labs/tabpfn_3_5; from 3.5
  on one multitask checkpoint carries the regression and the classification head), and the version used to load it
  is read from the file name (model_loading.resolve_model_version: "v3.5" in the name, tested before "v3"). We pass
  that file from the local HF cache (SNAP35, revision 06bf2ba), so nothing is downloaded: the download path, and only
  it, runs the browser licence check (browser_auth.ensure_license_accepted). But 9.2.0 resolves symlinks before it
  picks the loader by the file suffix (model_loading.load_model: path.resolve; Checkpoint.is_safetensors), and the
  HF snapshot entry is a symlink to a blob without a suffix, which it then reads as a torch pickle and fails. So CKPT35 is a hard link with the default file name to that same blob (made here if missing; no copy, same
  filesystem), and main35 asserts that it is the same file as SNAP35.
- Rows: the checkpoint's own inference config (safetensors header) declares MAX_NUMBER_OF_SAMPLES = 1,000,000 and
  MAX_NUMBER_OF_FEATURES = 20,000 (v2: 10,000 and 500), and the 9.2.0 README gives the same limit for 3.5. So
  MAX_ROWS35 = 1,000,000: every view is fitted on all its training rows in one fit (v2 views have at most 4,668
  rows, v3 views a few tens of thousands); only above the declared limit would it fall back to the mean over 4
  subsamples, as v2 does above 10,000. ignore_pretraining_limits stays False, so the package checks the limit too.
- Outputs as for v2 ({name}_pred.npy, {name}_q.npy, {name}_fit.json), so use a DIR of its own; {name}_fit.json
  records the model, and a DIR fitted by another model is refused.
"""
import glob
import json
import os
import sys
import time

import numpy as np
import torch
from tabpfn import TabPFNRegressor

MAX_ROWS, SUBSAMPLES = 10000, 4
QUANTILES = [round(0.05 * k, 2) for k in range(1, 20)]  # = wm.metrics.QUANTILES (no project import here)
SNAP35 = ("hf-cache/hub/models--Prior-Labs--tabpfn_3_5/snapshots/"
          "06bf2ba35c80a92a3b9abb436b99cf49e7a0365e/tabpfn-v3.5-20260909.safetensors")
CKPT35 = "hf-cache/tabpfn35/tabpfn-v3.5-20260909.safetensors"  # hard link to SNAP35's blob (see above)
MAX_ROWS35 = 1_000_000  # MAX_NUMBER_OF_SAMPLES of the 3.5 checkpoint (see above)


def main(d, ckpt):
    for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
        name = os.path.basename(f)[:-4]
        z = np.load(f)
        X, y, Xs = z["X_train"], z["y_train"], z["X_score"]
        t0, preds, qs = time.time(), [], []
        draws = [np.arange(len(y))] if len(y) <= MAX_ROWS else \
            [np.random.default_rng(k).choice(len(y), MAX_ROWS, replace=False) for k in range(SUBSAMPLES)]
        for k, idx in enumerate(draws):
            m = TabPFNRegressor(model_path=ckpt, device="cuda", random_state=k, ignore_pretraining_limits=False,
                                inference_config={"MIN_UNIQUE_FOR_NUMERICAL_FEATURES": 1})
            m.fit(X[idx], y[idx])
            preds.append(m.predict(Xs))
            qs.append(np.stack(m.predict(Xs, output_type="quantiles", quantiles=QUANTILES), axis=1))  # CRPS
        np.save(os.path.join(d, f"{name}_pred.npy"), np.mean(preds, axis=0))
        np.save(os.path.join(d, f"{name}_q.npy"), np.sort(np.mean(qs, axis=0), axis=1))
        info = {"train_rows": int(len(y)), "fits": len(draws), "rows_per_fit": int(len(draws[0])), "features": int(X.shape[1]),
                "seconds": round(time.time() - t0, 1), "gpu": torch.cuda.get_device_name(0)}
        json.dump(info, open(os.path.join(d, f"{name}_fit.json"), "w"))
        print(name, info, flush=True)


def main35(d, ckpt=CKPT35, device="cuda"):
    """TabPFN-3.5 on every exported view of d (module docstring). device: "cuda" for the run, "cpu" for a smoke test."""
    import tabpfn
    from tabpfn.constants import ModelVersion
    from tabpfn.model_loading import resolve_model_version
    from tabpfn.preprocessing.datamodel import FeatureModality
    if ckpt == CKPT35 and not os.path.exists(ckpt):
        os.makedirs(os.path.dirname(ckpt), exist_ok=True)
        os.link(os.path.realpath(SNAP35), ckpt)
    assert resolve_model_version(ckpt) == ModelVersion.V3_5 and os.path.samefile(ckpt, SNAP35), ckpt
    model = f"TabPFN-3.5 regressor (tabpfn {tabpfn.__version__}, {os.path.basename(ckpt)}), untuned"
    for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
        name = os.path.basename(f)[:-4]
        fit_f = os.path.join(d, f"{name}_fit.json")
        assert not os.path.exists(fit_f) or json.load(open(fit_f)).get("model") == model, f"{fit_f}: fitted by another model"
        if os.path.exists(fit_f):  # resumable (the out-of-fold exports have 26 x 4 x 6 views): fit_f is written last
            continue
        z = np.load(f)
        X, y, Xs = z["X_train"], z["y_train"], z["X_score"]
        t0, preds, qs = time.time(), [], []
        draws = [np.arange(len(y))] if len(y) <= MAX_ROWS35 else \
            [np.random.default_rng(k).choice(len(y), MAX_ROWS35, replace=False) for k in range(SUBSAMPLES)]
        for k, idx in enumerate(draws):
            m = TabPFNRegressor.create_default_for_version(
                ModelVersion.V3_5, model_path=ckpt, device=device, random_state=k, ignore_pretraining_limits=False,
                inference_config={"MIN_UNIQUE_FOR_NUMERICAL_FEATURES": 1})
            m.fit(X[idx], y[idx])
            out = m.predict(Xs, output_type="main", quantiles=QUANTILES)  # mean and quantiles of one forward pass
            preds.append(out["mean"])
            qs.append(np.stack(out["quantiles"], axis=1))  # CRPS
        np.save(os.path.join(d, f"{name}_pred.npy"), np.mean(preds, axis=0))
        np.save(os.path.join(d, f"{name}_q.npy"), np.sort(np.mean(qs, axis=0), axis=1))
        info = {"model": model, "checkpoint": ckpt, "hf_snapshot": SNAP35, "train_rows": int(len(y)), "fits": len(draws), "rows_per_fit": int(len(draws[0])),
                "features": int(X.shape[1]), "n_estimators": int(m.n_estimators_),
                "declared_max_rows": int(m.inference_config_.MAX_NUMBER_OF_SAMPLES),
                "categorical_columns": len(m.inferred_feature_schema_.indices_for(FeatureModality.CATEGORICAL)),
                "seconds": round(time.time() - t0, 1), "gpu": torch.cuda.get_device_name(0) if device == "cuda" else device}
        json.dump(info, open(fit_f, "w"))
        print(name, info, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--v3.5":
        main35(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else CKPT35)
    else:
        main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "auto")
