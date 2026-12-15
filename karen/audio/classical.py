"""Classical speech-emotion models on utterance-level acoustic statistics.

Selection uses validation macro F1 only. Scaling is fitted on training speakers only. The test split and RAVDESS
are never read here.
"""

import itertools
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from karen import __version__
from karen.audio import features
from karen.audio.evaluate import metrics

MODELS = ("dummy", "logreg", "svm", "rf")
DEFAULT_GRID = {
    "dummy": [{}],
    "logreg": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)],
    "svm": [{"C": c, "gamma": g} for c, g in itertools.product((1.0, 10.0, 100.0), ("scale", 0.003))],
    "rf": [{"n_estimators": 300, "max_depth": d, "min_samples_leaf": m} for d, m in itertools.product((None, 20), (1, 3))],
}


def build(name: str, params: dict, seed: int = 0):
    if name == "dummy":
        clf = DummyClassifier(strategy="prior")
    elif name == "logreg":
        clf = LogisticRegression(max_iter=2000, random_state=seed, **params)
    elif name == "svm":
        clf = CalibratedClassifierCV(SVC(kernel="rbf", random_state=seed, **params), method="sigmoid", cv=5, ensemble=False)
    elif name == "rf":
        clf = RandomForestClassifier(random_state=seed, n_jobs=2, **params)
    else:
        raise ValueError(f"unknown model {name!r}; expected one of {MODELS}")
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


class ClassicalAudioModel:
    """Saved artifact: scaler + classifier over a feature-group column subset, with the DSP config used."""

    kind = "classical"

    def __init__(self, pipeline, mask, names, labels, dsp_cfg, meta):
        self.pipeline, self.mask, self.names, self.labels, self.dsp_cfg, self.meta = pipeline, mask, names, labels, dsp_cfg, meta
        self.score_type = ("probability_uncalibrated" if meta["model"] != "svm" else "platt_scaled_probability")

    def scores(self, vecs: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(np.asarray(vecs)[:, self.mask])

    def predict(self, vecs) -> np.ndarray:
        return self.scores(vecs).argmax(1)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path) -> "ClassicalAudioModel":
        m = joblib.load(path)  # pickle: only load artifacts you produced or trust
        if not isinstance(m, ClassicalAudioModel):
            raise TypeError(f"{path} is not a KAREN classical audio model")
        return m


def select(X: dict, y: dict, labels: list[str], groups=features.GROUPS, models=MODELS, grid=None, seed=0,
           log=print) -> tuple[list[dict], dict]:
    """Grid over feature group x model x hyperparameters. X/y have 'train' and 'val' arrays (full-width vectors)."""
    grid = grid or DEFAULT_GRID
    names = X["names"]
    results = []
    for group, model in itertools.product(groups, models):
        mask = features.group_mask(names, group)
        for params in grid[model]:
            t0 = time.perf_counter()
            pipe = build(model, params, seed).fit(X["train"][:, mask], y["train"])
            p = pipe.predict_proba(X["val"][:, mask]).argmax(1)
            m = metrics(y["val"], p, labels)
            results.append({"group": group, "model": model, "params": params, "val_macro_f1": m["macro_f1"],
                            "val_accuracy": m["accuracy"], "val_uar": m["uar"], "fit_s": round(time.perf_counter() - t0, 2),
                            "n_features": int(mask.sum())})
            log(f"{group:17} {model:7} {str(params):55} val macro F1 {m['macro_f1']:.4f}")
    best = {}
    for r in results:  # best configuration per (group, model) and overall
        k = (r["group"], r["model"])
        if k not in best or r["val_macro_f1"] > best[k]["val_macro_f1"]:
            best[k] = r
    return results, best


def fit_final(row: dict, X: dict, y: dict, labels, dsp_cfg, seed=0) -> ClassicalAudioModel:
    """Refit the chosen configuration on TRAIN only (validation stays held out for honest reporting)."""
    names = X["names"]
    mask = features.group_mask(names, row["group"])
    pipe = build(row["model"], row["params"], seed).fit(X["train"][:, mask], y["train"])
    meta = {"name": f"audio-{row['model']}-{row['group']}", "karen_version": __version__, "model": row["model"],
            "group": row["group"], "params": row["params"], "val_macro_f1": row["val_macro_f1"], "seed": seed,
            "dsp": dsp_cfg.to_dict(), "pitch": any(n.startswith("f0_") for n in names), "n_train": int(len(y["train"]))}
    return ClassicalAudioModel(pipe, mask, names, labels, dsp_cfg, meta)


def dump_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2))
