"""Single-label multiclass metrics with speaker-level bootstrap (utterances of one speaker are not independent)."""

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support, recall_score


def metrics(y: np.ndarray, p: np.ndarray, labels: list[str]) -> dict:
    """y, p: integer class ids. Classes absent from both y and p still appear (zero support)."""
    ids = list(range(len(labels)))
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=ids, zero_division=0)
    cm = confusion_matrix(y, p, labels=ids)
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, labels=ids, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, p, labels=ids, average="weighted", zero_division=0)),
        "uar": float(recall_score(y, p, labels=ids, average="macro", zero_division=0)),  # unweighted average recall
        "macro_precision": float(pr.mean()), "macro_recall": float(rc.mean()),
        "per_class": {n: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i]), "support": int(sup[i])}
                      for i, n in enumerate(labels)},
        "confusion_matrix": cm.tolist(),  # rows = true, columns = predicted
        "labels": list(labels),
    }


def _speaker_index(speakers) -> list[np.ndarray]:
    speakers = np.asarray(speakers)
    return [np.where(speakers == s)[0] for s in sorted(set(speakers))]


def _resample(groups, rng) -> np.ndarray:
    pick = rng.integers(0, len(groups), len(groups))
    return np.concatenate([groups[i] for i in pick])


def bootstrap_ci(y, p, speakers, labels, n: int = 1000, seed: int = 0) -> dict:
    """95% percentile CI, resampling whole speakers with replacement."""
    groups, rng = _speaker_index(speakers), np.random.default_rng(seed)
    ids = list(range(len(labels)))
    vals = {"accuracy": [], "macro_f1": [], "weighted_f1": [], "uar": []}
    for _ in range(n):
        i = _resample(groups, rng)
        vals["accuracy"].append(accuracy_score(y[i], p[i]))
        vals["macro_f1"].append(f1_score(y[i], p[i], labels=ids, average="macro", zero_division=0))
        vals["weighted_f1"].append(f1_score(y[i], p[i], labels=ids, average="weighted", zero_division=0))
        vals["uar"].append(recall_score(y[i], p[i], labels=ids, average="macro", zero_division=0))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in vals.items()} | {
        "n_speakers": len(groups), "n_resamples": n}


def paired_bootstrap(y, p_a, p_b, speakers, labels, n: int = 1000, seed: int = 0) -> dict:
    """CI of metric(a) - metric(b) on identical utterances; each resample draws speakers once for both models."""
    groups, rng = _speaker_index(speakers), np.random.default_rng(seed)
    ids = list(range(len(labels)))
    fns = {"macro_f1": lambda t, q: f1_score(t, q, labels=ids, average="macro", zero_division=0),
           "accuracy": accuracy_score,
           "uar": lambda t, q: recall_score(t, q, labels=ids, average="macro", zero_division=0)}
    draws = {k: [] for k in fns}
    for _ in range(n):
        i = _resample(groups, rng)
        for k, fn in fns.items():
            draws[k].append(fn(y[i], p_a[i]) - fn(y[i], p_b[i]))
    out = {}
    for k, fn in fns.items():
        d = np.array(draws[k])
        out[f"{k}_diff"] = {"point": float(fn(y, p_a) - fn(y, p_b)), "ci95": [float(np.percentile(d, 2.5)),
                                                                           float(np.percentile(d, 97.5))],
                            "share_of_resamples_a_le_b": float((d <= 0).mean())}
    out["n_speakers"] = len(groups)
    return out
