"""Multilabel metrics, probability calibration checks and error examples."""

import numpy as np
from sklearn.metrics import (
    f1_score,
    hamming_loss,
    multilabel_confusion_matrix,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)


def metrics(Y: np.ndarray, P: np.ndarray, labels: list[str]) -> dict:
    kw = {"zero_division": 0}
    p, r, f, sup = precision_recall_fscore_support(Y, P, average=None, **kw)
    mcm = multilabel_confusion_matrix(Y, P)
    return {
        "micro_f1": f1_score(Y, P, average="micro", **kw),
        "macro_f1": f1_score(Y, P, average="macro", **kw),
        "weighted_f1": f1_score(Y, P, average="weighted", **kw),
        "micro_precision": precision_score(Y, P, average="micro", **kw),
        "micro_recall": recall_score(Y, P, average="micro", **kw),
        "macro_precision": precision_score(Y, P, average="macro", **kw),
        "macro_recall": recall_score(Y, P, average="macro", **kw),
        "hamming_loss": hamming_loss(Y, P),
        "subset_accuracy": float((Y == P).all(1).mean()),
        "mean_labels_true": float(Y.sum(1).mean()),
        "mean_labels_pred": float(P.sum(1).mean()),
        "per_label": {
            name: {"precision": float(p[j]), "recall": float(r[j]), "f1": float(f[j]), "support": int(sup[j]),
                   "tn_fp_fn_tp": mcm[j].ravel().tolist()}
            for j, name in enumerate(labels)
        },
    }


def calibration(Y: np.ndarray, S: np.ndarray, n_bins: int = 10) -> dict:
    """Brier score and expected calibration error over all (example, label) pairs.

    Only meaningful when S are probability estimates. Decision scores must not go through this.
    """
    y, s = Y.ravel().astype(float), S.ravel()
    if s.min() < 0 or s.max() > 1:
        raise ValueError("scores outside [0, 1] are not probabilities")
    bins = np.minimum((s * n_bins).astype(int), n_bins - 1)
    rows, ece = [], 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            conf, acc = s[m].mean(), y[m].mean()
            ece += m.mean() * abs(conf - acc)
            rows.append({"bin": b, "count": int(m.sum()), "mean_score": float(conf), "positive_rate": float(acc)})
    return {"brier": float(np.mean((s - y) ** 2)), "ece": float(ece), "reliability": rows}


def error_examples(texts, Y, P, labels, n: int = 15, seed: int = 0) -> list[dict]:
    wrong = np.where((Y != P).any(1))[0]
    pick = np.random.default_rng(seed).choice(wrong, size=min(n, len(wrong)), replace=False)
    return [
        {"text": texts[i],
         "true": [labels[j] for j in np.where(Y[i])[0]],
         "pred": [labels[j] for j in np.where(P[i])[0]]}
        for i in sorted(pick)
    ]


def bootstrap_ci(Y, P, n: int = 500, seed: int = 0) -> dict:
    """Percentile 95% CI for micro/macro F1 by resampling examples with replacement."""
    rng = np.random.default_rng(seed)
    stats = {"micro_f1": [], "macro_f1": []}
    for _ in range(n):
        i = rng.integers(0, len(Y), len(Y))
        for avg in ("micro", "macro"):
            stats[f"{avg}_f1"].append(f1_score(Y[i], P[i], average=avg, zero_division=0))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in stats.items()}


def paired_bootstrap(Y, P_a, P_b, n: int = 1000, seed: int = 0) -> dict:
    """CI of metric(a) - metric(b), resampling the SAME examples for both models each round."""
    rng = np.random.default_rng(seed)
    out = {}
    for avg in ("macro", "micro"):
        point = f1_score(Y, P_a, average=avg, zero_division=0) - f1_score(Y, P_b, average=avg, zero_division=0)
        diffs = []
        for _ in range(n):
            i = rng.integers(0, len(Y), len(Y))
            diffs.append(f1_score(Y[i], P_a[i], average=avg, zero_division=0)
                         - f1_score(Y[i], P_b[i], average=avg, zero_division=0))
        diffs = np.array(diffs)
        out[f"{avg}_f1_diff"] = {"point": float(point), "ci95": [float(np.percentile(diffs, 2.5)),
                                                                   float(np.percentile(diffs, 97.5))],
                                 "share_of_resamples_a_le_b": float((diffs <= 0).mean())}
    return out
