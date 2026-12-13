"""Grid experiment: fit on train, tune thresholds and select on dev. Never reads test."""

import itertools
import json
import resource
import time
import tomllib
from pathlib import Path

import numpy as np

from karen import data
from karen.evaluation import metrics
from karen.models import (KarenModel, apply_thresholds, build_classifier, build_features, raw_scores, score_type,
                          tune_thresholds)
from karen.preprocessing import preprocess_batch

SUMMARY_KEYS = ("macro_f1", "micro_f1", "weighted_f1", "micro_precision", "micro_recall",
                "hamming_loss", "subset_accuracy", "mean_labels_pred")


def load_config(path) -> dict:
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    for key in ("experiment", "search", "models"):
        if key not in cfg:
            raise ValueError(f"config {path} missing [{key}]")
    return cfg


def peak_rss_mb() -> dict:
    to_mb = 1 / 1024  # ru_maxrss is KiB on Linux
    return {"self": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * to_mb,
            "children": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * to_mb}


def model_grid(models_cfg: dict):
    for name, params in models_cfg.items():
        keys = sorted(params)
        for values in itertools.product(*(params[k] for k in keys)):
            yield name, dict(zip(keys, values))


def run(cfg: dict, splits=None, labels=None, log=print) -> dict:
    exp, search = cfg["experiment"], cfg["search"]
    seed, n_jobs, select = exp.get("seed", 0), exp.get("n_jobs", 1), exp.get("selection_metric", "macro_f1")
    out_dir = Path(exp["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)

    if splits is None:
        splits, labels = data.load(exp.get("data_dir"))
    train, dev = splits["train"], splits["dev"]
    Ytr, Ydev = data.binarize(train.labels, len(labels)), data.binarize(dev.labels, len(labels))

    n_variants = len(search["threshold_modes"]) * len(search["fallback"])
    rows, best = [], {}  # best[model family] = (score, row, fitted parts)
    t_start = time.perf_counter()
    for prep in search["preprocessing"]:
        tr_txt, dev_txt = preprocess_batch(train.texts, prep), preprocess_batch(dev.texts, prep)
        for feat, max_feat in itertools.product(search["features"], search["max_features"]):
            t0 = time.perf_counter()
            vec = build_features(feat, max_feat or None)
            Xtr = vec.fit_transform(tr_txt)  # fitted on train only
            # max_features leaves CSR indices unsorted; liblinear then sorts in place and fails on
            # joblib's read-only memmap in parallel workers.
            Xtr.sort_indices()
            Xdev = vec.transform(dev_txt)
            t_vec = time.perf_counter() - t0
            for clf_name, params in model_grid(cfg["models"]):
                t0 = time.perf_counter()
                clf = build_classifier(clf_name, params, seed, n_jobs).fit(Xtr, Ytr)
                t_fit = time.perf_counter() - t0
                S = raw_scores(clf, Xdev, score_type(clf_name))
                for mode, fallback in itertools.product(search["threshold_modes"], search["fallback"]):
                    thr = tune_thresholds(S, Ydev, mode)
                    P, _ = apply_thresholds(S, thr, fallback)
                    m = metrics(Ydev, P, labels)
                    row = {"preprocessing": prep, "features": feat, "max_features": max_feat,
                           "n_features": int(Xtr.shape[1]), "model": clf_name, "params": params,
                           "threshold_mode": mode, "fallback": fallback,
                           "vectorize_s": round(t_vec, 2), "fit_s": round(t_fit, 2),
                           **{k: round(m[k], 4) for k in SUMMARY_KEYS}}
                    rows.append(row)
                    if clf_name not in best or m[select] > best[clf_name][0]:
                        best[clf_name] = (m[select], row, (prep, vec, clf, thr, fallback))
                log(f"{prep:8} {feat:14} max={max_feat:<6} {clf_name:6} {json.dumps(params):28} "
                    f"fit={t_fit:6.1f}s best-dev-{select}={max(r[select] for r in rows[-n_variants:]):.4f}")
    total_s = time.perf_counter() - t_start

    with open(out_dir / "dev_results.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)

    model_dir = Path(exp["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    winner = max(best, key=lambda k: best[k][0])
    summary = {"selection_metric": select, "selected": winner, "total_train_s": round(total_s, 1),
               "n_configs": len(rows), "peak_rss_mb": peak_rss_mb(), "best_per_model": {}}
    for name, (score, row, (prep, vec, clf, thr, fallback)) in best.items():
        model = KarenModel.assemble(prep, vec, clf, name, thr, fallback, labels,
                                    {"name": f"{exp['name']}-{name}", "config": row, "seed": seed})
        path = model_dir / f"{name}.joblib"
        model.save(path)
        summary["best_per_model"][name] = {**row, "path": str(path), "size_mb": round(path.stat().st_size / 2**20, 2)}
    (model_dir / "selected.txt").write_text(f"{winner}.joblib\n")
    (out_dir / "dev_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
