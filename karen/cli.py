"""karen command-line interface."""

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from karen import __version__, data

DEFAULT_MODEL_DIR = Path("models/baseline")
ALIASES = {"svm": "models/baseline/svm.joblib", "logreg": "models/baseline/logreg.joblib",
           "nb": "models/baseline/nb.joblib", "dummy": "models/baseline/dummy.joblib",
           "baseline": "models/baseline", "transformer": "models/transformer"}


def resolve_model(path) -> Path:
    path = Path(ALIASES.get(str(path), path))
    if path.is_dir():
        marker = path / "selected.txt"
        if not marker.exists():
            raise FileNotFoundError(f"{marker} not found; run `karen train` first")
        path = path / marker.read_text().strip()
    if not path.exists():
        raise FileNotFoundError(f"model {path} not found; run `karen train` first")
    return path


def load_model(path, device="auto"):
    path = resolve_model(path)
    if path.is_dir():  # transformer models are directories (safetensors + karen.json)
        try:
            from karen.transformer import TransformerModel
        except ImportError as exc:
            raise RuntimeError("transformer models need the extra: uv sync --extra transformer") from exc
        return TransformerModel.load(path, device)
    from karen.models import KarenModel
    return KarenModel.load(path)


def cmd_download(a):
    d = data.download(a.data_dir, force=a.force)
    print(f"GoEmotions (commit {data.COMMIT[:10]}) downloaded and checksum-verified in {d}")


def cmd_inspect(a):
    splits, labels = data.load(a.data_dir)
    report = data.validate(splits, labels)
    print("integrity: OK (row counts, label ids, unique ids, no id overlap across splits)")
    print(json.dumps(report, indent=2))
    for s, sp in splits.items():
        n_lab = Counter(len(y) for y in sp.labels)
        print(f"{s}: {len(sp)} rows, labels/example {dict(sorted(n_lab.items()))}")
    counts = data.binarize(splits["train"].labels, len(labels)).sum(0)
    print("train label counts (most to least frequent):")
    for j in np.argsort(-counts):
        print(f"  {labels[j]:15} {counts[j]:6d}")


def cmd_train(a):
    import tomllib
    with open(a.config, "rb") as f:
        cfg = tomllib.load(f)
    if cfg.get("experiment", {}).get("kind") == "transformer":
        from karen.transformer import run as run_transformer
        if a.resume:
            cfg["experiment"]["resume"] = True
        summary = run_transformer(cfg)
        for r in summary["runs"]:
            print(f"{r['run']:12} best dev macro_f1={r['best_dev_macro_f1']:.4f} epochs={r['epochs_run']} "
                  f"train={r['train_s']}s -> {r['best_dir']}")
        print(f"selected: {summary['selected']}")
        return
    from karen.train import load_config, run
    summary = run(load_config(a.config))
    print(json.dumps({k: v for k, v in summary.items() if k != "best_per_model"}, indent=2))
    for name, row in summary["best_per_model"].items():
        print(f"{name:7} dev macro_f1={row['macro_f1']:.4f} micro_f1={row['micro_f1']:.4f} -> {row['path']}")


def latency(model, texts, n=200, warmup=0) -> dict:
    for t in texts[:warmup]:
        model.predict([t])
    single = []
    for t in texts[:n]:
        t0 = time.perf_counter()
        model.predict([t])
        single.append((time.perf_counter() - t0) * 1000)
    t0 = time.perf_counter()
    model.predict(texts)
    batch_s = time.perf_counter() - t0
    single.sort()
    return {"single_text_ms_median": round(statistics.median(single), 3),
            "single_text_ms_p95": round(single[int(0.95 * len(single)) - 1], 3),
            "batch_texts_per_s": round(len(texts) / batch_s, 1), "batch_size": len(texts)}


def cmd_evaluate(a):
    from karen.evaluation import bootstrap_ci, calibration, error_examples, metrics
    from karen.models import apply_thresholds
    from karen.train import peak_rss_mb
    from karen.evaluation import paired_bootstrap
    model = load_model(a.model, a.device)
    splits, labels = data.load(a.data_dir)
    if labels != model.labels:
        sys.exit("label set of model and data differ")
    sp = splits[a.split]
    Y = data.binarize(sp.labels, len(labels))
    S = model.scores(sp.texts)
    P, fb = apply_thresholds(S, model.thresholds, model.fallback)
    rep = {"model": model.meta.get("name"), "split": a.split, "n": len(sp), "score_type": model.score_type,
           "config": model.meta.get("config"), **metrics(Y, P, labels), "fallback_rate": float(fb.mean())}
    # Calibration only for probability-type scores; SVM decision scores are not probabilities.
    rep["calibration"] = calibration(Y, S) if model.score_type.startswith("probability") else None
    rep["ci95"] = bootstrap_ci(Y, P)
    # Sensitivity analysis: drop examples whose normalised text also occurs in train. Official split unchanged.
    keep = ~data.duplicates_of(splits["train"].texts, sp.texts) if a.split != "train" else np.ones(len(sp), bool)
    m = metrics(Y[keep], P[keep], labels)
    rep["train_dedup"] = {"n": int(keep.sum()), "excluded": int((~keep).sum()),
                          **{k: m[k] for k in ("macro_f1", "micro_f1", "weighted_f1", "subset_accuracy")}}
    if a.baseline:
        base = load_model(a.baseline, a.device)
        Pb = apply_thresholds(base.scores(sp.texts), base.thresholds, base.fallback)[0]
        rep["vs_baseline"] = {"baseline": base.meta.get("name"),
                              "official": paired_bootstrap(Y, P, Pb),
                              "train_dedup": paired_bootstrap(Y[keep], P[keep], Pb[keep])}
    if a.errors:  # opt-in: these are verbatim dataset texts, keep them out of public reports
        rep["errors"] = error_examples(sp.texts, Y, P, labels, n=a.errors)
    rep["latency"] = latency(model, sp.texts)
    rep["peak_rss_mb"] = peak_rss_mb()
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=2))
    keys = ("macro_f1", "micro_f1", "weighted_f1", "micro_precision", "micro_recall", "macro_precision",
            "macro_recall", "hamming_loss", "subset_accuracy", "fallback_rate")
    print(f"{rep['model']} on {a.split} (n={len(sp)}), scores: {model.score_type}")
    for k in keys:
        print(f"  {k:16} {rep[k]:.4f}")
    if rep["calibration"]:
        print(f"  brier            {rep['calibration']['brier']:.4f}\n  ece              {rep['calibration']['ece']:.4f}")
    print(f"  95% CI (bootstrap) macro_f1 {rep['ci95']['macro_f1']}, micro_f1 {rep['ci95']['micro_f1']}")
    d = rep["train_dedup"]
    print(f"  train-duplicate-excluded subset (n={d['n']}, -{d['excluded']}): macro_f1 {d['macro_f1']:.4f} "
          f"micro_f1 {d['micro_f1']:.4f}")
    for subset, pb in rep.get("vs_baseline", {}).items():
        if subset != "baseline":
            print(f"  paired bootstrap vs {rep['vs_baseline']['baseline']} [{subset}]: " + ", ".join(
                f"{k} {v['point']:+.4f} CI [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]" for k, v in pb.items()))
    print(f"  latency          {rep['latency']}")


def print_prediction(r: dict):
    print(f"input:   {r['input']}")
    if r["predicted"]:
        for p in r["predicted"]:
            print(f"  {p['label']:15} score={p['score']:.4f} threshold={p['threshold']:.4f} margin={p['margin']:+.4f}")
    else:
        print("  (no label passed its threshold)")
    print(f"score type: {r['score_type']}  (uncalibrated: do not read as true probabilities)"
          if r["score_type"].startswith("probability") else f"score type: {r['score_type']} (not a probability)")
    if r["uncertain"]:
        print("uncertain: " + ("no label passed its threshold, top label shown as fallback" if r["fallback_used"]
                               else "no label predicted" if not r["predicted"]
                               else "a predicted label is close to its threshold"))
    print(f"model: {r['model_version']} (karen {r['karen_version']})  latency: {r['latency_ms']} ms")
    print("note: an estimate of emotion expressed in the text, not a measurement of how anyone feels.")


def cmd_predict(a):
    model = load_model(a.model, a.device)
    r = model.explain(a.text)
    if a.json:
        print(json.dumps(r, indent=2))
    else:
        print_prediction(r)


def cmd_interactive(a):
    model = load_model(a.model, a.device)
    print("KAREN text emotion classifier. Empty line or Ctrl-D to quit.")
    while True:
        try:
            text = input("> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text.strip():
            break
        print_prediction(model.explain(text))


def cmd_compare(a):
    results = []
    for name in a.models:
        r = load_model(name, a.device).explain(a.text)
        results.append((name, r))
        print(f"--- {name}")
        print_prediction(r)
    sets = {name: {p["label"] for p in r["predicted"]} for name, r in results}
    names = list(sets)
    agree = set.intersection(*sets.values())
    print("--- disagreement")
    print(f"  agreed labels: {sorted(agree) or 'none'}")
    for n in names:
        print(f"  only {n}: {sorted(sets[n] - agree) or 'none'}")
    print("  scores are on different scales per model; compare labels, not raw numbers.")


def cmd_benchmark(a):
    import os
    import resource
    model = load_model(a.model, a.device)
    texts = data.load(a.data_dir)[0]["dev"].texts
    model_path = resolve_model(a.model)
    size = (sum(f.stat().st_size for f in model_path.rglob("*") if f.is_file()) if model_path.is_dir()
            else model_path.stat().st_size)
    if hasattr(model, "batch_size"):
        model.batch_size = a.batch_size
    lat = latency(model, texts, n=a.n, warmup=a.warmup)
    t0 = time.perf_counter()
    for i in range(0, a.batch_n, a.batch_size):
        model.predict(texts[i:i + a.batch_size])
    thr = a.batch_n / (time.perf_counter() - t0)
    device = str(getattr(model, "device", "cpu"))
    rep = {"model": model.meta.get("name"), "device": device, "cpu_threads": os.cpu_count(),
           "warmup": a.warmup, "single_text_n": a.n, "single_text_ms_median": lat["single_text_ms_median"],
           "single_text_ms_p95": lat["single_text_ms_p95"], "batch_size": a.batch_size, "batch_n": a.batch_n,
           "batch_texts_per_s": round(thr, 1), "model_size_mb": round(size / 2**20, 1),
           "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}
    if hasattr(model, "device"):  # transformer
        import torch
        rep["torch_threads"] = torch.get_num_threads()
    if device.startswith("cuda"):
        rep["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(prog="karen", description="KAREN: text and speech emotion recognition")
    p.add_argument("--version", action="version", version=f"karen {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("data", help="dataset acquisition and inspection").add_subparsers(dest="data_cmd", required=True)
    dl = d.add_parser("download", help="download and verify GoEmotions")
    dl.add_argument("--force", action="store_true")
    ins = d.add_parser("inspect", help="validate and summarise the dataset")
    for sp in (dl, ins):
        sp.add_argument("--data-dir", type=Path, default=None)
    dl.set_defaults(fn=cmd_download)
    ins.set_defaults(fn=cmd_inspect)

    t = sub.add_parser("train", help="run the dev-set model selection experiment")
    t.add_argument("--config", default="configs/baseline.toml")
    t.add_argument("--resume", action="store_true", help="transformer: continue from the last epoch checkpoint")
    t.set_defaults(fn=cmd_train)

    e = sub.add_parser("evaluate", help="evaluate a trained model")
    e.add_argument("--model", default=DEFAULT_MODEL_DIR)
    e.add_argument("--split", choices=data.SPLITS, default="dev")
    e.add_argument("--data-dir", type=Path, default=None)
    e.add_argument("--out", help="write the full JSON report here")
    e.add_argument("--errors", type=int, default=0, help="include N random misclassified examples (verbatim text)")
    e.add_argument("--baseline", help="paired bootstrap of this model minus BASELINE on the same examples")
    e.set_defaults(fn=cmd_evaluate)

    pr = sub.add_parser("predict", help="predict emotions for one text")
    pr.add_argument("text")
    pr.add_argument("--model", default=DEFAULT_MODEL_DIR)
    pr.add_argument("--json", action="store_true")
    pr.set_defaults(fn=cmd_predict)

    it = sub.add_parser("interactive", help="interactive prediction loop")
    it.add_argument("--model", default=DEFAULT_MODEL_DIR)
    it.set_defaults(fn=cmd_interactive)

    c = sub.add_parser("compare", help="compare predictions of several models on one text")
    c.add_argument("text")
    c.add_argument("--models", nargs="+", default=["svm", "transformer"])
    c.set_defaults(fn=cmd_compare)

    b = sub.add_parser("benchmark", help="latency and throughput on dev texts")
    b.add_argument("--model", default=DEFAULT_MODEL_DIR)
    b.add_argument("--n", type=int, default=200, help="single-text measurements")
    b.add_argument("--warmup", type=int, default=20)
    b.add_argument("--batch-size", type=int, default=64)
    b.add_argument("--batch-n", type=int, default=2048, help="texts for the throughput run")
    b.add_argument("--data-dir", type=Path, default=None)
    b.add_argument("--out")
    b.set_defaults(fn=cmd_benchmark)

    for sp in (e, pr, it, c, b):
        sp.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                        help="transformer models only; classical models always run on CPU")

    from karen.audio import cli as audio_cli  # light: heavy audio imports are deferred inside its commands
    audio_cli.register(sub)

    a = p.parse_args(argv)
    try:
        a.fn(a)
    except (FileNotFoundError, ValueError, RuntimeError, TypeError, KeyboardInterrupt) as exc:
        sys.exit(f"error: {exc}")


if __name__ == "__main__":
    main()
