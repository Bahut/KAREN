"""v0.2.0 figures from saved artifacts only (no model inference).

Usage: python scripts/figures_v02.py
Reads experiments/transformer/<run>/log.jsonl and experiments/v0.2/test_{svm,transformer}.json,
writes PNGs to experiments/v0.2/.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SVM_C, BERT_C = "#2a78d6", "#eb6834"  # palette slots 1-2: SVM blue, DistilBERT orange everywhere
INK2, SURFACE, GRID = "#52514e", "#fcfcfb", "#e6e5e0"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9})
OUT = Path("experiments/v0.2")


def loss_curves():
    runs = sorted(p.parent for p in Path("experiments/transformer").glob("*/log.jsonl"))
    fig, axes = plt.subplots(1, len(runs), figsize=(4.2 * len(runs), 3.2), sharey=True, squeeze=False)
    for ax, run in zip(axes[0], runs):
        recs = [json.loads(line) for line in open(run / "log.jsonl")]
        tr = [r for r in recs if r["type"] == "train"]
        ep = [r for r in recs if r["type"] == "epoch"]
        ax.plot([r["step"] for r in tr], [r["loss"] for r in tr], color=SVM_C, lw=1.5, label="train loss (window mean)")
        ax.plot([r["step"] for r in ep], [r["val_loss"] for r in ep], "o-", color=BERT_C, lw=2, ms=6,
                label="dev loss (unweighted BCE)")
        ax.set_title(run.name, loc="left")
        ax.set_xlabel("optimizer step")
        ax.grid(axis="y", color=GRID, lw=0.6)
    axes[0][0].set_ylabel("BCE loss")
    axes[0][0].legend(frameon=False)
    fig.suptitle("DistilBERT training: train vs dev loss (weighted run's train loss uses pos_weight)", x=0.01,
                 ha="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "loss_curves.png", dpi=150)


def comparison(svm, bert):
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    rows = [("macro F1", "macro_f1"), ("micro F1", "micro_f1")]
    for k, (name, key) in enumerate(rows):
        for off, rep, c, lab in ((-0.12, svm, SVM_C, "Linear SVM (v0.1.0)"), (0.12, bert, BERT_C, "DistilBERT")):
            lo, hi = rep["ci95"][key]
            ax.errorbar(rep[key], k + off, xerr=[[rep[key] - lo], [hi - rep[key]]], fmt="o", color=c, ms=7,
                        capsize=3, lw=2, label=lab if k == 0 else None)
            ax.text(hi + 0.004, k + off, f"{rep[key]:.3f}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("test score with 95% bootstrap CI (n = 5,427)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.legend(frameon=False, loc="center right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "model_comparison.png", dpi=150)


def per_label(svm, bert, counts):
    labels = sorted(svm["per_label"], key=lambda k: counts[k])
    fig, ax = plt.subplots(figsize=(6, 7))
    for i, lab in enumerate(labels):
        a, b = svm["per_label"][lab]["f1"], bert["per_label"][lab]["f1"]
        ax.plot([a, b], [i, i], color=GRID, lw=2, zorder=1)
    ax.scatter([svm["per_label"][k]["f1"] for k in labels], range(len(labels)), color=SVM_C, s=36,
               label="Linear SVM", zorder=2, edgecolor=SURFACE, linewidth=1)
    ax.scatter([bert["per_label"][k]["f1"] for k in labels], range(len(labels)), color=BERT_C, s=36,
               label="DistilBERT", zorder=3, edgecolor=SURFACE, linewidth=1)
    ax.set_yticks(range(len(labels)), [f"{k} ({counts[k]:,})" for k in labels], fontsize=7)
    ax.set_xlabel("test F1 per label (train count in brackets, rarest at bottom)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "per_label_f1.png", dpi=150)


def diff_vs_support(svm, bert, counts):
    labels = list(svm["per_label"])
    x = np.array([counts[k] for k in labels])
    d = np.array([bert["per_label"][k]["f1"] - svm["per_label"][k]["f1"] for k in labels])
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.axhline(0, color=INK2, lw=0.8)
    ax.scatter(x, d, color=BERT_C, s=30, edgecolor=SURFACE, linewidth=1)
    for k, xi, di in zip(labels, x, d):
        if xi < 400 or abs(di) > 0.1:
            ax.annotate(k, (xi, di), xytext=(4, 2), textcoords="offset points", fontsize=7, color=INK2)
    ax.set_xscale("log")
    ax.set_xlabel("training examples with the label (log scale)")
    ax.set_ylabel("F1 difference (DistilBERT - SVM)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(OUT / "f1_diff_vs_support.png", dpi=150)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    loss_curves()
    svm = json.load(open(OUT / "test_svm.json"))
    bert = json.load(open(OUT / "test_transformer.json"))
    counts = json.load(open("experiments/eda/stats.json"))["label_counts_train"]
    comparison(svm, bert)
    per_label(svm, bert, counts)
    diff_vs_support(svm, bert, counts)


if __name__ == "__main__":
    main()
