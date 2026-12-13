"""Exploratory data analysis of GoEmotions. Writes stats.json and PNG figures.

Usage: python scripts/eda.py [--out experiments/eda]
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from karen import data  # noqa: E402

BLUE, INK, INK2, SURFACE = "#2a78d6", "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": INK2,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def pct(a):
    return {f"p{q}": float(np.percentile(a, q)) for q in (5, 25, 50, 75, 95, 99)} | {"max": int(np.max(a))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/eda")
    ap.add_argument("--data-dir", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    splits, labels = data.load(a.data_dir)
    integrity = data.validate(splits, labels)
    tr = splits["train"]
    Y = {s: data.binarize(sp.labels, len(labels)) for s, sp in splits.items()}
    counts = Y["train"].sum(0)
    n_tok = np.array([len(t.split()) for t in tr.texts])
    n_chr = np.array([len(t) for t in tr.texts])
    co = Y["train"].T.astype(np.int64) @ Y["train"]
    cond = co / np.maximum(np.diag(co)[:, None], 1)  # P(column label | row label)
    np.fill_diagonal(cond, 0)
    top_pairs = sorted(((int(co[i, j]), labels[i], labels[j]) for i in range(28) for j in range(i + 1, 28)),
                       reverse=True)[:15]
    freq = {s: (Y[s].mean(0)).round(5).tolist() for s in Y}
    shift = float(np.abs(np.array(freq["train"]) - np.array(freq["test"])).max())

    stats = {
        "integrity": integrity,
        "labels": labels,
        "label_counts_train": dict(zip(labels, counts.tolist())),
        "label_freq_by_split": {s: dict(zip(labels, f)) for s, f in freq.items()},
        "max_abs_label_freq_diff_train_vs_test": round(shift, 5),
        "imbalance_ratio_max_over_min": round(float(counts.max() / counts.min()), 1),
        "labels_per_example": {s: dict(sorted(Counter(Y[s].sum(1).tolist()).items())) for s in Y},
        "multilabel_fraction": {s: round(float((Y[s].sum(1) > 1).mean()), 4) for s in Y},
        "neutral_with_other_label_train": int(((Y["train"][:, 27] == 1) & (Y["train"].sum(1) > 1)).sum()),
        "tokens_per_text_train": pct(n_tok),
        "chars_per_text_train": pct(n_chr),
        "empty_texts": {s: sum(not t.strip() for t in sp.texts) for s, sp in splits.items()},
        "texts_with_[NAME]_mask_train": sum("[NAME]" in t for t in tr.texts),
        "texts_with_[RELIGION]_mask_train": sum("[RELIGION]" in t for t in tr.texts),
        "texts_with_url_train": sum(bool(re.search(r"https?://|www\.", t)) for t in tr.texts),
        "texts_with_emoji_train": sum(any(ord(c) >= 0x1F300 for c in t) for t in tr.texts),
        "top_cooccurring_pairs_train": top_pairs,
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))

    order = np.argsort(counts)
    fig, ax = plt.subplots(figsize=(6, 6.5))
    ax.barh([labels[j] for j in order], counts[order], color=BLUE, height=0.7)
    for i, j in enumerate(order):
        ax.text(counts[j] + 150, i, f"{counts[j]:,}", va="center", fontsize=7, color=INK2)
    ax.set_xlabel("training examples carrying the label")
    ax.set_title("GoEmotions train: label frequency (multilabel, n=43,410)", loc="left")
    ax.grid(axis="x", color="#e6e5e0", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "label_frequency.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(np.minimum(n_tok, 40), bins=np.arange(0, 42) - 0.5, color=BLUE, edgecolor=SURFACE, linewidth=0.5)
    ax.set_xlabel("whitespace tokens per text (40 = 40 or more)")
    ax.set_ylabel("train texts")
    ax.set_title("Text length distribution (train)", loc="left")
    fig.tight_layout()
    fig.savefig(out / "text_length.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cond, cmap="Blues", vmin=0)
    ax.set_xticks(range(28), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(28), labels, fontsize=7)
    ax.set_xlabel("co-occurring label")
    ax.set_ylabel("given label")
    ax.set_title("P(column label | row label), train, diagonal zeroed", loc="left")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(out / "label_cooccurrence.png", dpi=150)

    print(json.dumps({k: stats[k] for k in ("integrity", "imbalance_ratio_max_over_min", "labels_per_example",
                                              "multilabel_fraction", "tokens_per_text_train")}, indent=2))


if __name__ == "__main__":
    main()
