"""v0.3.0 result figures from experiments/v0.3/{evaluation.json,classical_selection.json,cnn/*_log.jsonl}."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = Path("experiments/v0.3")
fig_dir = out / "figures"
fig_dir.mkdir(exist_ok=True)
ev = json.loads((out / "evaluation.json").read_text())
sel_c = json.loads((out / "classical_selection.json").read_text())
sel_n = json.loads((out / "cnn_summary.json").read_text())
labels = ev[next(k for k in ev if not k.startswith("_"))]["cremad_test"]["labels"]
best_c, best_n = ev["_comparison"]["classical"], ev["_comparison"]["cnn"]
names = [k for k in ev if not k.startswith("_")]
pretty = lambda k: k.replace("cnn_", "CNN ").replace("_", " ")  # noqa: E731

# 1. training and validation curves
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for r in sel_n["runs"]:
    h = r["history"]
    e = [x["epoch"] + 1 for x in h]
    ax[0].plot(e, [x["train_loss"] for x in h], label=f"{r['name']} train")
    ax[0].plot(e, [x["val_loss"] for x in h], "--", label=f"{r['name']} val")
    ax[1].plot(e, [x["val_macro_f1"] for x in h], label=r["name"])
    ax[2].plot(e, [x["epoch_s"] for x in h], label=r["name"])
ax[0].set(xlabel="epoch", ylabel="cross-entropy loss", title="CNN loss (train loss includes dropout/augmentation)")
ax[1].set(xlabel="epoch", ylabel="validation macro F1", title="CNN validation macro F1")
ax[2].set(xlabel="epoch", ylabel="wall time per epoch (s)", title="CPU training time per epoch (2 threads)")
for a in ax:
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(fig_dir / "training_curves.png", dpi=130)

# 2. classical grid on validation, by feature group
fig, ax = plt.subplots(figsize=(8, 4))
groups = ["mfcc", "mfcc_delta", "mfcc_spec_energy"]
models = ["dummy", "logreg", "svm", "rf"]
w = 0.2
for j, m in enumerate(models):
    ax.bar(np.arange(3) + (j - 1.5) * w, [sel_c["best_per_group_model"][f"{g}/{m}"]["val_macro_f1"] for g in groups], w, label=m)
ax.set(xticks=range(3), xticklabels=["MFCC mean/std", "+ delta, delta-delta", "+ spectral, energy, pitch"], ylabel="validation macro F1",
       title="Classical models by feature group (best hyperparameters per bar)")
ax.set_ylim(0, 0.75)
ax.legend(ncol=4, loc="upper center")
fig.tight_layout()
fig.savefig(fig_dir / "classical_feature_groups.png", dpi=130)

# 3. classical vs CNN on test with speaker-bootstrap CIs; internal vs external
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
x = np.arange(len(names))
for k, (key, title) in enumerate((("cremad_test", "CREMA-D held-out speakers"), ("ravdess_external", "RAVDESS external (shared 6 classes)"))):
    f = np.array([ev[n][key]["macro_f1"] for n in names])
    lo = np.array([ev[n][key]["ci95"]["macro_f1"][0] for n in names])
    hi = np.array([ev[n][key]["ci95"]["macro_f1"][1] for n in names])
    ax[k].bar(x, f, yerr=[f - lo, hi - f], capsize=3, color=["#4c78a8" if not n.startswith("cnn") else "#f58518" for n in names])
    ax[k].axhline(1 / 6, color="grey", ls=":", label="chance (1/6)")
    ax[k].set(xticks=x, xticklabels=[pretty(n) for n in names], ylabel="macro F1 (95% speaker-bootstrap CI)", title=title, ylim=(0, 1))
    plt.setp(ax[k].get_xticklabels(), rotation=25, ha="right")
    ax[k].legend()
fig.tight_layout()
fig.savefig(fig_dir / "test_comparison.png", dpi=130)

fig, ax = plt.subplots(figsize=(8, 4.5))
for j, (key, lab) in enumerate((("cremad_test", "CREMA-D test"), ("ravdess_external", "RAVDESS external"))):
    ax.bar(x + (j - 0.5) * 0.38, [ev[n][key]["macro_f1"] for n in names], 0.38, label=lab)
ax.set(xticks=x, xticklabels=[pretty(n) for n in names], ylabel="macro F1", title="Internal vs external evaluation")
plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
ax.legend()
fig.tight_layout()
fig.savefig(fig_dir / "internal_vs_external.png", dpi=130)

# 4. confusion matrices (row-normalised, counts annotated) for the two selected models on both datasets
fig, ax = plt.subplots(2, 2, figsize=(11, 10))
for r, n in enumerate((best_c, best_n)):
    for c, (key, title) in enumerate((("cremad_test", "CREMA-D test"), ("ravdess_external", "RAVDESS external"))):
        cm = np.array(ev[n][key]["confusion_matrix"])
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax[r, c].imshow(norm, vmin=0, vmax=1, cmap="Blues")
        for i in range(6):
            for j in range(6):
                ax[r, c].text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=8, color="white" if norm[i, j] > 0.5 else "black")
        ax[r, c].set(xticks=range(6), yticks=range(6), xticklabels=labels, yticklabels=labels, xlabel="predicted", ylabel="true",
                     title=f"{pretty(n)}: {title}\n(colour = row-normalised recall, text = counts)")
        plt.setp(ax[r, c].get_xticklabels(), rotation=40, ha="right")
fig.tight_layout()
fig.savefig(fig_dir / "confusion_matrices.png", dpi=120)

# 5. per-class F1
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
for k, (key, title) in enumerate((("cremad_test", "CREMA-D held-out speakers"), ("ravdess_external", "RAVDESS external"))):
    for j, n in enumerate((best_c, best_n)):
        ax[k].bar(np.arange(6) + (j - 0.5) * 0.38, [ev[n][key]["per_class"][l]["f1"] for l in labels], 0.38, label=pretty(n))
    ax[k].set(xticks=range(6), xticklabels=labels, ylabel="F1", title=title, ylim=(0, 1))
    ax[k].legend()
fig.tight_layout()
fig.savefig(fig_dir / "per_class_f1.png", dpi=130)
print("figures written to", fig_dir)
