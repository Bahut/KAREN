"""Markdown tables from experiments/<name>/dev_results.jsonl: best per model and one-factor ablations.

Each ablation row is the best dev macro F1 reachable with that factor value fixed (others free).
Usage: python scripts/summarize_dev.py [experiments/baseline]
"""

import json
import sys
from pathlib import Path

exp = Path(sys.argv[1] if len(sys.argv) > 1 else "experiments/baseline")
rows = [json.loads(line) for line in open(exp / "dev_results.jsonl")]
out = []

out.append("| model | best config | dev macro F1 | dev micro F1 | dev weighted F1 | dev hamming | dev subset acc | fit s |")
out.append("|---|---|---|---|---|---|---|---|")
for m in ("dummy", "nb", "logreg", "svm"):
    r = max((r for r in rows if r["model"] == m), key=lambda r: r["macro_f1"])
    cfg = (f"{r['preprocessing']}, {r['features']}, max_features={r['max_features'] or 'none'}, "
           f"{r['params'] or ''} {r['threshold_mode']} thr, fallback={r['fallback']}")
    out.append(f"| {m} | {cfg} | {r['macro_f1']:.4f} | {r['micro_f1']:.4f} | {r['weighted_f1']:.4f} "
               f"| {r['hamming_loss']:.4f} | {r['subset_accuracy']:.4f} | {r['fit_s']} |")

for factor in ("preprocessing", "features", "max_features", "threshold_mode", "fallback"):
    out.append(f"\n| {factor} | " + " | ".join(("nb", "logreg", "svm")) + " |")
    out.append("|---|---|---|---|")
    for v in dict.fromkeys(r[factor] for r in rows):
        cells = [max(r["macro_f1"] for r in rows if r["model"] == m and r[factor] == v) for m in ("nb", "logreg", "svm")]
        out.append(f"| {v} | " + " | ".join(f"{c:.4f}" for c in cells) + " |")

text = "\n".join(out)
(exp / "dev_tables.md").write_text(text + "\n")
print(text)
