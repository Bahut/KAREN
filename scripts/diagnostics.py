"""Run the qualitative diagnostic suite (configs/diagnostics.toml) through several models.

Usage: python scripts/diagnostics.py [--models svm transformer] [--out experiments/v0.2/diagnostics.json]
Prints a Markdown table of every case; nothing is filtered.
"""

import argparse
import json
import tomllib
from pathlib import Path

from karen.cli import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["svm", "transformer"])
    ap.add_argument("--config", default="configs/diagnostics.toml")
    ap.add_argument("--out", default="experiments/v0.2/diagnostics.json")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    cases = tomllib.load(open(a.config, "rb"))["cases"]
    models = {m: load_model(m, a.device) for m in a.models}
    rows = []
    for category, texts in cases.items():
        for text in texts:
            row = {"category": category, "text": text}
            for name, model in models.items():
                r = model.explain(text)
                row[name] = {"labels": [p["label"] for p in r["predicted"]], "uncertain": r["uncertain"],
                             "model_version": r["model_version"]}
            rows.append(row)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=2))
    print("| category | text | " + " | ".join(models) + " |")
    print("|---|---|" + "---|" * len(models))
    for r in rows:
        cells = [", ".join(r[m]["labels"]) or "(none)" for m in models]
        print(f"| {r['category']} | {r['text']} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
