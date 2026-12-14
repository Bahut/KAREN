"""GoEmotions acquisition, integrity checks and loading.

Source: official simplified splits (27 emotions + neutral) from
google-research/google-research, pinned to the last commit that touched them.
Raw data is downloaded on demand and never committed.
"""

import csv
import hashlib
import os
import unicodedata
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

COMMIT = "2adf640a14f11025ae5a9d0ec493b78530d276d3"
BASE_URL = f"https://raw.githubusercontent.com/google-research/google-research/{COMMIT}/goemotions/data/"
SHA256 = {
    "train.tsv": "1c254a142be5c00e80d819b9ae1bbd36d94b2eeb8f4b1271846508d57e57d9c5",
    "dev.tsv": "575489c079c9de1097062a01738f998590d6b7ead66dd1c9fd1d2ba01fd8bc62",
    "test.tsv": "0587b2dd8b27b97352adbfc3fb083d46005c8946657fdc2b1ca8b1cc7f1f8be4",
    "emotions.txt": "45c3ef86782d2a4d7fedcd6d8c111aa0d0e94720689bd164fac94fefb4495a89",
}
EXPECTED_ROWS = {"train": 43410, "dev": 5426, "test": 5427}
SPLITS = ("train", "dev", "test")


def default_dir() -> Path:
    return Path(os.environ.get("KAREN_DATA_DIR", "data/goemotions"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(data_dir: Path | None = None, force: bool = False) -> Path:
    """Download the pinned files and verify checksums. Returns the data dir."""
    data_dir = Path(data_dir or default_dir())
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, digest in SHA256.items():
        path = data_dir / name
        if path.exists() and not force and sha256(path) == digest:
            continue
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(BASE_URL + name, tmp)
        if sha256(tmp) != digest:
            tmp.unlink()
            raise RuntimeError(f"checksum mismatch for {name}; upstream file changed or download corrupted")
        tmp.replace(path)
    return data_dir


@dataclass
class Split:
    texts: list[str]
    labels: list[list[int]]  # label ids, multilabel
    ids: list[str]

    def __len__(self):
        return len(self.texts)


def read_labels(data_dir: Path | None = None) -> list[str]:
    path = Path(data_dir or default_dir()) / "emotions.txt"
    return path.read_text(encoding="utf-8").split()


def read_split(path: Path, n_labels: int) -> Split:
    """Parse a headerless TSV of (text, comma-separated label ids, comment id)."""
    texts, labels, ids = [], [], []
    with open(path, encoding="utf-8", newline="") as f:
        for lineno, row in enumerate(csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE), 1):
            if len(row) != 3:
                raise ValueError(f"{path}:{lineno}: expected 3 columns, got {len(row)}")
            text, label_str, cid = row
            if not text.strip() or not cid:
                raise ValueError(f"{path}:{lineno}: empty text or id")
            ys = [int(x) for x in label_str.split(",")]
            if not ys or len(set(ys)) != len(ys) or not all(0 <= y < n_labels for y in ys):
                raise ValueError(f"{path}:{lineno}: invalid labels {label_str!r}")
            texts.append(text)
            labels.append(ys)
            ids.append(cid)
    return Split(texts, labels, ids)


def load(data_dir: Path | None = None, verify: bool = True) -> tuple[dict[str, Split], list[str]]:
    data_dir = Path(data_dir or default_dir())
    missing = [n for n in SHA256 if not (data_dir / n).exists()]
    if missing:
        raise FileNotFoundError(f"missing {missing} in {data_dir}; run `karen data download`")
    if verify:
        bad = [n for n, d in SHA256.items() if sha256(data_dir / n) != d]
        if bad:
            raise RuntimeError(f"checksum mismatch: {bad}")
    names = read_labels(data_dir)
    splits = {s: read_split(data_dir / f"{s}.tsv", len(names)) for s in SPLITS}
    return splits, names


def validate(splits: dict[str, Split], names: list[str], expected_rows=EXPECTED_ROWS) -> dict:
    """Integrity and leakage checks. Raises on hard failures, returns soft findings."""
    if len(names) != 28 or len(set(names)) != 28:
        raise ValueError(f"expected 28 unique labels, got {len(names)}")
    for s, n in (expected_rows or {}).items():
        if len(splits[s]) != n:
            raise ValueError(f"{s}: expected {n} rows, got {len(splits[s])}")
    ids = {s: set(sp.ids) for s, sp in splits.items()}
    for s in splits:
        if len(ids[s]) != len(splits[s]):
            raise ValueError(f"{s}: duplicate comment ids")
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        if ids[a] & ids[b]:
            raise ValueError(f"comment id leakage between {a} and {b}")
    # Identical texts across splits are not id leakage (different comments), but worth reporting.
    texts = {s: set(sp.texts) for s, sp in splits.items()}
    return {
        "rows": {s: len(sp) for s, sp in splits.items()},
        "duplicate_texts_within": {s: len(sp) - len(texts[s]) for s, sp in splits.items()},
        "text_overlap_train_dev": len(texts["train"] & texts["dev"]),
        "text_overlap_train_test": len(texts["train"] & texts["test"]),
        "text_overlap_dev_test": len(texts["dev"] & texts["test"]),
    }


def binarize(labels: list[list[int]], n_labels: int) -> np.ndarray:
    Y = np.zeros((len(labels), n_labels), dtype=np.int8)
    for i, ys in enumerate(labels):
        Y[i, ys] = 1
    return Y


def normalise(text: str) -> str:
    """Key for duplicate detection: NFKC, casefold, collapsed whitespace."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def duplicates_of(reference: list[str], texts: list[str]) -> np.ndarray:
    """Boolean mask: texts whose normalised form occurs in reference."""
    ref = {normalise(t) for t in reference}
    return np.array([normalise(t) in ref for t in texts], dtype=bool)
