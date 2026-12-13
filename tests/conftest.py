import random

import pytest

from karen import data

LABELS = ("admiration amusement anger annoyance approval caring confusion curiosity desire disappointment "
          "disapproval disgust embarrassment excitement fear gratitude grief joy love nervousness optimism "
          "pride realization relief remorse sadness surprise neutral").split()


def _rows(n, rng, prefix):
    rows = []
    for i in range(n):
        ys = sorted(rng.sample(range(28), rng.choice([1, 1, 2])))
        words = [f"kw{y}" for y in ys] + [rng.choice(["the", "a", "so", "really", "!", "?"]) for _ in range(4)]
        rng.shuffle(words)
        rows.append(f"{' '.join(words)}\t{','.join(map(str, ys))}\t{prefix}{i}\n")
    return rows


@pytest.fixture(scope="session")
def tiny_data(tmp_path_factory, monkeypatch_session):
    d = tmp_path_factory.mktemp("goemotions")
    rng = random.Random(0)
    (d / "emotions.txt").write_text("\n".join(LABELS) + "\n")
    for split, n in (("train", 600), ("dev", 150), ("test", 150)):
        (d / f"{split}.tsv").write_text("".join(_rows(n, rng, split)))
    monkeypatch_session.setattr(data, "SHA256", {n: data.sha256(d / n) for n in data.SHA256})
    return d


@pytest.fixture(scope="session")
def monkeypatch_session():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


@pytest.fixture(scope="session")
def trained(tiny_data, tmp_path_factory):
    from karen.train import run
    out = tmp_path_factory.mktemp("run")
    cfg = {
        "experiment": {"name": "tiny", "seed": 0, "n_jobs": 2, "output_dir": str(out / "exp"),
                       "model_dir": str(out / "models"), "data_dir": str(tiny_data)},
        "search": {"preprocessing": ["minimal"], "features": ["word_12"], "max_features": [0, 50],
                   "threshold_modes": ["global", "per_label"], "fallback": [False, True]},
        "models": {"dummy": {}, "nb": {"alpha": [0.1]}, "logreg": {"C": [4.0]}, "svm": {"C": [0.2]}},
    }
    return run(cfg, log=lambda *_: None), out
