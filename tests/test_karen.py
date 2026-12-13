import itertools
import json

import numpy as np
import pytest

from karen import cli, data
from karen.evaluation import calibration, metrics
from karen.models import KarenModel, apply_thresholds, best_threshold, build_features
from karen.preprocessing import mark_negation, preprocess


# --- data ---------------------------------------------------------------------------------

def test_read_split_and_validate(tiny_data):
    splits, labels = data.load(tiny_data)
    assert len(labels) == 28 and len(splits["train"]) == 600
    report = data.validate(splits, labels, expected_rows={"train": 600, "dev": 150, "test": 150})
    assert report["rows"]["dev"] == 150


@pytest.mark.parametrize("line", ["text\t99\tid1\n", "text\t\tid1\n", "only two\t1\n", "  \t1\tid1\n", "t\t1,1\tid\n"])
def test_read_split_rejects_bad_rows(tmp_path, line):
    p = tmp_path / "bad.tsv"
    p.write_text(line)
    with pytest.raises(ValueError):
        data.read_split(p, 28)


def test_validate_detects_id_leakage(tiny_data):
    splits, labels = data.load(tiny_data)
    splits["test"].ids[0] = splits["train"].ids[0]
    with pytest.raises(ValueError, match="leakage"):
        data.validate(splits, labels, expected_rows=None)


def test_checksum_mismatch_is_rejected(tiny_data, monkeypatch):
    monkeypatch.setitem(data.SHA256, "train.tsv", "0" * 64)
    with pytest.raises(RuntimeError, match="checksum"):
        data.load(tiny_data)


def test_binarize_keeps_multilabel():
    Y = data.binarize([[0, 27], [3]], 28)
    assert Y.shape == (2, 28) and Y[0, 0] == Y[0, 27] == Y[1, 3] == 1 and Y.sum() == 3


# --- preprocessing ------------------------------------------------------------------------

def test_minimal_preprocessing():
    assert preprocess("  Ｈｅｌｌｏ\n\tworld  ") == "Hello world"
    assert preprocess("I'm not ok!") == "I'm not ok!"  # minimal keeps punctuation and contractions


def test_extended_preprocessing():
    out = preprocess("I don’t like it, see https://x.com 😂", "extended")
    assert "do not NOT_like NOT_it ," in out
    assert "URL" in out and "emoji_face_with_tears_of_joy" in out
    assert mark_negation("never again. fine") == "never NOT_again . fine"
    with pytest.raises(ValueError):
        preprocess("x", "bogus")


# --- features and thresholds --------------------------------------------------------------

def test_vectorizer_vocabulary_comes_from_train_only():
    vec = build_features("word_12")
    vec.fit(["happy happy day", "sad sad day"])
    vec.transform(["zebraword zebraword"])
    assert "zebraword" not in vec.vocabulary_
    assert vec.transform(["zebraword"]).nnz == 0


def test_feature_union_is_sparse():
    X = build_features("word12_char25").fit_transform(["good good day", "bad bad day"] * 2)
    assert hasattr(X, "tocsr")


def test_best_threshold_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(50):
        s = rng.integers(0, 6, 25).astype(float)  # many ties on purpose
        y = rng.integers(0, 2, 25)
        if y.sum() == 0:
            continue
        thr, f1 = best_threshold(s, y)
        brute = max(2 * (y[s >= t]).sum() / ((s >= t).sum() + y.sum()) for t in np.unique(s))
        assert f1 == pytest.approx(brute)
        assert 2 * (y[s >= thr]).sum() / ((s >= thr).sum() + y.sum()) == pytest.approx(f1)


def test_apply_thresholds_fallback():
    S = np.array([[0.1, 0.2], [0.9, 0.1]])
    P, fb = apply_thresholds(S, np.array([0.5, 0.5]), fallback=True)
    assert P.tolist() == [[0, 1], [1, 0]] and fb.tolist() == [True, False]
    P, fb = apply_thresholds(S, np.array([0.5, 0.5]), fallback=False)
    assert P.tolist() == [[0, 0], [1, 0]] and not fb.any()


# --- evaluation ---------------------------------------------------------------------------

def test_metrics_and_calibration():
    Y = np.array([[1, 0], [0, 1]])
    m = metrics(Y, Y, ["a", "b"])
    assert m["micro_f1"] == m["macro_f1"] == m["subset_accuracy"] == 1.0 and m["hamming_loss"] == 0
    c = calibration(Y, Y.astype(float))
    assert c["brier"] == 0 and c["ece"] == 0
    with pytest.raises(ValueError):
        calibration(Y, np.array([[2.0, -1.0], [0.0, 0.0]]))


# --- training, serialisation, prediction --------------------------------------------------

def test_training_learns_and_beats_dummy(trained):
    summary, _ = trained
    best = summary["best_per_model"]
    assert set(best) == {"dummy", "nb", "logreg", "svm"}
    assert best["logreg"]["macro_f1"] > best["dummy"]["macro_f1"] + 0.3


def test_save_load_roundtrip(trained, tiny_data):
    summary, _ = trained
    path = summary["best_per_model"]["logreg"]["path"]
    a, b = KarenModel.load(path), KarenModel.load(path)
    texts = data.load(tiny_data)[0]["dev"].texts[:20]
    np.testing.assert_array_equal(a.scores(texts), b.scores(texts))
    assert a.score_type == "probability_uncalibrated"
    assert KarenModel.load(summary["best_per_model"]["svm"]["path"]).score_type == "decision_function"


def test_explain_output(trained):
    summary, _ = trained
    model = KarenModel.load(summary["best_per_model"]["logreg"]["path"])
    r = model.explain("kw15 really kw15 !")
    assert r["input"] == "kw15 really kw15 !"
    assert "gratitude" in [p["label"] for p in r["predicted"]]
    assert {"score_type", "uncertain", "model_version", "latency_ms"} <= r.keys()
    model.thresholds = model.thresholds + 1e9  # nothing can pass
    model.fallback = False
    r = model.explain("kw15")
    assert r["predicted"] == [] and r["uncertain"]
    for bad in ["", "   ", None]:
        with pytest.raises(ValueError):
            model.explain(bad)


def test_load_rejects_non_model(tmp_path):
    import joblib
    joblib.dump({"not": "a model"}, tmp_path / "x.joblib")
    with pytest.raises(TypeError):
        KarenModel.load(tmp_path / "x.joblib")


# --- CLI ----------------------------------------------------------------------------------

def test_cli_predict_and_evaluate(trained, tiny_data, tmp_path, capsys):
    _, out = trained
    cli.main(["predict", "kw15 thanks", "--model", str(out / "models"), "--json"])
    r = json.loads(capsys.readouterr().out)
    assert r["predicted"] and r["model_version"].startswith("tiny-")

    cli.main(["evaluate", "--model", str(out / "models"), "--split", "dev",
              "--data-dir", str(tiny_data), "--out", str(tmp_path / "rep.json"), "--errors", "3"])
    rep = json.loads((tmp_path / "rep.json").read_text())
    assert len(rep["errors"]) <= 3  # only misclassified examples qualify
    lo, hi = rep["ci95"]["macro_f1"]
    assert lo <= rep["macro_f1"] <= hi
    assert rep["split"] == "dev" and 0 <= rep["macro_f1"] <= 1 and rep["latency"]["batch_size"] == 150


def test_cli_missing_model_exits_cleanly(tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        cli.main(["predict", "hi", "--model", str(tmp_path)])


def test_cli_interactive(trained, monkeypatch, capsys):
    _, out = trained
    inputs = itertools.chain(["kw0 so"], [""])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    cli.main(["interactive", "--model", str(out / "models")])
    assert "admiration" in capsys.readouterr().out
