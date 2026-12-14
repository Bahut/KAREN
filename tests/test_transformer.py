import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers import DistilBertConfig, DistilBertForSequenceClassification, DistilBertTokenizerFast  # noqa: E402

from karen import cli, data  # noqa: E402
from karen.evaluation import paired_bootstrap  # noqa: E402
from karen.models import tune_thresholds  # noqa: E402
from karen.transformer import TransformerModel, encode, pos_weights  # noqa: E402

from conftest import LABELS  # noqa: E402

VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "the", "a", "so", "really", "!", "?", "not", "happy", "."]
VOCAB += [f"kw{i}" for i in range(28)]


@pytest.fixture(scope="session")
def tiny_pretrained(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny_bert")
    (d / "vocab.txt").write_text("\n".join(VOCAB) + "\n")
    tok = DistilBertTokenizerFast(vocab_file=str(d / "vocab.txt"), do_lower_case=False)
    torch.manual_seed(0)
    cfg = DistilBertConfig(vocab_size=len(VOCAB), dim=32, n_layers=1, n_heads=2, hidden_dim=64,
                           max_position_embeddings=64, num_labels=28)
    DistilBertForSequenceClassification(cfg).save_pretrained(d)
    tok.save_pretrained(d)
    return d


@pytest.fixture(scope="session")
def tiny_transformer(tiny_data, tiny_pretrained, tmp_path_factory):
    from karen.transformer import run
    out = tmp_path_factory.mktemp("tr")
    cfg = {"experiment": {"kind": "transformer", "name": "tiny", "pretrained": str(tiny_pretrained), "revision": None,
                          "seed": 0, "device": "cpu", "output_dir": str(out / "exp"), "model_dir": str(out / "models"),
                          "max_length": 16, "batch_size": 32, "grad_accum": 2, "lr": 5e-3, "epochs": 2, "patience": 2,
                          "log_every": 2, "data_dir": str(tiny_data)},
           "runs": [{"name": "unweighted", "class_weighting": "none"},
                    {"name": "sqrt_weighted", "class_weighting": "sqrt", "weight_cap": 10.0}]}
    return run(cfg, log=lambda *_: None), cfg, out


def test_tokenisation_keeps_punctuation_and_truncates(tiny_pretrained):
    tok = DistilBertTokenizerFast.from_pretrained(tiny_pretrained)
    enc = encode(tok, ["not happy !", "kw1 " * 40], 8, "cpu")
    assert enc["input_ids"].shape == (2, 8)
    assert tok.convert_tokens_to_ids("!") in enc["input_ids"][0].tolist()


def test_pos_weights_bounded_and_train_only():
    Y = data.binarize([[0], [0], [0], [1]] * 25 + [[0]] * 300, 2)
    w = pos_weights(Y, "sqrt", cap=3.0)
    assert w[0] == pytest.approx(1.0) and w[1] == pytest.approx(3.0)  # sqrt(399/25)=4 -> capped at 3
    assert pos_weights(Y, "none", 3.0) is None
    with pytest.raises(ValueError):
        pos_weights(np.zeros((4, 2), int), "sqrt", 3.0)
    with pytest.raises(ValueError):
        pos_weights(Y, "bogus", 3.0)


def test_weighted_bce_matches_formula():
    logits, y, w = torch.tensor([[0.3, -1.2]]), torch.tensor([[1.0, 0.0]]), torch.tensor([4.0, 2.0])
    got = torch.nn.BCEWithLogitsLoss(pos_weight=w)(logits, y)
    p = torch.sigmoid(logits)
    manual = -(w * y * torch.log(p) + (1 - y) * torch.log(1 - p)).mean()
    assert got.item() == pytest.approx(manual.item(), rel=1e-5)


def test_default_threshold_mode():
    assert tune_thresholds(np.zeros((3, 4)), np.zeros((3, 4)), "default").tolist() == [0.5] * 4


def test_training_runs_logs_and_selects(tiny_transformer):
    summary, cfg, out = tiny_transformer
    assert {r["run"] for r in summary["runs"]} == {"unweighted", "sqrt_weighted"}
    assert summary["smoke"] is False
    for r in summary["runs"]:
        assert r["epochs_run"] == 2 and r["device"] == "cpu"
        recs = [json.loads(line) for line in open(out / "exp" / r["run"] / "log.jsonl")]
        assert {"train", "epoch"} <= {x["type"] for x in recs}
        ep = [x for x in recs if x["type"] == "epoch"][0]
        assert {"default", "global", "per_label"} <= set(ep["modes"]) and ep["val_loss"] > 0
    best = out / "models" / (out / "models" / "selected.txt").read_text().strip()
    assert (best / "karen.json").exists() and (best / "model.safetensors").exists()


def test_resume_skips_completed_epochs(tiny_transformer, tiny_data):
    from karen.transformer import train_run
    summary, cfg, out = tiny_transformer
    exp = {**cfg["experiment"], "resume": True}
    splits, labels = data.load(tiny_data)
    r = train_run(cfg["runs"][0], exp, splits, labels, log=lambda *_: None)
    first = next(x for x in summary["runs"] if x["run"] == "unweighted")
    assert r["epochs_run"] == 2 and r["steps"] == first["steps"] and r["best_dev_macro_f1"] == first["best_dev_macro_f1"]


def test_save_load_offline_roundtrip(tiny_transformer, tiny_data):
    _, _, out = tiny_transformer
    path = out / "models" / (out / "models" / "selected.txt").read_text().strip()
    a, b = TransformerModel.load(path, "cpu"), TransformerModel.load(path, "cpu")
    texts = data.load(tiny_data)[0]["dev"].texts[:10]
    Sa = a.scores(texts)
    assert Sa.shape == (10, 28) and (Sa >= 0).all() and (Sa <= 1).all()
    np.testing.assert_allclose(Sa, b.scores(texts), rtol=1e-6)
    assert a.labels == LABELS and a.score_type == "probability_uncalibrated"
    r = a.explain("kw3 really")
    assert {"predicted", "score_type", "uncertain", "model_version", "latency_ms"} <= r.keys()
    for bad in ["", " ", None]:
        with pytest.raises(ValueError):
            a.explain(bad)
    with pytest.raises(FileNotFoundError):
        TransformerModel.load(out, "cpu")


def test_cli_model_selection_compare_evaluate_benchmark(tiny_transformer, trained, tiny_data, tmp_path, capsys):
    _, _, tout = tiny_transformer
    _, cout = trained
    tdir, svm = str(tout / "models"), str(cout / "models" / "svm.joblib")
    cli.main(["predict", "kw2 so", "--model", tdir, "--device", "cpu", "--json"])
    assert json.loads(capsys.readouterr().out)["model_version"].startswith("tiny-")
    cli.main(["compare", "kw2 so", "--models", svm, tdir, "--device", "cpu"])
    outp = capsys.readouterr().out
    assert "disagreement" in outp and "decision_function" in outp and "probability_uncalibrated" in outp
    rep_path = tmp_path / "rep.json"
    cli.main(["evaluate", "--model", tdir, "--split", "dev", "--data-dir", str(tiny_data), "--device", "cpu",
              "--baseline", svm, "--out", str(rep_path)])
    capsys.readouterr()
    rep = json.loads(rep_path.read_text())
    assert rep["train_dedup"]["n"] + rep["train_dedup"]["excluded"] == 150
    assert set(rep["vs_baseline"]["official"]) == {"macro_f1_diff", "micro_f1_diff"}
    cli.main(["benchmark", "--model", tdir, "--device", "cpu", "--n", "5", "--warmup", "2", "--batch-n", "40",
              "--data-dir", str(tiny_data)])
    bench = json.loads(capsys.readouterr().out)
    assert bench["device"] == "cpu" and bench["batch_texts_per_s"] > 0 and bench["model_size_mb"] > 0


def test_cli_aliases_and_missing_transformer(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for alias in ("svm", "transformer"):
        with pytest.raises(SystemExit, match="not found"):
            cli.main(["predict", "hi", "--model", alias])


def test_paired_bootstrap_and_dedup_mask():
    rng = np.random.default_rng(0)
    Y = rng.integers(0, 2, (200, 5))
    pb = paired_bootstrap(Y, Y, Y, n=50)
    assert pb["macro_f1_diff"]["point"] == 0 and pb["macro_f1_diff"]["ci95"] == [0.0, 0.0]
    better = paired_bootstrap(Y, Y, 1 - Y, n=50)
    assert better["micro_f1_diff"]["ci95"][0] > 0
    mask = data.duplicates_of(["I am  HAPPY", "x"], ["i am happy", "I am sad", "ｘ"])
    assert mask.tolist() == [True, False, True]
