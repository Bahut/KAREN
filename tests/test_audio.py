"""v0.3.0 audio tests. Synthetic audio only: no dataset download, GPU, microphone or pretrained weights."""

import json
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("librosa")
pytest.importorskip("soundfile")
pytest.importorskip("torch")

import librosa  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from karen.audio import classical, cnn, datasets as ds, dsp, dsp_reference as ref, evaluate as ev, features, gpu, predict, record, resources  # noqa: E402

SR = 16000
CFG = dsp.DEFAULT


def tone(freq, seconds=0.7, amp=0.3, sr=SR, seed=0):
    t = np.arange(int(seconds * sr)) / sr
    rng = np.random.default_rng(seed)
    return (amp * np.sin(2 * np.pi * freq * t) + 0.01 * rng.standard_normal(len(t))).astype(np.float32)


# ---------- dataset parsing, splits, leakage ----------

def test_cremad_name_parsing():
    r = ds.parse_cremad_name("1001_DFA_ANG_XX.wav")
    assert (r["speaker"], r["emotion"], r["sentence"], r["intensity"]) == ("1001", "anger", "DFA", "unspecified")
    assert ds.parse_cremad_name("1091_IEO_HAP_HI.wav")["intensity"] == "high"
    for bad in ("1001_DFA_ANG.wav", "1001_DFA_XXX_XX.wav", "abc_DFA_ANG_XX.wav", "1001_DFA_ANG_ZZ.wav"):
        with pytest.raises(ValueError):
            ds.parse_cremad_name(bad)


def test_ravdess_name_parsing_and_exclusions():
    r = ds.parse_ravdess_name("03-01-05-02-01-02-12.wav")
    assert (r["speaker"], r["emotion"], r["intensity"], r["sex"]) == ("R12", "anger", "strong", "Female")
    with pytest.raises(ValueError):
        ds.parse_ravdess_name("02-01-05-02-01-02-12.wav")  # video modality
    with pytest.raises(ValueError):
        ds.parse_ravdess_name("03-01-09-01-01-01-01.wav")  # invalid emotion code
    rows = [ds.parse_ravdess_name(f"03-01-{e:02d}-01-01-01-01.wav") for e in range(1, 9)]
    kept, rep = ds.shared_subset(rows)
    assert {r["emotion"] for r in kept} == set(ds.LABELS) and len(kept) == 6
    assert rep["excluded"] == {"calm": 1, "surprise": 1}  # dropped, never remapped


def test_speaker_split_is_disjoint_deterministic_and_proportional():
    spk = [str(1000 + i) for i in range(91)]
    sex = {s: "Male" if i % 2 else "Female" for i, s in enumerate(spk)}
    a, b = ds.speaker_split(spk, seed=0, strata=sex), ds.speaker_split(spk, seed=0, strata=sex)
    assert a == b
    ds.assert_no_speaker_leakage(a)
    assert sum(len(v) for v in a.values()) == 91
    assert abs(len(a["train"]) / 91 - 0.70) < 0.04 and abs(len(a["test"]) / 91 - 0.15) < 0.04
    assert ds.speaker_split(spk, seed=1, strata=sex) != a


def test_leakage_detected():
    with pytest.raises(ValueError, match="both"):
        ds.assert_no_speaker_leakage({"train": ["1", "2"], "val": ["2"], "test": ["3"]})


def test_split_rows_keeps_speakers_together():
    rows = [{"speaker": s, "utt_id": f"{s}_{i}"} for s in "abcdef" for i in range(3)]
    split = ds.speaker_split(list("abcdef"), seed=0)
    parts = ds.split_rows(rows, split)
    for k, rs in parts.items():
        assert {r["speaker"] for r in rs} == set(split[k])


def test_manifest_validation(monkeypatch):
    rows = [{"utt_id": f"u{i}", "speaker": str(i % 3), "emotion": "anger", "sha256": f"h{i % 2}"} for i in range(6)]
    monkeypatch.setitem(ds.CREMAD_EXPECTED, "files", 6)
    monkeypatch.setitem(ds.CREMAD_EXPECTED, "actors", 3)
    assert ds.validate_manifest(rows, "cremad")["byte_identical_groups"] == 2
    with pytest.raises(ValueError, match="duplicate"):
        ds.validate_manifest(rows + [rows[0]], "cremad")
    with pytest.raises(ValueError, match="expected 6 files"):
        ds.validate_manifest(rows[:5], "cremad")


# ---------- decoding, resampling, invalid audio ----------

def test_decode_resample_and_mono(tmp_path):
    y = tone(440, 1.0, sr=44100)
    stereo = np.stack([y, y * 0.5], 1)
    p = tmp_path / "s.wav"
    sf.write(p, stereo, 44100)
    out, sr0 = dsp.read_audio(p)
    assert sr0 == 44100 and out.ndim == 1 and abs(len(out) - SR) <= 2
    assert out.dtype == np.float32 and np.isfinite(out).all()


def test_invalid_audio_is_rejected(tmp_path):
    (tmp_path / "empty.wav").write_bytes(b"")
    (tmp_path / "junk.wav").write_bytes(b"not audio at all" * 10)
    sf.write(tmp_path / "zeros.wav", np.zeros(SR, np.float32), SR)
    sf.write(tmp_path / "short.wav", tone(300, 0.03), SR)
    (tmp_path / "a.mp3").write_bytes(b"x")
    for name, msg in (("empty.wav", "decode"), ("junk.wav", "decode"), ("zeros.wav", "silent"), ("short.wav", "shorter"),
                      ("a.mp3", "unsupported"), ("missing.wav", "decode")):
        with pytest.raises(dsp.AudioError, match=msg):
            dsp.read_audio(tmp_path / name)
    with pytest.raises(dsp.AudioError, match="NaN"):
        dsp.prepare(np.array([0.1, np.nan] * 2000, np.float32), SR)
    with pytest.raises(dsp.AudioError, match="empty"):
        dsp.prepare(np.zeros(0, np.float32), SR)


def test_quality_flags_clipping_and_silence():
    y = np.concatenate([np.clip(tone(200, 0.5, amp=3.0), -1, 1), np.zeros(SR // 2, np.float32) + 1e-6])
    q = dsp.quality(y, SR)
    assert q["clipped_fraction"] > 0.1 and q["silence_fraction"] > 0.3 and q["peak"] <= 1.0


# ---------- DSP correctness ----------

def test_dft_and_fft_match_numpy():
    x = np.random.default_rng(0).standard_normal(256)
    assert np.allclose(ref.dft(x), np.fft.fft(x), atol=1e-8)
    assert np.allclose(ref.fft_radix2(x), np.fft.fft(x), atol=1e-8)
    with pytest.raises(ValueError):
        ref.fft_radix2(np.zeros(100))


def test_stft_mel_and_mfcc_match_librosa():
    x = tone(500, 0.5) + tone(1800, 0.5, amp=0.1)
    S = librosa.stft(x, n_fft=512, hop_length=160, win_length=400, window="hann")
    assert np.allclose(ref.stft(x), S, atol=1e-5)
    assert np.allclose(ref.mel_filterbank(), librosa.filters.mel(sr=SR, n_fft=512, n_mels=64, fmin=0, fmax=8000), atol=1e-7)
    M = librosa.feature.melspectrogram(S=np.abs(S) ** 2, sr=SR, n_fft=512, n_mels=64, fmax=8000)
    assert np.allclose(ref.mfcc(x), librosa.feature.mfcc(S=librosa.power_to_db(M), n_mfcc=20), atol=1e-2)


def test_log_mel_and_mfcc_dimensions():
    y = tone(300, 1.0)
    L = dsp.log_mel(y, CFG)
    assert L.shape == (64, 1 + len(y) // 160)
    assert dsp.mfcc_from_logmel(L, CFG).shape == (20, L.shape[1])
    d1, d2 = dsp.deltas(dsp.mfcc_from_logmel(L, CFG))
    assert d1.shape == d2.shape == (20, L.shape[1])


def test_log_mel_keeps_loudness():
    y = tone(300, 0.6, amp=0.1)
    gap = dsp.log_mel(2 * y, CFG).mean() - dsp.log_mel(y, CFG).mean()
    assert 5.5 < gap < 6.5  # 2x amplitude = +6.02 dB: no hidden per-clip normalisation


def test_very_short_clip_features_do_not_crash():
    tr = dsp.frame_features(tone(300, 0.11), CFG, pitch=False)
    names, vec = features.summarize(tr)
    assert vec.shape == (len(names),) and np.isfinite(vec).all()


def test_feature_groups_nest():
    names, _ = features.summarize(dsp.frame_features(tone(300, 0.5), CFG, pitch=True))
    sizes = [int(features.group_mask(names, g).sum()) for g in features.GROUPS]
    assert sizes == [40, 120, len(names)] and sizes[2] == 139
    with pytest.raises(ValueError):
        features.group_mask(names, "nope")


# ---------- classical pipeline, CNN, serialisation ----------

FREQS = [180, 320, 520, 800, 1200, 1700]


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    d = tmp_path_factory.mktemp("synth")
    rows = []
    for si in range(9):
        for ci, f in enumerate(FREQS):
            for k in range(2):
                p = d / f"s{si}_{ci}_{k}.wav"
                sf.write(p, tone(f * (1 + 0.02 * k), 0.5 + 0.1 * k, amp=0.1 + 0.03 * si, seed=si * 100 + ci * 10 + k), SR)
                rows.append({"utt_id": p.stem, "path": str(p), "speaker": f"S{si}", "emotion": ds.LABELS[ci], "sha256": p.stem})
    ex = features.extract_corpus(rows, "synth", CFG, pitch=False, n_jobs=1, cache_dir=d / "cache", log=lambda *_: None)
    return rows, ex, d


def _xy(rows, ex, speakers):
    idx = [i for i, r in enumerate(rows) if r["speaker"] in speakers]
    return idx, np.array([ds.LABELS.index(rows[i]["emotion"]) for i in idx])


def test_extraction_cache_is_reused(corpus):
    rows, ex, d = corpus
    again = features.extract_corpus(rows, "synth", CFG, pitch=False, n_jobs=1, cache_dir=d / "cache")
    assert again["cache"] == ex["cache"] and np.array_equal(again["vec"], ex["vec"]) and ex["ok"].all()


@pytest.fixture(scope="module")
def trained_classical(corpus):
    rows, ex, _ = corpus
    tr, ytr = _xy(rows, ex, {f"S{i}" for i in range(6)})
    va, yva = _xy(rows, ex, {"S6", "S7"})
    X = {"names": ex["names"], "train": ex["vec"][tr], "val": ex["vec"][va]}
    y = {"train": ytr, "val": yva}
    grid = {"dummy": [{}], "logreg": [{"C": 1.0}], "svm": [{"C": 10.0, "gamma": "scale"}],
            "rf": [{"n_estimators": 20, "max_depth": None, "min_samples_leaf": 1}]}
    res, best = classical.select(X, y, ds.LABELS, ("mfcc",), classical.MODELS, grid, log=lambda *_: None)
    return X, y, best, res


def test_classical_beats_dummy(trained_classical):
    _, _, best, _ = trained_classical
    assert best[("mfcc", "svm")]["val_macro_f1"] > best[("mfcc", "dummy")]["val_macro_f1"] + 0.3


def test_classical_scaler_fitted_on_train_only(trained_classical):
    X, y, best, _ = trained_classical
    m = classical.fit_final(best[("mfcc", "svm")], X, y, ds.LABELS, CFG)
    mask = features.group_mask(X["names"], "mfcc")
    assert np.allclose(m.pipeline[0].mean_, X["train"][:, mask].mean(0), atol=1e-4)


def test_classical_save_load_roundtrip(trained_classical, tmp_path):
    X, y, best, _ = trained_classical
    m = classical.fit_final(best[("mfcc", "logreg")], X, y, ds.LABELS, CFG)
    m.save(tmp_path / "m.joblib")
    m2 = classical.ClassicalAudioModel.load(tmp_path / "m.joblib")
    assert np.allclose(m.scores(X["val"]), m2.scores(X["val"]))
    assert np.allclose(m.scores(X["val"]).sum(1), 1.0)
    with pytest.raises(TypeError):
        import joblib
        joblib.dump({"x": 1}, tmp_path / "bad.joblib")
        classical.ClassicalAudioModel.load(tmp_path / "bad.joblib")


def test_cnn_shapes_loss_and_masking():
    net = cnn.SpeechCNN().eval()
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(64, 80)).astype(np.float32), rng.normal(size=(64, 160)).astype(np.float32)
    x, lens = cnn.collate([a, b], torch.device("cpu"))
    assert x.shape == (2, 1, 64, 160) and list(lens) == [80, 160]
    out = net(x, lens)
    assert out.shape == (2, 6) and torch.isfinite(out).all()
    alone, l1 = cnn.collate([a], torch.device("cpu"))
    # padded and unpadded evaluation of the same clip agree up to conv edge effects at the padding boundary
    assert torch.allclose(out[0], net(alone, l1)[0], atol=0.5)
    loss = torch.nn.CrossEntropyLoss()(out, torch.tensor([0, 3]))
    assert torch.isfinite(loss) and loss.item() > 0
    assert cnn.n_params(net) < 400_000


def test_class_weights():
    y = np.array([0] * 8 + [1] * 2)
    w = cnn.class_weights(y, 2, "balanced")
    assert w[1] > w[0] and cnn.class_weights(y, 2, "none") is None
    with pytest.raises(ValueError):
        cnn.class_weights(y, 2, "x")


def test_augmentation_is_bounded_and_reproducible():
    mel = np.random.default_rng(0).uniform(-80, -20, (64, 100)).astype(np.float32)
    cfg = {"gain_db": 3.0, "shift_frames": 5, "snr_db": [20, 40], "specaugment": True, "t_width": 10, "f_width": 4}
    a = cnn.augment(mel, np.random.default_rng(1), cfg)
    b = cnn.augment(mel, np.random.default_rng(1), cfg)
    assert a.shape == mel.shape and np.array_equal(a, b) and not np.array_equal(a, mel)
    assert abs(a.mean() - mel.mean()) < 6.0
    assert np.array_equal(cnn.augment(mel, np.random.default_rng(1), {}), mel)  # no config: untouched


@pytest.fixture(scope="module")
def tiny_mels(corpus):
    rows, ex, _ = corpus
    tr, ytr = _xy(rows, ex, {f"S{i}" for i in range(6)})
    va, yva = _xy(rows, ex, {"S6", "S7"})
    return ({"mels": [ex["logmel"][i] for i in tr], "y": ytr}, {"mels": [ex["logmel"][i] for i in va], "y": yva})


CNN_CFG = {"epochs": 3, "batch_size": 16, "lr": 5e-3, "patience": 5, "device": "cpu", "seed": 0, "amp": False,
           "arch": {"widths": (8, 16, 16, 16)}}


def test_cnn_trains_serialises_and_resumes(tiny_mels, tmp_path):
    tr, va = tiny_mels
    quiet = lambda *_: None  # noqa: E731
    full = cnn.train("t", tr, va, ds.LABELS, CFG.to_dict(), CNN_CFG, tmp_path / "a", tmp_path / "la", log=quiet)
    assert full["epochs_run"] == 3 and all(np.isfinite(h["train_loss"]) for h in full["history"])
    # a thermal stop during epoch 2 leaves the epoch-1 checkpoint; resuming finishes all 3 epochs
    calls = iter(range(100))

    def hot_after_first(): 
        return {"temp_c": 90.0 if next(calls) >= 1 else 50.0, "util_pct": 0, "vram_used_mb": 0, "vram_total_mb": 1, "power_w": 1, "throttle": 0}
    g = gpu.Guard(sampler=hot_after_first, sleep=lambda s: None)
    with pytest.raises(gpu.ThermalStop):
        cnn.train("t", tr, va, ds.LABELS, CFG.to_dict(), CNN_CFG, tmp_path / "b", tmp_path / "lb", guard=g, log=quiet)
    assert torch.load(tmp_path / "b" / "last.pt", weights_only=False)["state"]["epoch"] == 1
    resumed = cnn.train("t", tr, va, ds.LABELS, CFG.to_dict(), {**CNN_CFG, "resume": True}, tmp_path / "b", tmp_path / "lb", log=quiet)
    assert resumed["epochs_run"] == 3 and len(resumed["history"]) == 3
    assert np.isclose(resumed["history"][0]["val_macro_f1"], full["history"][0]["val_macro_f1"])  # same epoch-0 as the clean run
    m = cnn.CnnAudioModel.load(tmp_path / "a" / "best", "cpu")
    s = m.scores(va["mels"][:5])
    assert s.shape == (5, 6) and np.allclose(s.sum(1), 1.0)
    m2 = cnn.CnnAudioModel.load(tmp_path / "a" / "best", "cpu")
    assert np.allclose(s, m2.scores(va["mels"][:5]))
    assert (tmp_path / "a" / "best" / "weights.pt").exists()
    with pytest.raises(FileNotFoundError):
        cnn.CnnAudioModel.load(tmp_path / "nope")


# ---------- evaluation statistics ----------

def test_metrics_values():
    y = np.array([0, 0, 1, 1, 2, 2])
    m = ev.metrics(y, y, ["a", "b", "c"])
    assert m["accuracy"] == m["macro_f1"] == m["uar"] == 1.0
    p = np.array([0, 1, 1, 1, 2, 0])
    m = ev.metrics(y, p, ["a", "b", "c"])
    assert m["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]] and abs(m["accuracy"] - 4 / 6) < 1e-9
    assert m["per_class"]["b"]["support"] == 2


def test_speaker_bootstrap_resamples_whole_speakers():
    y = np.array([0, 1] * 12)
    spk = np.repeat(np.arange(6), 4)
    good = ev.bootstrap_ci(y, y, spk, ["a", "b"], n=200)
    assert good["accuracy"] == [1.0, 1.0] and good["n_speakers"] == 6
    p = y.copy()
    p[spk == 0] = 1 - p[spk == 0]  # speaker 0 always wrong
    ci = ev.bootstrap_ci(y, p, spk, ["a", "b"], n=500)["accuracy"]
    assert ci[0] < 5 / 6 < ci[1] + 0.2 and ci[0] <= ci[1]


def test_paired_bootstrap_identical_models_is_zero():
    y = np.array([0, 1, 2] * 8)
    spk = np.repeat(np.arange(8), 3)
    r = ev.paired_bootstrap(y, y, y, spk, ["a", "b", "c"], n=100)
    assert r["accuracy_diff"]["point"] == 0 and r["macro_f1_diff"]["ci95"] == [0.0, 0.0]
    worse = np.zeros_like(y)
    assert ev.paired_bootstrap(y, y, worse, spk, ["a", "b", "c"], n=100)["accuracy_diff"]["point"] > 0.5


# ---------- GPU thermal guard ----------

def _guard(temps, throttle=0, policy=None):
    seq = iter(temps)
    last = {"v": temps[-1]}

    def sampler():
        last["v"] = next(seq, last["v"])
        return {"temp_c": last["v"], "util_pct": 0, "vram_used_mb": 0, "vram_total_mb": 1, "power_w": 1, "throttle": throttle}
    return gpu.Guard(policy, sampler=sampler, sleep=lambda s: None)


def test_guard_pauses_then_resumes_and_stops():
    g = _guard([60, 80, 75, 69, 65])
    g.check()
    g.check()  # 80 >= pause: waits until <= resume (70)
    assert g.pauses == 1 and g.paused_s > 0
    with pytest.raises(gpu.ThermalStop):
        _guard([84]).check()
    g = _guard([60] * 3, throttle=0x40)  # hardware slowdown must persist for 3 consecutive readings
    g.check()
    g.check()
    with pytest.raises(gpu.ThermalStop, match="hardware"):
        g.check()
    g = _guard([60] * 5, throttle=0x24)  # SW flags only (always set on this laptop): ignored
    [g.check() for _ in range(5)]
    assert g.max_temp == 60


def test_guard_gives_up_if_gpu_never_cools():
    with pytest.raises(gpu.ThermalStop, match="cool"):
        _guard([80] * 1000, policy=gpu.ThermalPolicy(max_pause_s=20)).check()


# ---------- inference, CLI, microphone ----------

@pytest.fixture(scope="module")
def artifacts(corpus, trained_classical, tiny_mels, tmp_path_factory):
    X, y, best, _ = trained_classical
    root = tmp_path_factory.mktemp("models")
    for name in ("svm", "logreg"):
        classical.fit_final(best[("mfcc", name)], X, y, ds.LABELS, CFG).save(root / "classical" / f"{name}.joblib")
    (root / "classical" / "selected.txt").write_text("svm.joblib\n")
    tr, va = tiny_mels
    cnn.train("t", tr, va, ds.LABELS, CFG.to_dict(), {**CNN_CFG, "epochs": 1}, root / "cnn" / "t", root / "log", log=lambda *_: None)
    (root / "cnn" / "selected.txt").write_text("t/best\n")
    return root


def test_predict_offline_from_local_artifacts(artifacts, corpus, monkeypatch):
    monkeypatch.setattr(predict, "MODEL_DIR", artifacts)
    path = corpus[0][0]["path"]
    for name in ("svm", "cnn", "classical"):
        r = predict.predict_file(predict.load_model(name, "cpu"), path)
        assert r["predicted"] in ds.LABELS and abs(sum(r["scores"].values()) - 1) < 1e-2
        assert r["original_sr"] == SR == r["processing_sr"] and r["inference_ms"] >= 0 and "device" in r
        assert set(r["uncertainty"]) >= {"top1_score", "top1_minus_top2", "uncertain"}
    with pytest.raises(FileNotFoundError):
        predict.load_model("does-not-exist")


def test_predict_warns_on_clipped_and_quiet_audio(artifacts, monkeypatch):
    monkeypatch.setattr(predict, "MODEL_DIR", artifacts)
    m = predict.load_model("svm")
    loud = np.clip(tone(500, 0.6, amp=5.0), -1, 1)
    assert any("clipped" in w for w in predict.predict_waveform(m, loud, SR)["warnings"])
    quiet = np.concatenate([tone(500, 0.1), np.full(SR, 1e-6, np.float32)])
    assert any("near-silent" in w for w in predict.predict_waveform(m, quiet, SR)["warnings"])


def _cli(*args, cwd):
    return subprocess.run([sys.executable, "-m", "karen.cli", *args], capture_output=True, text=True, cwd=cwd)


def test_audio_cli_predict_and_errors(artifacts, corpus, tmp_path, monkeypatch):
    from karen import cli
    monkeypatch.setattr(predict, "MODEL_DIR", artifacts)
    path = corpus[0][0]["path"]
    import io
    from contextlib import redirect_stdout
    buf = io.StringIO()
    with redirect_stdout(buf):
        cli.main(["audio", "predict", path, "--model", "svm", "--json"])
    out = json.loads(buf.getvalue())
    assert out["predicted"] in ds.LABELS and out["model_version"].startswith("audio-svm")
    buf = io.StringIO()
    with redirect_stdout(buf):
        cli.main(["audio", "compare", path, "--models", "svm", "cnn", "--device", "cpu"])
    assert "--- svm" in buf.getvalue() and "--- cnn" in buf.getvalue()
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"junk")
    with pytest.raises(SystemExit, match="error"):
        cli.main(["audio", "predict", str(bad), "--model", "svm"])
    with pytest.raises(SystemExit, match="error"):
        cli.main(["audio", "predict", path, "--model", "nonexistent"])


def test_text_cli_still_registered():
    from karen import cli
    with pytest.raises(SystemExit) as e:
        cli.main(["--version"])
    assert e.value.code == 0


class FakeSD:
    class default:
        device = (0, 0)

    def __init__(self, fail=None, devices=(1,)):
        self.fail, self.devices, self.calls = fail, devices, 0

    def query_devices(self):
        return [{"max_input_channels": c} for c in self.devices]

    def rec(self, n, samplerate, channels, dtype, device):
        self.calls += 1
        if self.fail:
            raise self.fail
        return np.full((n, 1), 0.05, np.float32)

    def wait(self):
        pass


def test_record_uses_injected_device_and_is_bounded():
    sd = FakeSD()
    lines = []
    y = record.record(0.5, sd=sd, log=lines.append)
    assert y.shape == (8000,) and sd.calls == 1
    assert any("recording" in l for l in lines) and any("stopped" in l for l in lines)
    for d in (0, -1, record.MAX_SECONDS + 1):
        with pytest.raises(ValueError):
            record.record(d, sd=sd)
    assert sd.calls == 1  # invalid durations never reach the microphone


def test_record_handles_missing_microphone():
    class NoMic(FakeSD):
        class default:
            device = (-1, -1)
    with pytest.raises(record.MicrophoneError, match="no input device"):
        record.record(1, sd=NoMic(devices=(0, 0)))
    with pytest.raises(record.MicrophoneError, match="cannot record"):
        record.record(1, sd=FakeSD(fail=OSError("permission denied")))


def test_cli_record_never_opens_a_real_microphone(artifacts, monkeypatch, capsys):
    from karen import cli
    monkeypatch.setattr(predict, "MODEL_DIR", artifacts)
    monkeypatch.setattr(record, "record", lambda duration, **kw: tone(300, duration))
    cli.main(["audio", "record", "--duration", "1", "--model", "svm", "--json"])
    assert json.loads(capsys.readouterr().out)["input"] == "<microphone>"

    def boom(*a, **k):
        raise record.MicrophoneError("cannot record from the microphone: test")
    monkeypatch.setattr(record, "record", boom)
    with pytest.raises(SystemExit):
        cli.main(["audio", "record", "--model", "svm"])


# ---------- low-resource profile ----------

def test_resource_guard_stops_on_low_memory_and_pressure(monkeypatch):
    monkeypatch.setattr(resources, "meminfo_mb", lambda: {"available_mb": 500.0, "total_mb": 1.0, "swap_used_mb": 0.0})
    monkeypatch.setattr(resources, "psi_memory", lambda: {"some": 0.0, "full": 0.0})
    with pytest.raises(resources.ResourceStop, match="MemAvailable"):
        resources.ResourceGuard(min_available_mb=1000).check()
    monkeypatch.setattr(resources, "meminfo_mb", lambda: {"available_mb": 5000.0, "total_mb": 1.0, "swap_used_mb": 0.0})
    monkeypatch.setattr(resources, "psi_memory", lambda: {"some": 55.0, "full": 1.0})
    with pytest.raises(resources.ResourceStop, match="pressure"):
        resources.ResourceGuard(min_available_mb=1000, max_psi_some=20).check()
    monkeypatch.setattr(resources, "psi_memory", lambda: None)  # kernels without PSI: only the MemAvailable rule applies
    g = resources.ResourceGuard(min_available_mb=1000)
    g.check()
    assert g.summary()["min_available_mb_seen"] == 5000


def test_resource_log_is_written(tmp_path):
    import time
    g = resources.ResourceGuard(log_path=tmp_path / "r.csv", interval_s=0.05)
    g.start()
    time.sleep(0.3)
    g.stop()
    lines = (tmp_path / "r.csv").read_text().splitlines()
    assert lines[0].startswith("t_unix") and len(lines) >= 2


def test_thread_caps_are_applied():
    resources.apply_env_limits(2)
    import os
    assert all(os.environ[v] == "2" for v in resources.THREAD_VARS)


def test_extraction_resumes_from_shards_and_is_lazy(corpus, tmp_path):
    rows, ex, _ = corpus
    calls = {"n": 0}

    class Stop(Exception):
        pass

    class G:
        def check(self):
            calls["n"] += 1
            if calls["n"] == 3:
                raise Stop

    with pytest.raises(Stop):
        features.extract_corpus(rows, "r", CFG, pitch=False, cache_dir=tmp_path, log=lambda *_: None, guard=G(), shard_size=20)
    shards = list(tmp_path.glob("r_*.shards/*.npz"))
    assert len(shards) == 2 and not list(tmp_path.glob("r_*.npz"))  # two shards persisted, no final cache yet
    out = features.extract_corpus(rows, "r", CFG, pitch=False, cache_dir=tmp_path, log=lambda *_: None, shard_size=20)
    assert np.allclose(out["vec"], ex["vec"]) and out["ok"].all()
    assert not list(tmp_path.glob("r_*.shards"))  # shards removed after assembly
    assert isinstance(out["logmel"][0].base, np.memmap) or isinstance(out["logmel"][0], np.memmap)
    assert all(np.array_equal(a, b) for a, b in zip(out["logmel"], ex["logmel"]))


def test_legacy_npz_cache_is_split_for_memory_mapping(corpus, tmp_path):
    rows, ex, _ = corpus
    z = np.load(ex["cache"], allow_pickle=False)
    off = z["offsets"]
    legacy = tmp_path / "legacy.npz"
    np.savez(legacy, logmel=np.load(ex["cache"].replace(".npz", ".logmel.npy")), offsets=off)
    npy = features._logmel_path(legacy)
    assert npy.exists() and np.load(npy, mmap_mode="r").shape[1] == off[-1]


def test_streaming_norm_matches_concatenated():
    rng = np.random.default_rng(0)
    mels = [rng.normal(-50, 10, (64, n)).astype(np.float16) for n in (30, 70, 50)]
    cat = np.concatenate([m.astype(np.float64) for m in mels], axis=1)
    n = cnn.fit_norm(mels)
    assert np.allclose(n["mean"], cat.mean(1)) and np.allclose(n["std"], cat.std(1) + 1e-5, atol=1e-6)


def test_gradient_accumulation_trains(tiny_mels, tmp_path):
    tr, va = tiny_mels
    cfg = {**CNN_CFG, "batch_size": 4, "grad_accum": 4, "epochs": 2}
    r = cnn.train("acc", tr, va, ds.LABELS, CFG.to_dict(), cfg, tmp_path / "m", tmp_path / "l", log=lambda *_: None)
    assert r["batch_size"] == 4 and r["grad_accum"] == 4 and r["epochs_run"] == 2
    assert all(np.isfinite(h["train_loss"]) for h in r["history"])


def test_cnn_stops_on_resource_pressure(tiny_mels, tmp_path):
    tr, va = tiny_mels

    class Hot:
        min_seen_mb = 1.0

        def check(self):
            raise resources.ResourceStop("test pressure")

        def summary(self):
            return {}
    with pytest.raises(resources.ResourceStop):
        cnn.train("h", tr, va, ds.LABELS, CFG.to_dict(), CNN_CFG, tmp_path / "m", tmp_path / "l", log=lambda *_: None, rguard=Hot())


def test_extraction_stage_does_not_import_torch():
    code = "import sys; import karen.audio.experiment; sys.exit(1 if 'torch' in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
