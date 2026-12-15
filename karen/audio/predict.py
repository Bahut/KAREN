"""Audio emotion inference for files and in-memory waveforms, with latency and uncertainty reporting."""

import time
from pathlib import Path

import numpy as np

from karen import __version__
from karen.audio import dsp, features
from karen.audio.dsp import DSPConfig

MODEL_DIR = Path("models/audio")
ALIASES = {"svm": "classical/svm.joblib", "logreg": "classical/logreg.joblib", "rf": "classical/rf.joblib",
           "dummy": "classical/dummy.joblib", "classical": "classical", "cnn": "cnn"}
NOTE = ("an estimate of the emotion expressed in the acoustic signal of (mostly acted) speech, "
        "not a measurement of how anyone feels")


def resolve(name) -> Path:
    p = Path(ALIASES.get(str(name), name))
    p = p if p.is_absolute() or p.exists() else MODEL_DIR / p
    if p.is_dir() and (p / "selected.txt").exists():
        p = p / (p / "selected.txt").read_text().strip()
    if not p.exists():
        raise FileNotFoundError(f"audio model {p} not found; run `karen audio train` first")
    return p


def load_model(name, device="cpu"):
    p = resolve(name)
    if p.is_dir():
        from karen.audio.cnn import CnnAudioModel
        return CnnAudioModel.load(p, device)
    from karen.audio.classical import ClassicalAudioModel
    return ClassicalAudioModel.load(p)


def model_input(model, y: np.ndarray, cfg: DSPConfig):
    """The model's own feature input for one waveform: the summary vector (classical) or the log-Mel (CNN)."""
    if model.kind == "cnn":
        return dsp.log_mel(y, cfg)
    names, vec = features.summarize(dsp.frame_features(y, cfg, pitch=any(n.startswith("f0_") for n in model.names)))
    if list(names) != list(model.names):
        raise RuntimeError("feature layout differs from the one the model was trained with")
    return vec


def uncertainty(p: np.ndarray) -> dict:
    """Heuristic indicators from the score vector only; scores are NOT calibrated probabilities."""
    s = np.sort(p)[::-1]
    h = float(-(p * np.log(np.maximum(p, 1e-12))).sum() / np.log(len(p)))
    margin = float(s[0] - s[1])
    return {"top1_score": float(s[0]), "top1_minus_top2": margin, "normalised_entropy": h,
            "uncertain": bool(margin < 0.15 or s[0] < 0.4),
            "rule": "uncertain if top1 < 0.40 or top1 - top2 < 0.15 (fixed heuristic, not calibrated)"}


def predict_waveform(model, y: np.ndarray, sr: int, source: str = "<memory>", decode_ms: float | None = None) -> dict:
    cfg = DSPConfig(**model.dsp_cfg) if isinstance(model.dsp_cfg, dict) else model.dsp_cfg
    t0 = time.perf_counter()
    yp, sr0 = dsp.prepare(y, sr, cfg, features.MAX_SECONDS)
    q = dsp.quality(yp, cfg.sr)
    x = model_input(model, yp, cfg)
    t1 = time.perf_counter()
    scores = model.scores(x[None] if model.kind == "classical" else [x])[0]
    t2 = time.perf_counter()
    k = int(scores.argmax())
    warn = []
    if q["clipped_fraction"] > 0.001:
        warn.append(f"{q['clipped_fraction']:.1%} of samples are clipped")
    if q["silence_fraction"] > 0.8:
        warn.append(f"{q['silence_fraction']:.0%} of frames are near-silent; prediction is unreliable")
    if q["duration_s"] < 0.5:
        warn.append("very short recording; prediction is unreliable")
    return {"input": source, "original_sr": sr0, "processing_sr": cfg.sr, "duration_s": q["duration_s"],
            "predicted": model.labels[k], "scores": {l: round(float(s), 4) for l, s in zip(model.labels, scores)},
            "score_type": model.score_type, "uncertainty": uncertainty(scores), "warnings": warn,
            "model_version": model.meta.get("name"), "karen_version": __version__,
            "decode_ms": None if decode_ms is None else round(decode_ms, 2),
            "feature_ms": round((t1 - t0) * 1000, 2), "inference_ms": round((t2 - t1) * 1000, 2),
            "device": str(getattr(model, "device", "cpu")), "note": NOTE}


def predict_file(model, path) -> dict:
    cfg = DSPConfig(**model.dsp_cfg) if isinstance(model.dsp_cfg, dict) else model.dsp_cfg
    t0 = time.perf_counter()
    y, sr0 = dsp.read_audio(path, DSPConfig(sr=cfg.sr))  # decode + resample once; prepare() below is then a no-op resample
    dec = (time.perf_counter() - t0) * 1000
    r = predict_waveform(model, y, cfg.sr, str(path), dec)
    r["original_sr"] = sr0
    return r
