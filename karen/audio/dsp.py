"""Audio decoding, validation and acoustic feature extraction (production path, librosa/NumPy/SciPy).

Design choices that matter for emotion: no per-clip peak/RMS normalisation (loudness carries arousal), log-Mel
power uses a fixed reference (window-energy normalised, floored at db_floor) so absolute level survives, and
corpus statistics are fitted on training data only (see features.py / cnn.py).
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

SUPPORTED = {".wav", ".flac", ".ogg"}  # libsndfile formats; mp3 is not promised
MIN_SECONDS = 0.1


class AudioError(ValueError):
    """Unusable audio: unsupported, unreadable, empty, too short, non-finite or digitally silent."""


@dataclass(frozen=True)
class DSPConfig:
    sr: int = 16000
    n_fft: int = 512
    win_length: int = 400  # 25 ms
    hop_length: int = 160  # 10 ms
    n_mels: int = 64
    n_mfcc: int = 20
    fmin: float = 0.0
    fmax: float = 8000.0  # Nyquist at 16 kHz
    window: str = "hann"
    db_floor: float = -100.0  # dB floor for log-Mel power; also the value of digital silence

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT = DSPConfig()


def read_audio(path, cfg: DSPConfig = DEFAULT, max_seconds: float | None = None) -> tuple[np.ndarray, int]:
    """Decode to mono float32 at cfg.sr. Returns (waveform, original sampling rate). Raises AudioError."""
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED:
        raise AudioError(f"unsupported audio format {path.suffix!r}; use one of {sorted(SUPPORTED)}")
    try:
        y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as exc:  # corrupt header, truncated file, missing file
        raise AudioError(f"cannot decode {path}: {exc}") from exc
    return prepare(y.mean(1), sr, cfg, max_seconds)


def prepare(y: np.ndarray, sr: int, cfg: DSPConfig = DEFAULT, max_seconds: float | None = None):
    """Validate and resample an in-memory mono waveform (also used for microphone audio)."""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim != 1 or y.size == 0:
        raise AudioError("empty recording")
    if not np.isfinite(y).all():
        raise AudioError("recording contains NaN or infinite samples")
    if sr <= 0:
        raise AudioError(f"invalid sampling rate {sr}")
    if y.size / sr < MIN_SECONDS:
        raise AudioError(f"recording shorter than {MIN_SECONDS} s")
    if np.abs(y).max() == 0.0:
        raise AudioError("recording is digitally silent (all samples are zero)")
    if sr != cfg.sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=cfg.sr, res_type="soxr_hq")
    if max_seconds:
        y = y[: int(max_seconds * cfg.sr)]
    return y.astype(np.float32), sr


def quality(y: np.ndarray, sr: int, silence_db: float = -50.0, clip_level: float = 0.999) -> dict:
    """Signal statistics for EDA and for `karen audio inspect`."""
    rms_frames = librosa.feature.rms(y=y, frame_length=400, hop_length=160, center=True)[0]
    db = 20 * np.log10(np.maximum(rms_frames, 1e-10))
    peak = float(np.abs(y).max())
    return {"duration_s": round(len(y) / sr, 4), "samples": int(len(y)), "sr": int(sr),
            "peak": peak, "rms": float(np.sqrt(np.mean(y.astype(np.float64) ** 2))),
            "rms_dbfs": float(20 * np.log10(max(np.sqrt(np.mean(y.astype(np.float64) ** 2)), 1e-10))),
            "dc_offset": float(y.mean()),
            "clipped_fraction": float((np.abs(y) >= clip_level).mean()),
            "silence_fraction": float((db < silence_db).mean())}


def stft_power(y: np.ndarray, cfg: DSPConfig = DEFAULT) -> np.ndarray:
    S = librosa.stft(y, n_fft=cfg.n_fft, hop_length=cfg.hop_length, win_length=cfg.win_length, window=cfg.window,
                     center=True)
    return np.abs(S) ** 2


def log_mel(y: np.ndarray, cfg: DSPConfig = DEFAULT) -> np.ndarray:
    """(n_mels, frames) log-Mel power in dB with a fixed reference, floored at cfg.db_floor. No level normalisation."""
    M = librosa.feature.melspectrogram(S=stft_power(y, cfg), sr=cfg.sr, n_fft=cfg.n_fft, n_mels=cfg.n_mels,
                                       fmin=cfg.fmin, fmax=cfg.fmax)
    # divide by the window energy (sum(w)^2 / 4) so a sinusoid of amplitude A has STFT power A^2, independent of the window
    win = librosa.filters.get_window(cfg.window, cfg.win_length, fftbins=True)
    M = M / (np.sum(win) ** 2 / 4)
    return np.maximum(10 * np.log10(np.maximum(M, 1e-12)), cfg.db_floor).astype(np.float32)


def mfcc_from_logmel(L: np.ndarray, cfg: DSPConfig = DEFAULT) -> np.ndarray:
    return librosa.feature.mfcc(S=L, n_mfcc=cfg.n_mfcc, dct_type=2, norm="ortho").astype(np.float32)


def deltas(M: np.ndarray, width: int = 9) -> tuple[np.ndarray, np.ndarray]:
    """First and second temporal derivatives. width is shrunk to fit very short clips (must be odd, >= 3)."""
    width = min(width, M.shape[1] if M.shape[1] % 2 else M.shape[1] - 1)
    if width < 3:
        z = np.zeros_like(M)
        return z, z.copy()
    return (librosa.feature.delta(M, width=width, order=1, mode="interp"),
            librosa.feature.delta(M, width=width, order=2, mode="interp"))


def frame_features(y: np.ndarray, cfg: DSPConfig = DEFAULT, pitch: bool = True) -> dict:
    """Frame-level tracks used by the classical models. Every array has shape (k, frames)."""
    S = np.sqrt(stft_power(y, cfg))
    L = log_mel(y, cfg)
    mf = mfcc_from_logmel(L, cfg)
    d1, d2 = deltas(mf)
    out = {
        "mfcc": mf, "d_mfcc": d1, "dd_mfcc": d2,
        "rms": librosa.feature.rms(S=S, frame_length=cfg.n_fft, center=True),
        "zcr": librosa.feature.zero_crossing_rate(y, frame_length=cfg.win_length, hop_length=cfg.hop_length),
        "centroid": librosa.feature.spectral_centroid(S=S, sr=cfg.sr, n_fft=cfg.n_fft),
        "bandwidth": librosa.feature.spectral_bandwidth(S=S, sr=cfg.sr, n_fft=cfg.n_fft),
        "rolloff": librosa.feature.spectral_rolloff(S=S, sr=cfg.sr, n_fft=cfg.n_fft, roll_percent=0.85),
    }
    n = mf.shape[1]
    for k, v in out.items():  # zcr uses a different centring; make all tracks the same length
        out[k] = v[:, :n] if v.shape[1] >= n else np.pad(v, ((0, 0), (0, n - v.shape[1])), mode="edge")
    if pitch:
        f0, voiced, _ = librosa.pyin(y, fmin=65.0, fmax=500.0, sr=cfg.sr, frame_length=1024,
                                     hop_length=cfg.hop_length)
        f0 = np.where(voiced, f0, np.nan)[None, :n]
        out["f0"] = np.pad(f0, ((0, 0), (0, max(0, n - f0.shape[1]))), constant_values=np.nan)
    return out


def duration_frames(n_samples: int, cfg: DSPConfig = DEFAULT) -> int:
    return 1 + n_samples // cfg.hop_length
