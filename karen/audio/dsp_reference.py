"""Textbook NumPy implementations of the DSP chain, for teaching and for cross-checking the production path.

Not used for inference. Tests compare each function against NumPy/SciPy/librosa.
"""

import numpy as np


def dft(x: np.ndarray) -> np.ndarray:
    """X[k] = sum_n x[n] exp(-2*pi*i*k*n/N). O(N^2), straight from the definition."""
    x = np.asarray(x, dtype=np.complex128)
    N = len(x)
    n = np.arange(N)
    W = np.exp(-2j * np.pi * np.outer(n, n) / N)  # W[k, n]
    return W @ x


def fft_radix2(x: np.ndarray) -> np.ndarray:
    """Recursive Cooley-Tukey FFT (length must be a power of two). Splits into even and odd samples:
    X[k] = E[k] + w^k O[k], X[k+N/2] = E[k] - w^k O[k]."""
    x = np.asarray(x, dtype=np.complex128)
    N = len(x)
    if N & (N - 1):
        raise ValueError("length must be a power of two")
    if N == 1:
        return x
    even, odd = fft_radix2(x[0::2]), fft_radix2(x[1::2])
    tw = np.exp(-2j * np.pi * np.arange(N // 2) / N) * odd
    return np.concatenate([even + tw, even - tw])


def hann(n: int) -> np.ndarray:
    """Periodic Hann window (the form used for spectral analysis, equals scipy.signal.get_window('hann', n))."""
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)


def frame(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """Centred framing with zero padding (librosa >= 0.10 default for center=True). Returns (n_frames, n_fft)."""
    x = np.pad(x, n_fft // 2, mode="constant")
    n_frames = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    return x[idx]


def stft(x: np.ndarray, n_fft=512, win_length=400, hop=160) -> np.ndarray:
    """Complex STFT, shape (n_fft//2 + 1, n_frames). The window is zero-padded (centred) to n_fft."""
    w = np.zeros(n_fft)
    lo = (n_fft - win_length) // 2
    w[lo:lo + win_length] = hann(win_length)
    F = frame(np.asarray(x, dtype=np.float64), n_fft, hop) * w
    return np.stack([fft_radix2(f)[: n_fft // 2 + 1] for f in F], axis=1)


def hz_to_mel(f):
    """Slaney mel scale (linear below 1 kHz, logarithmic above), as in librosa's default."""
    f = np.asarray(f, dtype=np.float64)
    f_sp, min_log_hz = 200.0 / 3, 1000.0
    mel = f / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(f >= min_log_hz, min_log_hz / f_sp + np.log(np.maximum(f, 1e-9) / min_log_hz) / logstep, mel)


def mel_to_hz(m):
    m = np.asarray(m, dtype=np.float64)
    f_sp, min_log_mel = 200.0 / 3, 15.0
    logstep = np.log(6.4) / 27.0
    return np.where(m >= min_log_mel, 1000.0 * np.exp(logstep * (m - min_log_mel)), f_sp * m)


def mel_filterbank(sr=16000, n_fft=512, n_mels=64, fmin=0.0, fmax=8000.0) -> np.ndarray:
    """Triangular filters equally spaced on the mel scale, area-normalised (Slaney). Shape (n_mels, n_fft//2+1)."""
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    pts = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    fb = np.zeros((n_mels, len(freqs)))
    for i in range(n_mels):
        lo, mid, hi = pts[i], pts[i + 1], pts[i + 2]
        up, down = (freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)
        fb[i] = np.maximum(0, np.minimum(up, down)) * 2.0 / (hi - lo)
    return fb


def dct2_ortho(n_in: int, n_out: int) -> np.ndarray:
    """Orthonormal DCT-II matrix: C[k, n] = s_k * sqrt(2/N) * cos(pi*(n + 0.5)*k/N), s_0 = 1/sqrt(2)."""
    n, k = np.arange(n_in), np.arange(n_out)[:, None]
    C = np.sqrt(2.0 / n_in) * np.cos(np.pi * (n + 0.5) * k / n_in)
    C[0] *= 1 / np.sqrt(2)
    return C


def power_db(x, amin=1e-10, top_db=80.0):
    """10*log10 of power, floored `top_db` below the maximum (librosa power_to_db with ref=1)."""
    db = 10 * np.log10(np.maximum(amin, x))
    return np.maximum(db, db.max() - top_db)


def mfcc(x, sr=16000, n_fft=512, win_length=400, hop=160, n_mels=64, n_mfcc=20, fmax=8000.0) -> np.ndarray:
    """MFCC = DCT-II of the log-Mel power spectrum. Shape (n_mfcc, frames)."""
    P = np.abs(stft(x, n_fft, win_length, hop)) ** 2
    mel = mel_filterbank(sr, n_fft, n_mels, 0.0, fmax) @ P
    return dct2_ortho(n_mels, n_mfcc) @ power_db(mel)
