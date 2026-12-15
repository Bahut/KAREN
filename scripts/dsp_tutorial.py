"""KAREN DSP walk-through: from the DFT definition to MFCCs, each step checked against a trusted library.

Run:  uv run --extra audio python scripts/dsp_tutorial.py [--plot experiments/v0.3/figures/dsp_tutorial.png]
Exits non-zero if any comparison exceeds its tolerance. The implementations live in karen/audio/dsp_reference.py
and are NOT used for inference.
"""

import argparse

import librosa
import numpy as np
import scipy.signal

from karen.audio import dsp_reference as R

SR = 16000
rng = np.random.default_rng(0)


def check(name, a, b, tol):
    err = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    print(f"  {name:42} max |difference| = {err:.2e}  (tolerance {tol:g})  {'ok' if err <= tol else 'FAIL'}")
    assert err <= tol, name


print("1. Sampling and Nyquist\n   A signal sampled at fs = 16 kHz can only represent frequencies below fs/2 = 8 kHz.")
n = np.arange(SR) / SR
alias = np.sin(2 * np.pi * 9000 * n)  # 9 kHz is above Nyquist
peak = np.argmax(np.abs(np.fft.rfft(alias))) * SR / len(alias)
print(f"   a 9000 Hz tone sampled at 16 kHz shows up at {peak:.0f} Hz (fs - 9000 = {SR - 9000}): aliasing")
assert abs(peak - 7000) < 1

print("2. DFT from the definition  X[k] = sum_n x[n] e^(-2 pi i k n / N)")
x = rng.standard_normal(512)
check("O(N^2) DFT vs numpy.fft.fft", R.dft(x), np.fft.fft(x), 1e-8)
check("radix-2 FFT (even/odd split) vs numpy", R.fft_radix2(x), np.fft.fft(x), 1e-8)
print("   cost: DFT needs N^2 = 262,144 multiplies for N = 512, the FFT about N log2 N = 4,608.")

print("3. Windowing: a tone between bins leaks; a Hann window trades main-lobe width for lower side lobes")
t = np.arange(512) / SR
tone = np.sin(2 * np.pi * 1015.6 * t)  # 1015.6 Hz falls between bins (spacing 31.25 Hz)
rect = np.abs(np.fft.rfft(tone))
hann = np.abs(np.fft.rfft(tone * R.hann(512)))
far = slice(40, None)  # bins far from the tone
print(f"   side-lobe level far from the tone: rectangular {20 * np.log10(rect[far].max() / rect.max()):.1f} dB, "
      f"Hann {20 * np.log10(hann[far].max() / hann.max()):.1f} dB")
check("Hann window vs scipy.signal.get_window", R.hann(400), scipy.signal.get_window("hann", 400), 1e-12)

print("4. STFT: frame (25 ms = 400 samples, hop 10 ms = 160), window, FFT of each frame (n_fft = 512)")
y = np.concatenate([np.sin(2 * np.pi * 300 * np.arange(8000) / SR), np.sin(2 * np.pi * 1200 * np.arange(8000) / SR)])
S = R.stft(y)
check("STFT vs librosa.stft", S, librosa.stft(y, n_fft=512, hop_length=160, win_length=400, window="hann"), 1e-5)
print(f"   shape {S.shape} = (257 frequency bins, {S.shape[1]} frames); bin spacing {SR / 512:.2f} Hz, frame step 10 ms")

print("5. Mel filter bank: triangles spaced evenly on the mel scale (fine resolution at low frequency)")
fb = R.mel_filterbank()
check("mel filter bank vs librosa.filters.mel", fb, librosa.filters.mel(sr=SR, n_fft=512, n_mels=64, fmin=0, fmax=8000), 1e-7)
centres = R.mel_to_hz(np.linspace(R.hz_to_mel(0), R.hz_to_mel(8000), 66))[1:-1]
print(f"   first centres {np.round(centres[:3]).astype(int)} Hz, last {np.round(centres[-3:]).astype(int)} Hz")

print("6. MFCC = DCT-II of the log mel power spectrum (decorrelates the 64 bands into 20 smooth cepstral coefficients)")
mel_pow = fb @ np.abs(S) ** 2
log_mel = R.power_db(mel_pow)
mf = R.dct2_ortho(64, 20) @ log_mel
lib = librosa.feature.mfcc(S=librosa.power_to_db(mel_pow), n_mfcc=20)
check("MFCC vs librosa.feature.mfcc", mf, lib, 1e-2)
C = R.dct2_ortho(64, 64)
check("DCT matrix orthonormal (C C^T = I)", C @ C.T, np.eye(64), 1e-10)

ap = argparse.ArgumentParser()
ap.add_argument("--plot")
a = ap.parse_args()
if a.plot:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    f = np.fft.rfftfreq(512, 1 / SR)
    ax[0].plot(f, 20 * np.log10(rect / rect.max() + 1e-9), label="rectangular", lw=0.8)
    ax[0].plot(f, 20 * np.log10(hann / hann.max() + 1e-9), label="Hann", lw=0.8)
    ax[0].set(xlabel="frequency (Hz)", ylabel="magnitude (dB re peak)", title="Window leakage (tone at 1015.6 Hz)", ylim=(-120, 3))
    ax[0].legend()
    for i in range(0, 64, 4):
        ax[1].plot(f, fb[i], lw=0.8)
    ax[1].set(xlabel="frequency (Hz)", ylabel="filter weight", title="Mel filters (every 4th of 64)")
    lo, hi = np.percentile(mf[1:], [2, 98])  # c0 (overall level) is omitted: it dominates the colour scale
    im = ax[2].imshow(mf[1:], origin="lower", aspect="auto", extent=[0, len(y) / SR, 1, 20], cmap="coolwarm", vmin=lo, vmax=hi)
    ax[2].set(xlabel="time (s)", ylabel="MFCC index (c0 omitted)", title="MFCC c1-c19 of a 300 Hz then 1200 Hz tone")
    fig.colorbar(im, ax=ax[2], label="value")
    fig.tight_layout()
    fig.savefig(a.plot, dpi=130)
    print(f"saved {a.plot}")
print("all comparisons passed")
