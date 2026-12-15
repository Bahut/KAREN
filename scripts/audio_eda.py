"""Audio EDA on the downloaded corpora: stats.json plus figures in experiments/v0.3/eda/.
Run after `karen audio prepare` and `karen audio train` (needs the extraction cache). Uses real audio only."""

import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from karen.audio import datasets as ds, dsp, experiment as ex

cfg = ex.load_cfg("configs/audio.toml")
out, data, _ = ex._paths(cfg)
eda = out / "eda"
eda.mkdir(parents=True, exist_ok=True)
crema, rav_shared, rav = ex._load_rows(cfg)
exs = ex.extract(cfg, log=lambda *_: None)
split = json.loads((out / "splits" / "speaker_split.json").read_text())
where = {s: k for k, v in split.items() for s in v}
COL = dict(zip(ds.LABELS, plt.cm.tab10.colors))


def headers(rows):
    inf = [sf.info(r["path"]) for r in rows]
    return {"sample_rates": dict(Counter(i.samplerate for i in inf)), "channels": dict(Counter(i.channels for i in inf)),
            "subtypes": dict(Counter(i.subtype for i in inf)), "formats": dict(Counter(i.format for i in inf))}


def quality_stats(e, rows):
    q = [x for x in e["quality"] if x]
    arr = lambda k: np.array([x[k] for x in q])  # noqa: E731
    pct = lambda a: {"min": float(a.min()), "p5": float(np.percentile(a, 5)), "median": float(np.median(a)),
                     "p95": float(np.percentile(a, 95)), "max": float(a.max()), "mean": float(a.mean())}  # noqa: E731
    return {"n_decoded": len(q), "n_invalid": int((~e["ok"]).sum()), "invalid": e["errors"],
            "duration_s": pct(arr("duration_s")), "rms_dbfs": pct(arr("rms_dbfs")), "peak": pct(arr("peak")),
            "silence_fraction": pct(arr("silence_fraction")), "clipped_fraction": pct(arr("clipped_fraction")),
            "files_with_any_clipping": int((arr("clipped_fraction") > 0).sum()),
            "files_clipped_over_1pct": int((arr("clipped_fraction") > 0.01).sum()),
            "files_over_80pct_silent_frames": int((arr("silence_fraction") > 0.8).sum()),
            "longer_than_6s": int((arr("duration_s") >= 6.0).sum()),
            "dc_offset_abs_max": float(np.abs(arr("dc_offset")).max())}


stats = {"cremad": {"validation": json.loads((out / "dataset_validation.json").read_text())["cremad"],
                    "headers": headers(crema), **quality_stats(exs["cremad"], crema)},
         "ravdess": {"validation": json.loads((out / "dataset_validation.json").read_text())["ravdess"],
                     "headers": headers(rav), **quality_stats(exs["ravdess"], rav)}}
# per-emotion loudness and duration (does a simple level cue already separate emotions?)
for name, rows, e in (("cremad", crema, exs["cremad"]), ("ravdess", rav, exs["ravdess"])):
    per = {}
    for emo in sorted({r["emotion"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["emotion"] == emo and e["ok"][i]]
        per[emo] = {"n": len(idx), "duration_s_mean": float(np.mean([e["quality"][i]["duration_s"] for i in idx])),
                    "rms_dbfs_mean": float(np.mean([e["quality"][i]["rms_dbfs"] for i in idx]))}
    stats[name]["per_emotion"] = per
stats["cremad"]["demographics"] = {"sex": dict(Counter({r["speaker"]: r["sex"] for r in crema}.values())),
                                   "age_range": [min(int(r["age"]) for r in crema), max(int(r["age"]) for r in crema)]}
stats["cremad"]["intensity"] = dict(Counter(r["intensity"] for r in crema))
(eda / "stats.json").write_text(json.dumps(stats, indent=2))

# 1. class distribution
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
w = 0.27
for j, k in enumerate(("train", "val", "test")):
    c = Counter(r["emotion"] for r in crema if where[r["speaker"]] == k)
    ax[0].bar(np.arange(6) + (j - 1) * w, [c[e] for e in ds.LABELS], w, label=f"{k} ({len(split[k])} speakers)")
ax[0].set(xticks=range(6), xticklabels=ds.LABELS, ylabel="utterances", title="CREMA-D class distribution by speaker split")
ax[0].set_ylim(0, 1150)
ax[0].legend(loc="upper right", ncol=3, fontsize=8)
cr = Counter(r["emotion"] for r in rav)
ax[1].bar(range(len(cr)), [cr[e] for e in sorted(cr)], color=["#bbb" if e in ds.RAVDESS_EXCLUDED else "#4c78a8" for e in sorted(cr)])
ax[1].set(xticks=range(len(cr)), xticklabels=sorted(cr), ylabel="utterances", title="RAVDESS speech (grey = excluded, no CREMA-D class)")
plt.setp(ax[1].get_xticklabels(), rotation=30)
fig.tight_layout()
fig.savefig(eda / "class_distribution.png", dpi=130)

# 2. durations
fig, ax = plt.subplots(figsize=(7, 4))
for name, e in (("CREMA-D", exs["cremad"]), ("RAVDESS", exs["ravdess"])):
    ax.hist([x["duration_s"] for x in e["quality"] if x], bins=60, alpha=0.6, label=name, density=True)
ax.set(xlabel="duration (s)", ylabel="density", title="Recording duration (after decoding)")
ax.legend()
fig.tight_layout()
fig.savefig(eda / "duration_distribution.png", dpi=130)

# 3. level and silence vs emotion
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, (key, lab) in enumerate((("rms_dbfs", "RMS level (dBFS)"), ("silence_fraction", "fraction of frames below -50 dBFS"))):
    ax[k].boxplot([[x[key] for i, x in enumerate(exs["cremad"]["quality"]) if x and crema[i]["emotion"] == e] for e in ds.LABELS],
                  tick_labels=ds.LABELS, showfliers=False)
    ax[k].set(ylabel=lab, title=f"CREMA-D {lab.split(' (')[0]} by emotion")
fig.tight_layout()
fig.savefig(eda / "level_by_emotion.png", dpi=130)

# 4. example waveforms, spectra, MFCC and log-Mel: speaker 1001, sentence DFA, one clip per emotion
ex_rows = {r["emotion"]: r for r in crema if r["speaker"] == "1001" and r["sentence"] == "DFA"}
fig, ax = plt.subplots(6, 4, figsize=(17, 14))
for i, emo in enumerate(ds.LABELS):
    y, _ = dsp.read_audio(ex_rows[emo]["path"])
    L = dsp.log_mel(y)
    M = dsp.mfcc_from_logmel(L)
    t = np.arange(len(y)) / dsp.DEFAULT.sr
    ax[i, 0].plot(t, y, lw=0.4, color=COL[emo])
    ax[i, 0].set(ylabel=f"{emo}\namplitude", ylim=(-1, 1), xlim=(0, 3.5))
    X = np.abs(np.fft.rfft(y * np.hanning(len(y)))) / len(y)
    ax[i, 1].plot(np.fft.rfftfreq(len(y), 1 / dsp.DEFAULT.sr), 20 * np.log10(np.maximum(X, 1e-10)), lw=0.4, color=COL[emo])
    ax[i, 1].set(ylabel="magnitude (dB re 1)", ylim=(-110, -20))
    ax[i, 2].imshow(L, origin="lower", aspect="auto", extent=[0, len(y) / dsp.DEFAULT.sr, 0, 64], cmap="magma", vmin=-100, vmax=-20)
    ax[i, 2].set(ylabel="Mel band", xlim=(0, 3.5))
    lo, hi = np.percentile(M[1:], [2, 98])  # c0 (overall level) is omitted: it dominates the colour scale
    ax[i, 3].imshow(M[1:], origin="lower", aspect="auto", extent=[0, len(y) / dsp.DEFAULT.sr, 1, 20], cmap="coolwarm", vmin=lo, vmax=hi)
    ax[i, 3].set(ylabel="MFCC index (c0 omitted)", xlim=(0, 3.5))
for j, t_ in enumerate(("Waveform (time, s)", "Whole-clip spectrum (frequency, Hz)", "Log-Mel (time, s; dB)", "MFCC c1-c19 (time, s)")):
    ax[0, j].set_title(t_)
    ax[5, j].set_xlabel(("time (s)", "frequency (Hz)", "time (s)", "time (s)")[j])
fig.suptitle("CREMA-D, actor 1001, sentence DFA ('Don't forget a jacket'), one clip per emotion")
fig.tight_layout()
fig.savefig(eda / "examples_by_emotion.png", dpi=110)

# 5. mean spectrum per emotion over a random sample of training clips (whole-clip FFT)
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(8, 4.5))
for emo in ds.LABELS:
    idx = [i for i, r in enumerate(crema) if r["emotion"] == emo and where[r["speaker"]] == "train"]
    acc = []
    for i in rng.choice(idx, 60, replace=False):
        y, _ = dsp.read_audio(crema[i]["path"])
        Pxx = np.abs(np.fft.rfft(y[:32000] * np.hanning(len(y[:32000])), n=32768)) ** 2 / len(y) ** 2
        acc.append(Pxx)
    ax.plot(np.fft.rfftfreq(32768, 1 / 16000), 10 * np.log10(np.mean(acc, 0) + 1e-12), lw=0.6, label=emo, color=COL[emo])
ax.set(xlabel="frequency (Hz)", ylabel="mean power (dB re 1)", xlim=(0, 8000), title="CREMA-D mean spectrum per emotion (60 train clips each)")
ax.legend(ncol=3)
fig.tight_layout()
fig.savefig(eda / "mean_spectrum_by_emotion.png", dpi=130)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("n_decoded", "n_invalid", "duration_s", "headers", "files_with_any_clipping")}
                  for k, v in stats.items()}, indent=1))
