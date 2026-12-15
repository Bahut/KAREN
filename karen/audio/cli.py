"""`karen audio ...` subcommands. Heavy imports are deferred so the text CLI works without the audio extra."""

import json
import sys
from pathlib import Path

DEFAULT_CONFIG = "configs/audio.toml"


def _need_audio():
    try:
        import librosa  # noqa: F401
        import soundfile  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("audio commands need the extra: uv run --extra audio karen audio ...") from exc


def cmd_download(a):
    _need_audio()
    from karen.audio import datasets as ds
    if a.dataset in ("cremad", "all"):
        ds.download_cremad(a.data_dir)
    if a.dataset in ("ravdess", "all"):
        ds.download_ravdess(a.data_dir)


def cmd_prepare(a):
    _need_audio()
    from karen.audio import experiment as ex
    ex.prepare(ex.load_cfg(a.config))


def cmd_train(a):
    _need_audio()
    from karen.audio import experiment as ex
    cfg = ex.load_cfg(a.config)
    if a.stage in ("classical", "all"):
        ex.run_classical(cfg)
    if a.stage in ("cnn", "all"):
        r = ex.run_cnn(cfg, only=a.runs, resume=a.resume, smoke=a.smoke, device=a.train_device)
        print(json.dumps({"selected": r.get("selected"), "gpu": r.get("gpu")}, indent=2))


def cmd_evaluate(a):
    _need_audio()
    from karen.audio import experiment as ex
    ex.evaluate(ex.load_cfg(a.config))


def cmd_inspect(a):
    _need_audio()
    from karen.audio import dsp
    y, sr = dsp.read_audio(a.file, max_seconds=None)
    import soundfile as sf
    info = sf.info(a.file)
    q = dsp.quality(y, dsp.DEFAULT.sr)
    print(f"file: {a.file}\nformat: {info.format}/{info.subtype}  channels: {info.channels}  original sr: {sr} Hz")
    print(f"processing: mono, {dsp.DEFAULT.sr} Hz")
    for k in ("duration_s", "peak", "rms", "rms_dbfs", "dc_offset", "clipped_fraction", "silence_fraction"):
        print(f"  {k:17} {q[k]:.4f}")


def _print_prediction(r):
    print(f"input: {r['input']}\n  original sr: {r['original_sr']} Hz   processing sr: {r['processing_sr']} Hz   "
          f"duration: {r['duration_s']:.2f} s")
    print(f"predicted: {r['predicted']}")
    print(f"scores ({r['score_type']}, not calibrated probabilities):")
    for k, v in sorted(r["scores"].items(), key=lambda kv: -kv[1]):
        print(f"  {k:10} {v:.4f}")
    u = r["uncertainty"]
    print(f"uncertainty: top1 {u['top1_score']:.3f}, top1-top2 {u['top1_minus_top2']:.3f}, entropy {u['normalised_entropy']:.3f}"
          f" -> {'UNCERTAIN' if u['uncertain'] else 'not flagged'}")
    for w in r["warnings"]:
        print(f"warning: {w}")
    dec = "n/a" if r["decode_ms"] is None else f"{r['decode_ms']} ms"
    print(f"model: {r['model_version']} (karen {r['karen_version']})  device: {r['device']}  decode {dec}, "
          f"features {r['feature_ms']} ms, inference {r['inference_ms']} ms")
    print(f"note: {r['note']}.")


def cmd_predict(a):
    _need_audio()
    from karen.audio import predict
    model = predict.load_model(a.model, a.device)
    r = predict.predict_file(model, a.file)
    print(json.dumps(r, indent=2)) if a.json else _print_prediction(r)


def cmd_compare(a):
    _need_audio()
    from karen.audio import predict
    rs = {}
    for name in a.models:
        rs[name] = predict.predict_file(predict.load_model(name, a.device), a.file)
        print(f"--- {name}")
        _print_prediction(rs[name])
    preds = {n: r["predicted"] for n, r in rs.items()}
    print("--- comparison\n  " + ", ".join(f"{n}: {p}" for n, p in preds.items()))
    print("  agree" if len(set(preds.values())) == 1 else "  models disagree; scores are on different scales per model")


def cmd_record(a):
    _need_audio()
    from karen.audio import predict, record
    model = predict.load_model(a.model, a.device)
    y = record.record(a.duration, device=a.input_device)
    if a.save:
        import soundfile as sf
        sf.write(a.save, y, 16000)
        print(f"saved to {a.save}")
    r = predict.predict_waveform(model, y, 16000, "<microphone>")
    print(json.dumps(r, indent=2)) if a.json else _print_prediction(r)


def cmd_visualise(a):
    _need_audio()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from karen.audio import dsp
    y, sr0 = dsp.read_audio(a.file)
    cfg = dsp.DEFAULT
    L, M = dsp.log_mel(y, cfg), dsp.mfcc_from_logmel(dsp.log_mel(y, cfg), cfg)
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    t = np.arange(len(y)) / cfg.sr
    ax[0, 0].plot(t, y, lw=0.5)
    ax[0, 0].set(title="Waveform", xlabel="time (s)", ylabel="amplitude (full scale = 1)")
    X = np.abs(np.fft.rfft(y * np.hanning(len(y)))) / len(y)
    ax[0, 1].plot(np.fft.rfftfreq(len(y), 1 / cfg.sr), 20 * np.log10(np.maximum(X, 1e-10)), lw=0.5)
    ax[0, 1].set(title="Magnitude spectrum (whole clip, Hann)", xlabel="frequency (Hz)", ylabel="magnitude (dB re 1)")
    im = ax[1, 0].imshow(L, origin="lower", aspect="auto", extent=[0, len(y) / cfg.sr, 0, cfg.n_mels], cmap="magma")
    ax[1, 0].set(title="Log-Mel spectrogram", xlabel="time (s)", ylabel="Mel band")
    fig.colorbar(im, ax=ax[1, 0], label="dB (fixed reference, floor -100)")
    lo, hi = np.percentile(M[1:], [2, 98])  # c0 (overall level) dominates the colour scale, so it is omitted
    im = ax[1, 1].imshow(M[1:], origin="lower", aspect="auto", extent=[0, len(y) / cfg.sr, 1, cfg.n_mfcc], cmap="coolwarm",
                         vmin=lo, vmax=hi)
    ax[1, 1].set(title="MFCC c1-c19 (c0 omitted)", xlabel="time (s)", ylabel="coefficient index")
    fig.colorbar(im, ax=ax[1, 1], label="value")
    fig.tight_layout()
    out = a.out or f"{Path(a.file).stem}_viz.png"
    fig.savefig(out, dpi=130)
    print(f"saved {out}")


def cmd_benchmark(a):
    _need_audio()
    from karen.audio import benchmark
    rep = benchmark.run(a.config, a.n, a.warmup, a.cuda)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


def register(sub):
    p = sub.add_parser("audio", help="speech emotion recognition (needs the audio extra)")
    s = p.add_subparsers(dest="audio_cmd", required=True)

    d = s.add_parser("download", help="download and verify CREMA-D and RAVDESS speech")
    d.add_argument("--dataset", choices=["cremad", "ravdess", "all"], default="all")
    d.add_argument("--data-dir", type=Path, default=None)
    d.set_defaults(fn=cmd_download)

    for name, fn, h in (("prepare", cmd_prepare, "manifests, validation and speaker-independent split"),
                        ("evaluate", cmd_evaluate, "frozen held-out and external evaluation")):
        x = s.add_parser(name, help=h)
        x.add_argument("--config", default=DEFAULT_CONFIG)
        x.set_defaults(fn=fn)

    t = s.add_parser("train", help="feature extraction, classical selection and CNN training")
    t.add_argument("--config", default=DEFAULT_CONFIG)
    t.add_argument("--stage", choices=["classical", "cnn", "all"], default="all")
    t.add_argument("--runs", nargs="+", help="CNN runs to train (default: all in the config)")
    t.add_argument("--resume", action="store_true")
    t.add_argument("--train-device", choices=["cpu", "cuda"], help="override the CNN training device (smoke tests run cpu and cuda separately)")
    t.add_argument("--smoke", action="store_true", help="2-epoch GPU smoke test on a small subset")
    t.set_defaults(fn=cmd_train)

    i = s.add_parser("inspect", help="decode a file and print signal statistics")
    i.add_argument("file")
    i.set_defaults(fn=cmd_inspect)

    pr = s.add_parser("predict", help="predict the emotion in a recording")
    pr.add_argument("file")
    pr.add_argument("--model", default="cnn", help="svm, logreg, rf, dummy, classical, cnn, or a path")
    pr.add_argument("--json", action="store_true")
    c = s.add_parser("compare", help="run several models on one recording")
    c.add_argument("file")
    c.add_argument("--models", nargs="+", default=["svm", "cnn"])
    r = s.add_parser("record", help="record from the microphone once (explicit; nothing is saved by default)")
    r.add_argument("--duration", type=float, default=5.0)
    r.add_argument("--model", default="cnn")
    r.add_argument("--input-device", default=None)
    r.add_argument("--save", help="optional path to keep the recording (off by default)")
    r.add_argument("--json", action="store_true")
    for x, fn in ((pr, cmd_predict), (c, cmd_compare), (r, cmd_record)):
        x.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"], help="CNN device (default cpu; the model is tiny)")
        x.set_defaults(fn=fn)

    v = s.add_parser("visualise", help="waveform, spectrum, log-Mel and MFCC figure for a recording")
    v.add_argument("file")
    v.add_argument("--out")
    v.set_defaults(fn=cmd_visualise)

    b = s.add_parser("benchmark", help="latency, real-time factor and memory on held-out CREMA-D clips")
    b.add_argument("--config", default=DEFAULT_CONFIG)
    b.add_argument("--n", type=int, default=100)
    b.add_argument("--warmup", type=int, default=10)
    b.add_argument("--cuda", action="store_true", help="also benchmark the CNN on the GPU (off by default)")
    b.add_argument("--out")
    b.set_defaults(fn=cmd_benchmark)
    return p
