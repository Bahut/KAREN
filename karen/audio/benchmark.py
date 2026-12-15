"""Inference benchmark on held-out CREMA-D test clips. Warm-up first; model loading is timed separately from warmed
latency. RAM is the process peak RSS (ru_maxrss), not system-wide usage."""

import json
import resource
import statistics
import time
from pathlib import Path

import numpy as np

from karen.audio import dsp, features, gpu, predict
from karen.audio import datasets as ds
from karen.audio.dsp import DSPConfig


def _pct(v, q):
    v = sorted(v)
    return round(v[min(len(v) - 1, int(q * len(v)))], 3)


def _rss_mb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def run(config_path, n=100, warmup=10, cuda=False) -> dict:
    import torch
    from karen.audio import experiment as ex
    cfg = ex.load_cfg(config_path)
    out, data, mdir = ex._paths(cfg)
    split = json.loads((out / "splits" / "speaker_split.json").read_text())
    rows = ds.split_rows(ds.read_manifest(data / "cremad_manifest.csv"), split)["test"]
    rng = np.random.default_rng(0)
    pick = [rows[i] for i in rng.permutation(len(rows))[: n + warmup]]
    dcfg = DSPConfig(**cfg.get("dsp", {}))
    rep = {"n": n, "warmup": warmup, "cpu_threads": __import__("os").cpu_count(), "dsp": dcfg.to_dict(),
           "cuda_measured": bool(cuda), "note": "latency is warmed, single-clip, in-process; load time is reported separately"}
    # decoding and audio duration
    dec, durs = [], []
    wavs = []
    for r in pick:
        t0 = time.perf_counter()
        y, sr0 = dsp.read_audio(r["path"], dcfg, features.MAX_SECONDS)
        dec.append((time.perf_counter() - t0) * 1000)
        wavs.append(y)
        durs.append(len(y) / dcfg.sr)
    rep["audio_seconds_mean"] = round(float(np.mean(durs)), 3)
    rep["decode_ms"] = {"median": round(statistics.median(dec[warmup:]), 3), "p95": _pct(dec[warmup:], 0.95)}
    guard = gpu.Guard(None, None)
    rep["models"] = {}
    for label, name, device in (("logreg_cpu", "logreg", "cpu"), ("svm_cpu", "svm", "cpu"), ("rf_cpu", "rf", "cpu"), ("cnn_cpu", "cnn", "cpu"),
                                ("cnn_cuda", "cnn", "cuda")):
        if device == "cuda" and not (cuda and torch.cuda.is_available()):
            continue  # CUDA is opt-in (--cuda)
        try:
            t0 = time.perf_counter()
            model = predict.load_model(name, device)
            load_ms = (time.perf_counter() - t0) * 1000
        except FileNotFoundError:
            continue
        path = predict.resolve(name)
        size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.is_dir() else path.stat().st_size
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        feat, inf, e2e = [], [], []
        for i, y in enumerate(wavs):
            t0 = time.perf_counter()
            x = predict.model_input(model, y, dcfg)
            t1 = time.perf_counter()
            s = model.scores(x[None] if model.kind == "classical" else [x])
            if device == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            if i >= warmup:
                feat.append((t1 - t0) * 1000), inf.append((t2 - t1) * 1000), e2e.append((t2 - t0) * 1000)
            if i % 20 == 0:
                guard.check() if device == "cuda" else None
        m = {"model_size_mb": round(size / 2**20, 2), "load_ms_cold": round(load_ms, 1),
             "feature_ms": {"median": round(statistics.median(feat), 3), "p95": _pct(feat, 0.95)},
             "inference_ms": {"median": round(statistics.median(inf), 3), "p95": _pct(inf, 0.95)},
             "end_to_end_ms": {"median": round(statistics.median(e2e), 3), "p95": _pct(e2e, 0.95)},
             "real_time_factor": round(statistics.mean(e2e) / 1000 / float(np.mean(durs[warmup:])), 4),
             "process_peak_rss_mb_so_far": _rss_mb()}
        if device == "cuda":
            m["peak_vram_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            s_ = gpu.sample()
            m["gpu_temp_c_end"] = s_["temp_c"] if s_ else None
        rep["models"][label] = m
    rep["gpu_max_temp_c"] = guard.max_temp or None
    rep["process_peak_rss_mb"] = _rss_mb()
    return rep
