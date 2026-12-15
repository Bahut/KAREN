"""Utterance-level acoustic feature vectors (classical models) and cached log-Mel spectrograms (CNN).

One deterministic extraction pass per dataset and DSP config writes a local cache (git-ignored). Feature groups
are column subsets of the single "full" vector, so no model or group triggers a second extraction.
"""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from karen.audio import dsp
from karen.audio.dsp import AudioError, DSPConfig

CACHE_DIR = Path("experiments/v0.3/cache")
GROUPS = ("mfcc", "mfcc_delta", "mfcc_spec_energy")
MAX_SECONDS = 6.0  # longest clip kept; the corpora are shorter (checked in EDA)


def _stats(prefix: str, a: np.ndarray, fns=("mean", "std")) -> tuple[list[str], list[float]]:
    names, vals = [], []
    for i, row in enumerate(a):
        for fn in fns:
            names.append(f"{prefix}{i}_{fn}" if len(a) > 1 else f"{prefix}_{fn}")
            vals.append(float(getattr(np, fn)(row)))
    return names, vals


def summarize(tr: dict) -> tuple[list[str], np.ndarray]:
    """Frame tracks -> fixed-length vector. Order defines the group masks (see group_mask)."""
    names, vals = [], []
    for key in ("mfcc", "d_mfcc", "dd_mfcc"):
        n, v = _stats(key, tr[key])
        names += n
        vals += v
    for key in ("rms", "zcr", "centroid", "bandwidth", "rolloff"):
        n, v = _stats(key, tr[key], ("mean", "std", "max"))
        names += n
        vals += v
    if "f0" in tr:  # pitch only over voiced frames; a clip with no voiced frames gets zeros plus voiced_fraction 0
        f0 = tr["f0"][0]
        ok = f0[~np.isnan(f0)]
        names += ["f0_mean", "f0_std", "f0_range", "f0_voiced_fraction"]
        vals += ([float(ok.mean()), float(ok.std()), float(np.percentile(ok, 95) - np.percentile(ok, 5)),
                  float(len(ok) / len(f0))] if len(ok) > 2 else [0.0, 0.0, 0.0, float(len(ok) / max(len(f0), 1))])
    return names, np.array(vals, dtype=np.float32)


def group_mask(names: list[str], group: str) -> np.ndarray:
    if group == "mfcc":
        return np.array([n.startswith("mfcc") for n in names])
    if group == "mfcc_delta":
        return np.array([n.startswith(("mfcc", "d_mfcc", "dd_mfcc")) for n in names])
    if group == "mfcc_spec_energy":
        return np.ones(len(names), bool)
    raise ValueError(f"unknown feature group {group!r}; expected one of {GROUPS}")


def extract_one(path: str, cfg: DSPConfig, pitch: bool = True) -> dict:
    """Decode and extract. Never raises: invalid audio is returned as {'error': ...} so one bad file cannot
    stop a corpus run."""
    try:
        t0 = time.perf_counter()
        y, sr0 = dsp.read_audio(path, cfg, max_seconds=MAX_SECONDS)
        t1 = time.perf_counter()
        L = dsp.log_mel(y, cfg)
        tr = dsp.frame_features(y, cfg, pitch=pitch)
        names, vec = summarize(tr)
        q = dsp.quality(y, cfg.sr)
        return {"vec": vec, "names": names, "logmel": L.astype(np.float16), "orig_sr": sr0, "quality": q,
                "decode_s": t1 - t0, "feature_s": time.perf_counter() - t1}
    except AudioError as exc:
        return {"error": str(exc)}


def cache_key(rows: list[dict], cfg: DSPConfig, pitch: bool) -> str:
    h = hashlib.sha256(json.dumps([cfg.to_dict(), pitch, MAX_SECONDS]).encode())
    for r in rows:
        h.update(r["sha256"].encode())
    return h.hexdigest()[:16]


def _save_atomic(path: Path, **arrays):
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def _extract_shard(rows, cfg, pitch, n_jobs) -> dict:
    if n_jobs > 1:
        res = Parallel(n_jobs=n_jobs, batch_size=4, max_nbytes="1M")(delayed(extract_one)(r["path"], cfg, pitch) for r in rows)
    else:
        res = [extract_one(r["path"], cfg, pitch) for r in rows]
    good = next((r for r in res if "error" not in r), None)
    n_mels, D = cfg.n_mels, len(good["names"]) if good else 0
    mels, off, q, err = [], [0], [], {}
    vec = np.zeros((len(rows), D), np.float32)
    for i, (r, row) in enumerate(zip(res, rows)):
        if "error" in r:
            err[row["utt_id"]] = r["error"]
            mels.append(np.zeros((n_mels, 0), np.float16))
            q.append(None)
        else:
            vec[i] = r["vec"]
            mels.append(r["logmel"])
            q.append({**r["quality"], "orig_sr": int(r["orig_sr"])})
        off.append(off[-1] + mels[-1].shape[1])
    return {"vec": vec, "names": np.array(good["names"] if good else []), "ok": np.array(["error" not in r for r in res]),
            "offsets": np.array(off), "logmel": np.concatenate(mels, axis=1), "quality": json.dumps(q),
            "errors": json.dumps(err), "decode_s": np.array([r.get("decode_s", np.nan) for r in res]),
            "feature_s": np.array([r.get("feature_s", np.nan) for r in res])}


def _assemble(shard_dir: Path, final: Path, n_rows: int, cfg: DSPConfig, wall_s: float):
    parts = [np.load(p, allow_pickle=False) for p in sorted(shard_dir.glob("*.npz")) if not p.name.endswith(".tmp.npz")]
    names = next(p["names"] for p in parts if len(p["names"]))
    vec = np.concatenate([p["vec"] if len(p["names"]) else np.zeros((len(p["ok"]), len(names)), np.float32) for p in parts])
    ok = np.concatenate([p["ok"] for p in parts])
    quality = sum((json.loads(str(p["quality"])) for p in parts), [])
    errors = {k: v for p in parts for k, v in json.loads(str(p["errors"])).items()}
    off, tot = [0], 0
    for p in parts:
        off += list(tot + p["offsets"][1:])
        tot += int(p["offsets"][-1])
    shapes = cfg.n_mels
    mm = np.lib.format.open_memmap(final.with_suffix(".logmel.npy"), mode="w+", dtype=np.float16, shape=(shapes, tot))
    pos = 0
    for p in parts:
        lm = p["logmel"]
        mm[:, pos:pos + lm.shape[1]] = lm
        pos += lm.shape[1]
    mm.flush()
    del mm
    dec = np.concatenate([p["decode_s"] for p in parts])
    fea = np.concatenate([p["feature_s"] for p in parts])
    timing = {"wall_s": round(wall_s, 1), "n": n_rows, "decode_ms_mean": float(np.nanmean(dec) * 1000),
              "feature_ms_mean": float(np.nanmean(fea) * 1000)}
    _save_atomic(final, vec=vec, names=names, ok=ok, offsets=np.array(off), orig_sr=np.array([q["orig_sr"] if q else 0 for q in quality]),
                 quality=json.dumps(quality), errors=json.dumps(errors), timing=json.dumps(timing))


def _logmel_path(final: Path) -> Path:
    """Spectrograms live in a separate .npy so they can be memory-mapped (npz members cannot)."""
    npy = final.with_suffix(".logmel.npy")
    if not npy.exists():  # caches written before v0.3 sharding keep the spectrograms inside the npz: split them out once
        with np.load(final, allow_pickle=False) as z:
            if "logmel" not in z.files:
                raise FileNotFoundError(f"{npy} missing and not stored in {final}")
            np.save(npy.with_suffix(".tmp.npy"), z["logmel"])
        npy.with_suffix(".tmp.npy").replace(npy)
    return npy


def extract_corpus(rows: list[dict], name: str, cfg: DSPConfig = dsp.DEFAULT, pitch: bool = True, n_jobs: int = 1,
                   cache_dir: Path = CACHE_DIR, log=print, guard=None, shard_size: int = 100) -> dict:
    """Disk-backed, resumable extraction. Clips are processed in shards that are written as they finish (a crash
    loses at most one shard); the final cache is assembled from the shards, spectrograms are memory-mapped.
    n_jobs=1 (default) runs in-process with no worker processes."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = cache_key(rows, cfg, pitch)
    final, shards = cache_dir / f"{name}_{key}.npz", cache_dir / f"{name}_{key}.shards"
    if not final.exists():
        shards.mkdir(exist_ok=True)
        t0 = time.perf_counter()
        for s in range(0, len(rows), shard_size):
            out = shards / f"{s:06d}.npz"
            if out.exists():
                continue
            if guard:
                guard.check()
            _save_atomic(out, **_extract_shard(rows[s:s + shard_size], cfg, pitch, n_jobs))
            if (s // shard_size) % 5 == 0:
                log(f"{name}: {min(s + shard_size, len(rows))}/{len(rows)} clips")
        _assemble(shards, final, len(rows), cfg, time.perf_counter() - t0)
        for p in shards.glob("*"):
            p.unlink()
        shards.rmdir()
        log(f"{name}: extracted {len(rows)} clips -> {final}")
    z = np.load(final, allow_pickle=False)
    off = z["offsets"]
    mm = np.load(_logmel_path(final), mmap_mode="r")
    return {"vec": z["vec"], "names": [str(n) for n in z["names"]], "ok": z["ok"], "orig_sr": z["orig_sr"],
            "logmel": [mm[:, off[i]:off[i + 1]] for i in range(len(rows))],  # views into the memory map: lazy
            "quality": json.loads(str(z["quality"])), "errors": json.loads(str(z["errors"])),
            "utt_ids": [r["utt_id"] for r in rows], "timing": json.loads(str(z["timing"])), "cache": str(final)}


class Standardizer:
    """Per-dimension z-scoring fitted on TRAIN features only."""

    def fit(self, X: np.ndarray):
        self.mean_, self.std_ = X.mean(0), X.std(0) + 1e-8
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_
