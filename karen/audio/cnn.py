"""Compact CNN on log-Mel spectrograms: single-label multiclass (CrossEntropyLoss), masked pooling for variable
durations, training-only augmentation, validation-based checkpointing, resume, early stopping, thermal guard.

Normalisation statistics (per-mel-band mean/std over TRAIN frames) are global, so a loud clip stays louder than a
quiet one after normalisation.
"""

import json
import random
import resource
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from karen import __version__
from karen.audio import gpu
from karen.audio.evaluate import metrics


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return torch.device(name)


class SpeechCNN(nn.Module):
    """4 conv blocks (3x3 conv, BatchNorm, ReLU), 2x2 max-pool after the first three, frequency mean-pool, then
    masked mean+max pooling over time and a linear head. Input (B, 1, n_mels, T), lengths in frames (B,)."""

    DOWN = 8  # time downsampling factor of the conv stack

    def __init__(self, n_classes=6, widths=(32, 64, 128, 128), dropout=0.4, spatial_dropout=0.1):
        super().__init__()
        blocks, c_in = [], 1
        for i, w in enumerate(widths):
            blocks += [nn.Conv2d(c_in, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True)]
            if i < len(widths) - 1:
                blocks += [nn.MaxPool2d(2), nn.Dropout2d(spatial_dropout)]
            c_in = w
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * c_in, n_classes))

    def forward(self, x, lengths):
        h = self.features(x).mean(2)  # (B, C, T') mean over frequency
        valid = torch.clamp(lengths // self.DOWN, min=1)
        mask = (torch.arange(h.shape[2], device=h.device)[None, :] < valid[:, None])[:, None, :]
        mean = (h * mask).sum(2) / valid[:, None]
        mx = h.masked_fill(~mask, float("-inf")).max(2).values
        return self.head(torch.cat([mean, mx], 1))


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


# ----- data -----

def fit_norm(mels) -> dict:
    """Per-band mean/std over all TRAIN frames, accumulated clip by clip (no concatenated copy in memory)."""
    n, s1, s2 = 0, 0.0, 0.0
    for m in mels:
        x = np.asarray(m, dtype=np.float64)
        n, s1, s2 = n + x.shape[1], s1 + x.sum(1), s2 + (x ** 2).sum(1)
    mean = s1 / n
    return {"mean": mean.tolist(), "std": (np.sqrt(np.maximum(s2 / n - mean ** 2, 0.0)) + 1e-5).tolist()}


def normalise(mel: np.ndarray, norm: dict) -> np.ndarray:
    return (mel.astype(np.float32) - np.array(norm["mean"], np.float32)[:, None]) / np.array(norm["std"], np.float32)[:, None]


def augment(mel: np.ndarray, rng: np.random.Generator, cfg: dict, floor_db: float = -100.0) -> np.ndarray:
    """Bounded spectrogram-domain augmentation on RAW log-Mel (dB), applied to training clips only.
    gain: +-gain_db constant offset (moderate loudness change). shift: roll by up to +-shift_frames with the
    vacated edge filled with the floor. noise: add flat mel-power noise at a random SNR in [snr_lo, snr_hi] dB
    relative to the clip's mean power (spectrogram-domain approximation of background noise).
    specaugment: up to `t_masks` time and `f_masks` frequency masks of bounded width, filled with the clip mean."""
    m = mel.astype(np.float32).copy()
    if cfg.get("gain_db"):
        m += rng.uniform(-cfg["gain_db"], cfg["gain_db"])
    if cfg.get("shift_frames"):
        s = int(rng.integers(-cfg["shift_frames"], cfg["shift_frames"] + 1))
        if s:
            m = np.roll(m, s, axis=1)
            if s > 0:
                m[:, :s] = floor_db
            else:
                m[:, s:] = floor_db
    if cfg.get("snr_db"):
        lo, hi = cfg["snr_db"]
        power = 10 ** (m / 10)
        noise = power.mean() / 10 ** (rng.uniform(lo, hi) / 10)
        m = 10 * np.log10(power + noise)
    if cfg.get("specaugment"):
        fill = m.mean()
        for _ in range(cfg.get("t_masks", 2)):
            w = int(rng.integers(0, cfg.get("t_width", 20) + 1))
            if w and m.shape[1] > w:
                t0 = int(rng.integers(0, m.shape[1] - w))
                m[:, t0:t0 + w] = fill
        for _ in range(cfg.get("f_masks", 2)):
            w = int(rng.integers(0, cfg.get("f_width", 8) + 1))
            if w:
                f0 = int(rng.integers(0, m.shape[0] - w))
                m[f0:f0 + w, :] = fill
    return m


def collate(mels: list[np.ndarray], device) -> tuple[torch.Tensor, torch.Tensor]:
    lens = torch.tensor([m.shape[1] for m in mels])
    T = int(lens.max())
    x = np.zeros((len(mels), 1, mels[0].shape[0], T), np.float32)
    for i, m in enumerate(mels):
        x[i, 0, :, : m.shape[1]] = m
    return torch.from_numpy(x).to(device), lens.to(device)


@torch.no_grad()
def predict_logits(model, mels, norm, device, batch_size=64, amp=False) -> np.ndarray:
    model.eval()
    order = np.argsort([m.shape[1] for m in mels])  # length-sorted batches waste less padding
    out = np.zeros((len(mels), model.head[1].out_features), np.float64)
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        x, lens = collate([normalise(mels[j], norm) for j in idx], device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            out[idx] = model(x, lens).float().cpu().numpy()
    return out


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


# ----- model artifact -----

class CnnAudioModel:
    kind = "cnn"
    score_type = "softmax_probability_uncalibrated"

    def __init__(self, net, norm, labels, dsp_cfg, meta, device="cpu"):
        self.net, self.norm, self.labels, self.dsp_cfg, self.meta = net, norm, labels, dsp_cfg, meta
        self.device = pick_device(device)
        self.net.to(self.device).eval()

    def scores(self, mels: list[np.ndarray], batch_size=64) -> np.ndarray:
        return softmax(predict_logits(self.net, mels, self.norm, self.device, batch_size))

    def predict(self, mels) -> np.ndarray:
        return self.scores(mels).argmax(1)

    def save(self, dir_):
        d = Path(dir_)
        d.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.cpu() for k, v in self.net.state_dict().items()}, d / "weights.pt")
        (d / "karen_audio.json").write_text(json.dumps({"labels": self.labels, "norm": self.norm, "dsp": self.dsp_cfg,
                                                        "meta": self.meta}, indent=2))

    @staticmethod
    def load(dir_, device="auto") -> "CnnAudioModel":
        d = Path(dir_)
        if not (d / "karen_audio.json").exists():
            raise FileNotFoundError(f"{d / 'karen_audio.json'} not found; train with `karen audio train`")
        info = json.loads((d / "karen_audio.json").read_text())
        net = SpeechCNN(len(info["labels"]), **info["meta"].get("arch", {}))
        net.load_state_dict(torch.load(d / "weights.pt", map_location="cpu", weights_only=True))
        return CnnAudioModel(net, info["norm"], info["labels"], info["dsp"], info["meta"], device)


# ----- training -----

def class_weights(y: np.ndarray, n_classes: int, mode: str) -> torch.Tensor | None:
    if mode == "none":
        return None
    if mode != "balanced":
        raise ValueError(f"unknown class weighting {mode!r}; expected 'none' or 'balanced'")
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    return torch.tensor(len(y) / (n_classes * np.maximum(counts, 1)), dtype=torch.float32)


def train(name: str, tr: dict, va: dict, labels: list[str], dsp_cfg: dict, cfg: dict, out_dir: Path, log_dir: Path,
          guard: "gpu.Guard | None" = None, log=print, rguard=None) -> dict:
    """tr/va: {'mels': [raw log-Mel (n_mels, T) float16], 'y': int array}. Resumable at epoch granularity."""
    seed, device = cfg.get("seed", 0), pick_device(cfg.get("device", "auto"))
    out_dir, log_dir = Path(out_dir), Path(log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    norm = fit_norm(tr["mels"])
    arch = cfg.get("arch", {})
    net = SpeechCNN(len(labels), **arch).to(device)
    w = class_weights(tr["y"], len(labels), cfg.get("class_weighting", "none"))
    loss_fn = nn.CrossEntropyLoss(weight=None if w is None else w.to(device), label_smoothing=cfg.get("label_smoothing", 0.0))
    epochs, bs, accum = cfg["epochs"], cfg["batch_size"], cfg.get("grad_accum", 1)  # micro-batch bs, optimiser step every `accum`
    if device.type == "cuda" and cfg.get("vram_fraction"):
        torch.cuda.set_per_process_memory_fraction(float(cfg["vram_fraction"]))  # hard cap on this process's allocator
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 1e-2))
    steps_per_epoch = -(-(-(-len(tr["y"]) // bs)) // accum)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=epochs * steps_per_epoch + 2, pct_start=0.15)
    amp = cfg.get("amp", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    aug = cfg.get("augment") or {}
    state = {"epoch": 0, "best": -1.0, "bad": 0, "history": [], "train_s": 0.0}
    last, log_path = out_dir / "last.pt", log_dir / f"{name}_log.jsonl"
    if cfg.get("resume") and last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)  # our own checkpoint
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"]); state = ck["state"]
        log(f"[{name}] resumed after epoch {state['epoch']}")
    elif log_path.exists():
        log_path.unlink()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def save_last():
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "state": state}, last)

    patience = cfg.get("patience", 8)
    nonfinite = 0
    while state["epoch"] < epochs and state["bad"] < patience:
        ep, t0 = state["epoch"], time.perf_counter()
        rng = np.random.default_rng(seed * 1000 + ep)  # resume-stable shuffling and augmentation
        order = rng.permutation(len(tr["y"]))
        net.train()
        run_loss, n_b, pending = 0.0, 0, 0
        opt.zero_grad(set_to_none=True)
        try:
            for b, i in enumerate(range(0, len(order), bs)):
                idx = order[i:i + bs]
                mels = [augment(tr["mels"][j], rng, aug) if aug else tr["mels"][j] for j in idx]
                x, lens = collate([normalise(m, norm) for m in mels], device)
                y = torch.from_numpy(tr["y"][idx]).long().to(device)
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    logits = net(x, lens)
                loss = loss_fn(logits.float(), y)
                if not torch.isfinite(loss):
                    nonfinite += 1
                    opt.zero_grad(set_to_none=True)
                    pending = 0
                    if nonfinite > 5:  # last.pt still holds the last completed epoch
                        raise RuntimeError("non-finite loss repeatedly; stopping (resume from the last epoch checkpoint)")
                    continue
                scaler.scale(loss / accum).backward()
                pending += 1
                run_loss, n_b = run_loss + loss.item(), n_b + 1
                if pending == accum or i + bs >= len(order):
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                    pending = 0
                if b % 25 == 0:
                    if guard:
                        guard.check()  # ThermalStop propagates; last.pt holds the last completed epoch, so resume is exact
                    if rguard:
                        rguard.check()  # ResourceStop on host memory pressure
        except torch.cuda.OutOfMemoryError as exc:
            raise RuntimeError(f"CUDA out of memory with micro-batch {bs}; stopped (last epoch checkpoint kept): {exc}") from exc
        state["train_s"] += time.perf_counter() - t0
        logits = predict_logits(net, va["mels"], norm, device, amp=amp)
        pred = logits.argmax(1)
        m = metrics(va["y"], pred, labels)
        val_loss = float(nn.functional.cross_entropy(torch.tensor(logits), torch.from_numpy(va["y"]).long()))
        rec = {"epoch": ep, "train_loss": run_loss / max(n_b, 1), "val_loss": val_loss, "val_macro_f1": m["macro_f1"],
               "val_accuracy": m["accuracy"], "val_uar": m["uar"], "lr": sched.get_last_lr()[0],
               "epoch_s": round(time.perf_counter() - t0, 1),
               "peak_vram_mb": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
               "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
               "gpu_max_temp_c": guard.max_temp if guard else None,
               "host_min_available_mb": rguard.min_seen_mb if rguard else None}
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        state["history"].append(rec)
        log(f"[{name}] ep {ep:2d} loss {rec['train_loss']:.3f} val_loss {val_loss:.3f} val macro F1 {m['macro_f1']:.4f} "
            f"acc {m['accuracy']:.4f} ({rec['epoch_s']}s, {rec['gpu_max_temp_c']} C)")
        if m["macro_f1"] > state["best"]:
            state["best"], state["bad"] = m["macro_f1"], 0
            meta = {"name": f"audio-cnn-{name}", "karen_version": __version__, "epoch": ep, "val_macro_f1": m["macro_f1"],
                    "cfg": {k: v for k, v in cfg.items() if k != "resume"}, "arch": arch, "seed": seed,
                    "torch_version": torch.__version__, "n_params": n_params(net)}
            CnnAudioModel(net, norm, labels, dsp_cfg, meta, device.type).save(out_dir / "best")
        else:
            state["bad"] += 1
        state["epoch"] += 1
        save_last()
    return {"name": name, "best_val_macro_f1": state["best"], "epochs_run": state["epoch"], "train_s": round(state["train_s"], 1),
            "history": state["history"], "best_dir": str(out_dir / "best"), "device": device.type, "n_params": n_params(net),
            "peak_vram_mb": state["history"][-1]["peak_vram_mb"] if state["history"] else None,
            "gpu": guard.summary() if guard else None, "host": rguard.summary() if rguard else None,
            "batch_size": bs, "grad_accum": accum}
