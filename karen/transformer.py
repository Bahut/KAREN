"""DistilBERT multilabel emotion classifier: training, selection on dev, offline save/load.

Requires the `transformer` extra (torch, transformers). Train-only statistics (class weights) come from
the train split; checkpoints and thresholds are selected on dev; test is never read here.
"""

import json
import random
import resource
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_scheduler

from karen import __version__, data
from karen.evaluation import metrics
from karen.models import KarenModel, apply_thresholds, tune_thresholds

PRETRAINED = "distilbert/distilbert-base-cased"
REVISION = "6ea81172465e8b0ad3fddeed32b986cdcdcffcf0"  # Apache-2.0
META_FILE = "karen.json"
THRESHOLD_MODES = ("default", "global", "per_label")


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available (is the NVIDIA driver installed?)")
    return torch.device(name)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pos_weights(Y: np.ndarray, mode: str, cap: float) -> torch.Tensor | None:
    """BCE positive-class weights from TRAIN labels. sqrt: sqrt(neg/pos), clipped to [1, cap]."""
    if mode == "none":
        return None
    if mode != "sqrt":
        raise ValueError(f"unknown class weighting {mode!r}; expected 'none' or 'sqrt'")
    pos = Y.sum(0).astype(np.float64)
    if (pos == 0).any():
        raise ValueError("a label has no positive training example")
    return torch.tensor(np.clip(np.sqrt((len(Y) - pos) / pos), 1.0, cap), dtype=torch.float32)


def encode(tokenizer, texts, max_length: int, device):
    enc = tokenizer(list(texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    return {k: v.to(device) for k, v in enc.items()}


@torch.no_grad()
def logits_for(model, tokenizer, texts, max_length, batch_size, device, amp=False) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(texts), batch_size):
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            out.append(model(**encode(tokenizer, texts[i:i + batch_size], max_length, device)).logits.float().cpu())
    return torch.cat(out).numpy().astype(np.float64)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class TransformerModel:
    """Same prediction interface as KarenModel (scores, thresholds, fallback, labels, meta)."""

    score_type = "probability_uncalibrated"  # sigmoid outputs, not calibrated
    predict = KarenModel.predict
    explain = KarenModel.explain

    def __init__(self, model, tokenizer, thresholds, fallback, labels, meta, device="cpu", batch_size=64):
        self.model, self.tokenizer = model, tokenizer
        self.thresholds, self.fallback = np.asarray(thresholds, dtype=np.float64), fallback
        self.labels, self.meta = list(labels), meta
        self.device, self.batch_size = pick_device(device), batch_size
        self.model.to(self.device)

    def scores(self, texts) -> np.ndarray:
        return sigmoid(logits_for(self.model, self.tokenizer, list(texts), self.meta["max_length"],
                                  self.batch_size, self.device))

    def save(self, path):
        path = Path(path)
        self.model.save_pretrained(path)  # safetensors: no pickle
        self.tokenizer.save_pretrained(path)
        (path / META_FILE).write_text(json.dumps({"labels": self.labels, "thresholds": self.thresholds.tolist(),
                                                  "fallback": self.fallback, "meta": self.meta}, indent=2))

    @staticmethod
    def load(path, device="auto", batch_size=64) -> "TransformerModel":
        path = Path(path)
        if not (path / META_FILE).exists():
            raise FileNotFoundError(f"{path / META_FILE} not found; not a KAREN transformer model")
        m = json.loads((path / META_FILE).read_text())
        model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        return TransformerModel(model, tokenizer, m["thresholds"], m["fallback"], m["labels"], m["meta"],
                                device, batch_size)


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def gpu_util():
    try:
        return torch.cuda.utilization()  # needs pynvml; absent on CPU-only machines
    except Exception:
        return None


def evaluate_dev(logits, Y, labels, pos_weight=None) -> dict:
    """Dev loss (unweighted BCE, comparable across runs) and macro/micro F1 for each threshold mode."""
    loss = float(torch.nn.functional.binary_cross_entropy_with_logits(
        torch.tensor(logits), torch.tensor(Y, dtype=torch.float64)))
    S = sigmoid(logits)
    out = {"val_loss": loss, "modes": {}}
    for mode in THRESHOLD_MODES:
        thr = tune_thresholds(S, Y, mode)
        for fallback in (False, True):
            m = metrics(Y, apply_thresholds(S, thr, fallback)[0], labels)
            out["modes"][f"{mode}{'+fallback' if fallback else ''}"] = {
                "macro_f1": m["macro_f1"], "micro_f1": m["micro_f1"], "thresholds": thr.tolist(), "fallback": fallback}
    best = max(out["modes"], key=lambda k: out["modes"][k]["macro_f1"])
    out["best_mode"], out["macro_f1"], out["micro_f1"] = best, out["modes"][best]["macro_f1"], out["modes"][best]["micro_f1"]
    return out


def train_run(run: dict, exp: dict, splits, labels, log=print) -> dict:
    """One training run. Resumable at epoch granularity from <run_dir>/last.pt."""
    seed, device = exp.get("seed", 0), pick_device(exp.get("device", "auto"))
    run_dir = Path(exp["model_dir"]) / run["name"]  # checkpoints (git-ignored)
    log_dir = Path(exp["output_dir"]) / run["name"]  # logs (kept)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)

    train, dev = splits["train"], splits["dev"]
    tr_idx = np.random.default_rng(seed).permutation(len(train))[: exp.get("max_train_samples") or None]
    dev_n = exp.get("max_dev_samples") or len(dev)
    tr_texts = [train.texts[i] for i in tr_idx]
    Ytr = data.binarize([train.labels[i] for i in tr_idx], len(labels))
    dev_texts, Ydev = dev.texts[:dev_n], data.binarize(dev.labels[:dev_n], len(labels))

    pretrained, revision = exp.get("pretrained", PRETRAINED), exp.get("revision", REVISION)
    tokenizer = AutoTokenizer.from_pretrained(pretrained, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        pretrained, revision=revision, num_labels=len(labels), problem_type="multi_label_classification",
        id2label=dict(enumerate(labels)), label2id={n: i for i, n in enumerate(labels)}).to(device)

    pw = pos_weights(Ytr, run.get("class_weighting", "none"), run.get("weight_cap", 10.0))
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=None if pw is None else pw.to(device))
    bs, accum, max_len = exp["batch_size"], exp.get("grad_accum", 1), exp["max_length"]
    steps_per_epoch = -(-len(tr_texts) // (bs * accum))
    total_steps = min(steps_per_epoch * exp["epochs"], exp.get("max_steps") or 10**12)
    optim = torch.optim.AdamW(model.parameters(), lr=exp["lr"], weight_decay=exp.get("weight_decay", 0.01))
    sched = get_scheduler(exp.get("scheduler", "linear"), optim,
                          num_warmup_steps=int(exp.get("warmup_ratio", 0.1) * total_steps),
                          num_training_steps=total_steps)
    amp = exp.get("amp", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    state = {"epoch": 0, "step": 0, "best": -1.0, "bad_epochs": 0, "history": [], "train_s": 0.0}
    last = run_dir / "last.pt"
    if exp.get("resume") and last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)  # our own checkpoint file
        model.load_state_dict(ck["model"])
        optim.load_state_dict(ck["optim"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        log(f"[{run['name']}] resumed after epoch {state['epoch']}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    log_path = log_dir / "log.jsonl"
    while state["epoch"] < exp["epochs"] and state["step"] < total_steps and state["bad_epochs"] < exp.get("patience", 1):
        epoch, t0 = state["epoch"], time.perf_counter()
        order = np.random.default_rng(seed + epoch).permutation(len(tr_texts))  # resume-stable order
        model.train()
        running, n_micro = 0.0, 0
        for b, i in enumerate(range(0, len(order), bs)):
            idx = order[i:i + bs]
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(**encode(tokenizer, [tr_texts[j] for j in idx], max_len, device)).logits
            loss = loss_fn(logits.float(), torch.tensor(Ytr[idx], dtype=torch.float32, device=device))
            scaler.scale(loss / accum).backward()
            running, n_micro = running + loss.item(), n_micro + 1
            if (b + 1) % accum and i + bs < len(order):
                continue
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optim)
            scaler.update()
            optim.zero_grad(set_to_none=True)
            sched.step()
            state["step"] += 1
            if state["step"] % exp.get("log_every", 50) == 0 or state["step"] == total_steps:
                rec = {"type": "train", "epoch": epoch, "step": state["step"], "loss": running / n_micro,
                       "lr": sched.get_last_lr()[0], "gpu_util": gpu_util()}
                with open(log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                log(f"[{run['name']}] step {state['step']}/{total_steps} loss {rec['loss']:.4f} lr {rec['lr']:.2e}")
                running, n_micro = 0.0, 0
            if state["step"] >= total_steps:
                break
        state["train_s"] += time.perf_counter() - t0
        ev = evaluate_dev(logits_for(model, tokenizer, dev_texts, max_len, 2 * bs, device, amp), Ydev, labels)
        rec = {"type": "epoch", "epoch": epoch, "step": state["step"], "epoch_s": round(time.perf_counter() - t0, 1),
               "val_loss": ev["val_loss"], "best_mode": ev["best_mode"], "val_macro_f1": ev["macro_f1"],
               "val_micro_f1": ev["micro_f1"],
               "modes": {k: {"macro_f1": v["macro_f1"], "micro_f1": v["micro_f1"]} for k, v in ev["modes"].items()},
               "peak_vram_mb": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
               "peak_rss_mb": rss_mb()}
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        state["history"].append(rec)
        log(f"[{run['name']}] epoch {epoch} val_loss {ev['val_loss']:.4f} macro {ev['macro_f1']:.4f} "
            f"({ev['best_mode']}) micro {ev['micro_f1']:.4f}")
        if ev["macro_f1"] > state["best"]:
            state["best"], state["bad_epochs"] = ev["macro_f1"], 0
            mode = ev["modes"][ev["best_mode"]]
            meta = {"name": f"{exp['name']}-{run['name']}", "karen_version": __version__, "pretrained": pretrained,
                    "revision": revision, "max_length": max_len, "epoch": epoch, "threshold_mode": ev["best_mode"],
                    "dev_macro_f1": ev["macro_f1"], "dev_micro_f1": ev["micro_f1"], "run": run, "seed": seed,
                    "torch_version": torch.__version__}
            TransformerModel(model, tokenizer, mode["thresholds"], mode["fallback"], labels, meta, device.type
                             ).save(run_dir / "best")
        else:
            state["bad_epochs"] += 1
        state["epoch"] += 1
        torch.save({"model": model.state_dict(), "optim": optim.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "state": state}, last)
    return {"run": run["name"], "best_dev_macro_f1": state["best"], "train_s": round(state["train_s"], 1),
            "epochs_run": state["epoch"], "steps": state["step"], "history": state["history"],
            "best_dir": str(run_dir / "best"), "device": device.type}


def run(cfg: dict, splits=None, labels=None, log=print) -> dict:
    exp = cfg["experiment"]
    if splits is None:
        splits, labels = data.load(exp.get("data_dir"))
    results = [train_run(r, exp, splits, labels, log) for r in cfg["runs"]]
    winner = max(results, key=lambda r: r["best_dev_macro_f1"])
    out = Path(exp["output_dir"])
    (Path(exp["model_dir"]) / "selected.txt").write_text(str(Path(winner["run"]) / "best") + "\n")
    summary = {"selection": "max dev macro F1 over runs x epochs x threshold modes (+/- fallback)",
               "selected": winner["run"], "runs": results, "smoke": bool(exp.get("max_steps") or exp.get("max_train_samples"))}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
