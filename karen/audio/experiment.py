"""v0.3.0 experiment stages: prepare -> extract -> classical -> cnn -> evaluate. Each stage reads the previous
stage's artifacts, so an interrupted run resumes without repeating finished work."""

import json
import time
import tomllib
from pathlib import Path

import numpy as np

from karen.audio import classical, datasets as ds, features, gpu, resources
from karen.audio.dsp import DSPConfig
from karen.audio.evaluate import bootstrap_ci, metrics, paired_bootstrap

L2I = {n: i for i, n in enumerate(ds.LABELS)}


def load_cfg(path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def _dump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2))


def _paths(cfg):
    out = Path(cfg["experiment"]["output_dir"])
    return out, Path(cfg["experiment"]["data_dir"]), Path(cfg["experiment"]["model_dir"])


def resource_guard(cfg, name: str, use_gpu: bool = False) -> "resources.ResourceGuard":
    """Host-memory guard with a persistent CSV log (experiments/v0.3/resources_<stage>.csv)."""
    r = cfg.get("resources", {})
    resources.apply_runtime_limits(r.get("threads"))
    return resources.ResourceGuard(r.get("min_available_mb", 1200.0), r.get("max_psi_some", 20.0),
                                   _paths(cfg)[0] / f"resources_{name}.csv", r.get("interval_s", 5.0), gpu.sample if use_gpu else None,
                                   r.get("max_cpu_c", 92.0))


def dsp_cfg(cfg) -> DSPConfig:
    return DSPConfig(**cfg.get("dsp", {}))


# ----- stage 1: manifests, validation, speaker split -----

def prepare(cfg, log=print) -> dict:
    out, data, _ = _paths(cfg)
    crema = ds.build_cremad_manifest(data)
    rav = ds.build_ravdess_manifest(data)
    rep = {"cremad": ds.validate_manifest(crema, "cremad"), "ravdess": ds.validate_manifest(rav, "ravdess")}
    ds.write_manifest(crema, data / "cremad_manifest.csv")
    ds.write_manifest(rav, data / "ravdess_manifest.csv")
    shared, excl = ds.shared_subset(rav)
    rep["ravdess_shared"] = {**excl, "label_map": {"neutral": "neutral", "happiness": "happiness", "sadness": "sadness",
                                                   "anger": "anger", "fear": "fear", "disgust": "disgust"},
                             "excluded_reason": "calm and surprise have no CREMA-D class; they are dropped, not remapped"}
    sc = cfg["split"]
    sex = {r["speaker"]: r["sex"] for r in crema}
    split = ds.speaker_split([r["speaker"] for r in crema], tuple(sc["fractions"]), sc["seed"], sex)
    ds.assert_no_speaker_leakage(split)
    parts = ds.split_rows(crema, split)
    rep["split"] = {k: {"speakers": len(split[k]), "utterances": len(parts[k]),
                        "sex": {s: len({r["speaker"] for r in parts[k] if r["sex"] == s}) for s in ("Female", "Male")},
                        "classes": {e: sum(r["emotion"] == e for r in parts[k]) for e in ds.LABELS}} for k in split}
    # sentence/utterance overlap: every scripted sentence occurs in every split (text is not a split-independent cue)
    rep["sentences_per_split"] = {k: sorted({r["sentence"] for r in parts[k]}) for k in parts}
    _dump(split, out / "splits" / "speaker_split.json")
    with open(out / "splits" / "cremad_split.csv", "w") as f:
        f.write("utt_id,speaker,split,emotion,sentence,intensity\n")
        for k, rows in parts.items():
            for r in rows:
                f.write(f"{r['utt_id']},{r['speaker']},{k},{r['emotion']},{r['sentence']},{r['intensity']}\n")
    _dump(rep, out / "dataset_validation.json")
    log(json.dumps({k: v for k, v in rep.items() if k in ("cremad", "ravdess_shared")}, indent=1))
    return rep


def _load_rows(cfg):
    _, data, _ = _paths(cfg)
    crema = ds.read_manifest(data / "cremad_manifest.csv")
    rav = ds.read_manifest(data / "ravdess_manifest.csv")
    return crema, ds.shared_subset(rav)[0], rav


# ----- stage 2: single extraction pass per corpus -----

def extract(cfg, log=print) -> dict:
    out, _, _ = _paths(cfg)
    crema, rav_shared, rav = _load_rows(cfg)
    dc, pitch, jobs = dsp_cfg(cfg), cfg["features"].get("pitch", True), cfg["features"].get("n_jobs", 1)
    rg = resource_guard(cfg, "extract")
    rg.start()
    try:  # CPU only, in-process by default (n_jobs=1), shard-resumable; never imports torch
        res = {"cremad": features.extract_corpus(crema, "cremad", dc, pitch, jobs, log=log, guard=rg),
               "ravdess": features.extract_corpus(rav, "ravdess", dc, pitch, jobs, log=log, guard=rg)}
    finally:
        rg.stop()
    _dump({k: {"invalid": v["errors"], "n_ok": int(v["ok"].sum()), "timing": v["timing"],
               "cache": v["cache"], "cache_mb": round(Path(v["cache"]).stat().st_size / 2**20, 1)}
           for k, v in res.items()}, out / "extraction_summary.json")
    return res


def _subset(ex: dict, rows: list[dict], keep_rows: list[dict]):
    """Index arrays for the rows in keep_rows (by utt_id), dropping clips that failed validation."""
    pos = {u: i for i, u in enumerate(ex["utt_ids"])}
    idx = np.array([pos[r["utt_id"]] for r in keep_rows])
    idx = idx[ex["ok"][idx]]
    return idx


def _split_data(cfg, ex_c, crema):
    out = _paths(cfg)[0]
    split = json.loads((out / "splits" / "speaker_split.json").read_text())
    parts = ds.split_rows(crema, split)
    D = {}
    for k, rows in parts.items():
        idx = _subset(ex_c, crema, rows)
        by_id = {r["utt_id"]: r for r in crema}
        r = [by_id[ex_c["utt_ids"][i]] for i in idx]
        D[k] = {"idx": idx, "y": np.array([L2I[x["emotion"]] for x in r]), "speaker": np.array([x["speaker"] for x in r]),
                "rows": r}
    return D


# ----- stage 3: classical -----

def run_classical(cfg, log=print) -> dict:
    out, _, mdir = _paths(cfg)
    crema, _, _ = _load_rows(cfg)
    ex = extract(cfg, log)["cremad"]
    D = _split_data(cfg, ex, crema)
    X = {"names": ex["names"], "train": ex["vec"][D["train"]["idx"]], "val": ex["vec"][D["val"]["idx"]]}
    y = {"train": D["train"]["y"], "val": D["val"]["y"]}
    cc = cfg["classical"]
    t0 = time.perf_counter()
    results, best = classical.select(X, y, ds.LABELS, tuple(cc["groups"]), tuple(cc["models"]), seed=cfg["experiment"]["seed"], log=log)
    sel_time = time.perf_counter() - t0
    per_model = {}  # best group x hyperparameters per model type, by val macro F1
    for (g, m), r in best.items():
        if m not in per_model or r["val_macro_f1"] > per_model[m]["val_macro_f1"]:
            per_model[m] = r
    overall = max(per_model.values(), key=lambda r: r["val_macro_f1"])
    dcfg = dsp_cfg(cfg)
    for m, r in per_model.items():
        t0 = time.perf_counter()
        model = classical.fit_final(r, X, y, ds.LABELS, dcfg, cfg["experiment"]["seed"])
        model.meta["fit_s"] = round(time.perf_counter() - t0, 2)
        model.save(mdir / "classical" / f"{m}.joblib")
    (mdir / "classical" / "selected.txt").write_text(f"{overall['model']}.joblib\n")
    rep = {"selection_metric": "validation macro F1", "all_results": results,
           "best_per_group_model": {f"{g}/{m}": r for (g, m), r in best.items()},
           "best_per_model": per_model, "selected": overall, "selection_wall_s": round(sel_time, 1),
           "n_train": len(y["train"]), "n_val": len(y["val"])}
    _dump(rep, out / "classical_selection.json")
    log(f"selected classical: {overall['model']} / {overall['group']} {overall['params']} val macro F1 {overall['val_macro_f1']:.4f}")
    return rep


# ----- stage 4: CNN -----

def run_cnn(cfg, log=print, only: list[str] | None = None, resume=False, smoke=False, device: str | None = None) -> dict:
    from karen.audio import cnn  # lazy: torch is only imported for CNN stages
    out, _, mdir = _paths(cfg)
    crema, _, _ = _load_rows(cfg)
    ex = extract(cfg, log)["cremad"]
    D = _split_data(cfg, ex, crema)
    tr = {"mels": [ex["logmel"][i] for i in D["train"]["idx"]], "y": D["train"]["y"]}
    va = {"mels": [ex["logmel"][i] for i in D["val"]["idx"]], "y": D["val"]["y"]}
    if smoke:
        tr = {"mels": tr["mels"][:256], "y": tr["y"][:256]}
        va = {"mels": va["mels"][:128], "y": va["y"][:128]}
    cc = cfg["cnn"]
    pol = gpu.ThermalPolicy(**cfg.get("thermal", {}))
    tag = f"smoke_{device or cc.get('device', 'auto')}" if smoke else "cnn"
    on_gpu = (device or cc.get("device", "auto")) != "cpu"  # CPU runs make no NVIDIA/NVML calls at all
    guard = gpu.Guard(pol, out / f"gpu_{tag}.csv") if on_gpu else None
    rg = resource_guard(cfg, tag, on_gpu)
    results = []
    if guard:
        guard.start()
    rg.start()
    try:
        for run in cc["runs"]:
            if only and run["name"] not in only:
                continue
            rc = {**{k: v for k, v in cc.items() if k != "runs"}, **run, "seed": cfg["experiment"]["seed"], "resume": resume}
            if device:
                rc["device"] = device
            if smoke:
                rc["epochs"] = 2
            name = run["name"] + ("_smoke" if smoke else "")
            results.append(cnn.train(name, tr, va, ds.LABELS, dsp_cfg(cfg).to_dict(), rc,
                                     mdir / ("cnn_smoke" if smoke else "cnn") / name, out / "cnn", guard, log, rg))
    finally:
        if guard:
            guard.stop()
        rg.stop()
    if smoke:
        return {"runs": results, "gpu": guard.summary() if guard else None, "host": rg.summary()}
    winner = max(results, key=lambda r: r["best_val_macro_f1"])
    (mdir / "cnn" / "selected.txt").write_text(str(Path(winner["name"]) / "best") + "\n")
    rep = {"selection_metric": "validation macro F1", "selected": winner["name"], "runs": results, "gpu": guard.summary() if guard else None, "host": rg.summary()}
    _dump(rep, out / "cnn_summary.json")
    return rep


# ----- stage 5: frozen evaluation (internal test, external RAVDESS) -----

def _predict_all(model, ex, idx):
    if model.kind == "cnn":
        return model.scores([ex["logmel"][i] for i in idx])
    return model.scores(ex["vec"][idx])


def evaluate(cfg, log=print) -> dict:
    from karen.audio import cnn
    out, _, mdir = _paths(cfg)
    crema, rav_shared, rav = _load_rows(cfg)
    exs = extract(cfg, log)
    D = _split_data(cfg, exs["cremad"], crema)
    sel_c = json.loads((out / "classical_selection.json").read_text())
    sel_n = json.loads((out / "cnn_summary.json").read_text())
    frozen = {"classical": {m: {k: r[k] for k in ("group", "params", "val_macro_f1")} for m, r in sel_c["best_per_model"].items()},
              "classical_selected": sel_c["selected"]["model"], "cnn_runs": {r["name"]: r["best_val_macro_f1"] for r in sel_n["runs"]},
              "cnn_selected": sel_n["selected"]}
    _dump(frozen, out / "frozen_selection.json")  # written before any test-split prediction below
    models = {m: classical.ClassicalAudioModel.load(mdir / "classical" / f"{m}.joblib") for m in sel_c["best_per_model"]}
    for r in sel_n["runs"]:
        models[f"cnn_{r['name']}"] = cnn.CnnAudioModel.load(mdir / "cnn" / r["name"] / "best", "cpu")
    # RAVDESS shared-label subset
    ex_r = exs["ravdess"]
    pos = {u: i for i, u in enumerate(ex_r["utt_ids"])}
    ridx = np.array([pos[r["utt_id"]] for r in rav_shared])
    ridx = ridx[ex_r["ok"][ridx]]
    rby = {r["utt_id"]: r for r in rav_shared}
    rrows = [rby[ex_r["utt_ids"][i]] for i in ridx]
    ry, rspk = np.array([L2I[r["emotion"]] for r in rrows]), np.array([r["speaker"] for r in rrows])
    ti = D["test"]["idx"]
    rep, preds = {}, {}
    for name, m in models.items():
        S_t, S_r = _predict_all(m, exs["cremad"], ti), _predict_all(m, ex_r, ridx)
        p_t, p_r = S_t.argmax(1), S_r.argmax(1)
        preds[name] = {"test": p_t, "ravdess": p_r}
        t, r = metrics(D["test"]["y"], p_t, ds.LABELS), metrics(ry, p_r, ds.LABELS)
        t["ci95"] = bootstrap_ci(D["test"]["y"], p_t, D["test"]["speaker"], ds.LABELS)
        r["ci95"] = bootstrap_ci(ry, p_r, rspk, ds.LABELS)
        rep[name] = {"cremad_test": t, "ravdess_external": r, "meta": m.meta}
        log(f"{name:22} CREMA-D test macro F1 {t['macro_f1']:.4f} UAR {t['uar']:.4f} | RAVDESS macro F1 {r['macro_f1']:.4f} UAR {r['uar']:.4f}")
    best_c, best_n = f"{sel_c['selected']['model']}", f"cnn_{sel_n['selected']}"
    cmp_ = {"classical": best_c, "cnn": best_n,
            "cremad_test": paired_bootstrap(D["test"]["y"], preds[best_n]["test"], preds[best_c]["test"], D["test"]["speaker"], ds.LABELS),
            "ravdess": paired_bootstrap(ry, preds[best_n]["ravdess"], preds[best_c]["ravdess"], rspk, ds.LABELS)}
    # per-sentence accuracy of the selected models: do scripted sentences behave differently?
    sent = np.array([r["sentence"] for r in D["test"]["rows"]])
    cmp_["per_sentence_accuracy"] = {n: {s: float((preds[n]["test"][sent == s] == D["test"]["y"][sent == s]).mean())
                                         for s in sorted(set(sent))} for n in (best_c, best_n)}
    rep["_comparison"] = cmp_
    rep["_split_sizes"] = {"cremad_test": int(len(ti)), "ravdess_shared": int(len(ridx)),
                           "ravdess_excluded": sum(r["emotion"] in ds.RAVDESS_EXCLUDED for r in rav)}
    _dump(rep, out / "evaluation.json")
    np.savez(out / "predictions.npz", **{f"{n}_{k}": v for n, d in preds.items() for k, v in d.items()},
             y_test=D["test"]["y"], y_ravdess=ry, spk_test=D["test"]["speaker"], spk_ravdess=rspk)
    return rep
