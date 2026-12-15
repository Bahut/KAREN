"""CREMA-D (primary) and RAVDESS speech (external) acquisition, manifests, validation and speaker splits.

Only audio and small metadata files are fetched. Raw audio lives under data/ (git-ignored).
CREMA-D: Cao et al. 2014, ODbL-1.0 / DbCL-1.0. RAVDESS: Livingstone & Russo 2018, CC BY-NC-SA 4.0.
"""

import csv
import hashlib
import json
import os
import re
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

CREMAD_COMMIT = "1658cd342dff90010aa843eaeebd53610a08b1dc"  # master on 2025-03-21
CREMAD_RAW = f"https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/{CREMAD_COMMIT}/"
CREMAD_MEDIA = f"https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/{CREMAD_COMMIT}/"
CREMAD_WAV_TREE_SHA = "387d831b"  # AudioWAV directory at the pinned commit (prefix of the tree sha)
CREMAD_EXPECTED = {"files": 7442, "actors": 91}

RAVDESS_URL = "https://zenodo.org/api/records/1188976/files/Audio_Speech_Actors_01-24.zip/content"
RAVDESS_ZIP = "Audio_Speech_Actors_01-24.zip"
RAVDESS_SIZE = 208468073
RAVDESS_MD5 = "bc696df654c87fed845eb13823edef8a"  # from the Zenodo record 1188976 (v1.0.0)
RAVDESS_EXPECTED = {"files": 1440, "actors": 24}

# CREMA-D filename: <actor>_<sentence>_<emotion>_<intensity>.wav
CREMAD_EMOTIONS = {"ANG": "anger", "DIS": "disgust", "FEA": "fear", "HAP": "happiness", "NEU": "neutral",
                   "SAD": "sadness"}
CREMAD_INTENSITY = {"XX": "unspecified", "LO": "low", "MD": "medium", "HI": "high"}
# RAVDESS filename: modality-channel-emotion-intensity-statement-repetition-actor.wav
RAVDESS_EMOTIONS = {1: "neutral", 2: "calm", 3: "happiness", 4: "sadness", 5: "anger", 6: "fear", 7: "disgust",
                    8: "surprise"}
RAVDESS_INTENSITY = {1: "normal", 2: "strong"}
# Shared label space. RAVDESS calm and surprise have no CREMA-D counterpart and are excluded, never remapped.
LABELS = ["anger", "disgust", "fear", "happiness", "neutral", "sadness"]
RAVDESS_EXCLUDED = ("calm", "surprise")
FIELDS = ["utt_id", "dataset", "path", "speaker", "emotion", "intensity", "sentence", "sex", "age", "sha256"]


def data_root() -> Path:
    return Path(os.environ.get("KAREN_AUDIO_DIR", "data/audio"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5()  # integrity check against the Zenodo-published md5, not a security control
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _get(url: str, timeout=60, tries=4) -> bytes:
    last = None
    for _ in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "karen-research"}),
                                        timeout=timeout) as r:
                return r.read()
        except Exception as exc:  # network errors: retry
            last = exc
    raise RuntimeError(f"download failed after {tries} tries: {url}: {last}")


def ranged_download(url: str, dest: Path, size: int, chunk: int = 4 << 20, workers: int = 8, log=print):
    """Resumable parallel HTTP range download into dest (chunks are written in place; finished ones are kept
    in a sidecar .done file so an interrupted run resumes)."""
    done_path = dest.with_suffix(".done")
    done = set(done_path.read_text().split()) if done_path.exists() else set()
    if not dest.exists() or dest.stat().st_size != size:
        with open(dest, "wb") as f:
            f.truncate(size)
        done = set()
    spans = [(i, s, min(s + chunk, size) - 1) for i, s in enumerate(range(0, size, chunk))]

    def fetch(span):
        i, lo, hi = span
        if str(i) in done:
            return
        for _ in range(30):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={lo}-{hi}", "User-Agent": "karen-research"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    blob = r.read()
                if r.status == 206 and len(blob) == hi - lo + 1:
                    with open(dest, "r+b") as f:
                        f.seek(lo)
                        f.write(blob)
                    with open(done_path, "a") as f:
                        f.write(f"{i}\n")
                    return
            except Exception:
                pass
        raise RuntimeError(f"chunk {i} failed repeatedly")

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(fetch, spans))
    done_path.unlink(missing_ok=True)


# ----- filename parsing (pure functions, unit tested) -----

def parse_cremad_name(name: str) -> dict:
    stem = Path(name).stem
    parts = stem.split("_")
    if len(parts) != 4 or not parts[0].isdigit() or parts[2] not in CREMAD_EMOTIONS or parts[3] not in CREMAD_INTENSITY:
        raise ValueError(f"not a CREMA-D file name: {name!r}")
    actor, sentence, emo, inten = parts
    return {"utt_id": stem, "dataset": "cremad", "speaker": actor, "sentence": sentence,
            "emotion": CREMAD_EMOTIONS[emo], "intensity": CREMAD_INTENSITY[inten]}


def parse_ravdess_name(name: str) -> dict:
    stem = Path(name).stem
    if not re.fullmatch(r"\d\d(-\d\d){6}", stem):
        raise ValueError(f"not a RAVDESS file name: {name!r}")
    mod, chan, emo, inten, stmt, rep, actor = (int(x) for x in stem.split("-"))
    if mod != 3 or chan != 1:
        raise ValueError(f"not audio-only speech (modality {mod}, channel {chan}): {name!r}")
    if emo not in RAVDESS_EMOTIONS or inten not in RAVDESS_INTENSITY or stmt not in (1, 2) or rep not in (1, 2):
        raise ValueError(f"invalid RAVDESS code in {name!r}")
    return {"utt_id": stem, "dataset": "ravdess", "speaker": f"R{actor:02d}", "sentence": f"S{stmt}R{rep}",
            "emotion": RAVDESS_EMOTIONS[emo], "intensity": RAVDESS_INTENSITY[inten],
            "sex": "Male" if actor % 2 else "Female"}  # odd actor ids are male, even female (dataset documentation)


# ----- acquisition -----

def download_cremad(root: Path | None = None, workers: int = 8, log=print) -> Path:
    """Fetch AudioWAV (real audio via the LFS media endpoint), verified against the sha256 in each LFS pointer."""
    d = Path(root or data_root()) / "cremad"
    (d / "AudioWAV").mkdir(parents=True, exist_ok=True)
    listing = json.loads(_get(f"https://api.github.com/repos/CheyneyComputerScience/CREMA-D/git/trees/"
                              f"{CREMAD_WAV_TREE_SHA}"))
    if listing.get("truncated"):
        raise RuntimeError("GitHub tree listing truncated")
    names = sorted(e["path"] for e in listing["tree"] if e["path"].lower().endswith(".wav"))
    if len(names) != CREMAD_EXPECTED["files"]:
        raise RuntimeError(f"expected {CREMAD_EXPECTED['files']} wav files at pinned commit, found {len(names)}")
    (d / "VideoDemographics.csv").write_bytes(_get(CREMAD_RAW + "VideoDemographics.csv"))
    (d / "LICENSE.txt").write_bytes(_get(CREMAD_RAW + "LICENSE.txt"))

    def fetch(name: str) -> str | None:
        path = d / "AudioWAV" / name
        ptr = dict(line.split(" ", 1) for line in _get(CREMAD_RAW + f"AudioWAV/{name}").decode().splitlines()
                   if " " in line)
        oid, size = ptr["oid"].removeprefix("sha256:"), int(ptr["size"])
        if path.exists() and path.stat().st_size == size and sha256_file(path) == oid:
            return None
        blob = _get(CREMAD_MEDIA + f"AudioWAV/{name}")
        if len(blob) != size or hashlib.sha256(blob).hexdigest() != oid:
            return name
        tmp = path.with_suffix(".part")
        tmp.write_bytes(blob)
        tmp.replace(path)
        return None

    with ThreadPoolExecutor(workers) as ex:
        bad = [n for n in ex.map(fetch, names) if n]
    if bad:
        raise RuntimeError(f"{len(bad)} CREMA-D files failed the LFS sha256 check, e.g. {bad[:3]}")
    log(f"CREMA-D {CREMAD_COMMIT[:10]}: {len(names)} wav files verified against LFS sha256 in {d}")
    return d


def download_ravdess(root: Path | None = None, log=print) -> Path:
    d = Path(root or data_root()) / "ravdess"
    d.mkdir(parents=True, exist_ok=True)
    z = d / RAVDESS_ZIP
    if not (z.exists() and md5_file(z) == RAVDESS_MD5):
        tmp = z.with_suffix(".part")
        ranged_download(RAVDESS_URL, tmp, RAVDESS_SIZE, workers=24, log=log)
        if md5_file(tmp) != RAVDESS_MD5:
            tmp.unlink()
            raise RuntimeError("RAVDESS zip md5 mismatch with the Zenodo record")
        tmp.replace(z)
    out = d / "wav"
    if not out.exists() or sum(1 for _ in out.rglob("*.wav")) != RAVDESS_EXPECTED["files"]:
        with zipfile.ZipFile(z) as zf:
            for m in zf.infolist():  # explicit member check instead of blind extractall (path traversal)
                target = (out / m.filename).resolve()
                if not str(target).startswith(str(out.resolve())):
                    raise RuntimeError(f"unsafe path in zip: {m.filename}")
            zf.extractall(out)
    log(f"RAVDESS speech: zip md5 verified, {sum(1 for _ in out.rglob('*.wav'))} wav files in {out}")
    return d


# ----- manifests -----

def build_cremad_manifest(root: Path | None = None) -> list[dict]:
    d = Path(root or data_root()) / "cremad"
    demo = {}
    with open(d / "VideoDemographics.csv", newline="") as f:
        for r in csv.DictReader(f):
            demo[r["ActorID"]] = r
    rows = []
    for p in sorted((d / "AudioWAV").glob("*.wav")):
        r = parse_cremad_name(p.name)
        a = demo.get(r["speaker"])
        r.update(path=str(p), sex=a["Sex"] if a else "", age=a["Age"] if a else "", sha256=sha256_file(p))
        rows.append(r)
    return rows


def build_ravdess_manifest(root: Path | None = None) -> list[dict]:
    d = Path(root or data_root()) / "ravdess" / "wav"
    rows = []
    for p in sorted(d.rglob("*.wav")):
        r = parse_ravdess_name(p.name)
        r.update(path=str(p), age="", sha256=sha256_file(p))
        rows.append(r)
    return rows


def write_manifest(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_manifest(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def validate_manifest(rows: list[dict], dataset: str) -> dict:
    """Hard checks raise; findings (counts) are returned."""
    exp = CREMAD_EXPECTED if dataset == "cremad" else RAVDESS_EXPECTED
    ids = [r["utt_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate utterance ids")
    if len(rows) != exp["files"]:
        raise ValueError(f"{dataset}: expected {exp['files']} files, found {len(rows)}")
    speakers = {r["speaker"] for r in rows}
    if len(speakers) != exp["actors"]:
        raise ValueError(f"{dataset}: expected {exp['actors']} speakers, found {len(speakers)}")
    hashes = {}
    for r in rows:
        hashes.setdefault(r["sha256"], []).append(r["utt_id"])
    return {"files": len(rows), "speakers": len(speakers),
            "emotions": {e: sum(r["emotion"] == e for r in rows) for e in sorted({r["emotion"] for r in rows})},
            "byte_identical_groups": sum(len(v) > 1 for v in hashes.values())}


def shared_subset(rows: list[dict]) -> tuple[list[dict], dict]:
    """RAVDESS rows restricted to the CREMA-D label space; reports exclusions explicitly."""
    keep = [r for r in rows if r["emotion"] in LABELS]
    dropped = {e: sum(r["emotion"] == e for r in rows) for e in RAVDESS_EXCLUDED}
    return keep, {"kept": len(keep), "excluded": dropped}


# ----- speaker-independent splits -----

def speaker_split(speakers, fractions=(0.70, 0.15, 0.15), seed: int = 0, strata: dict | None = None) -> dict:
    """Assign whole speakers to train/val/test. If strata (speaker -> group, e.g. sex) is given, each group is
    split separately so every split keeps a similar mix. Deterministic for a given seed."""
    speakers = sorted(set(speakers))
    rng = np.random.default_rng(seed)
    groups = {}
    for s in speakers:
        groups.setdefault(strata.get(s, "") if strata else "", []).append(s)
    out = {"train": [], "val": [], "test": []}
    for g in sorted(groups):
        ss = list(groups[g])
        rng.shuffle(ss)
        n = len(ss)
        n_val, n_test = round(n * fractions[1]), round(n * fractions[2])
        out["test"] += ss[:n_test]
        out["val"] += ss[n_test:n_test + n_val]
        out["train"] += ss[n_test + n_val:]
    return {k: sorted(v) for k, v in out.items()}


def assert_no_speaker_leakage(split: dict):
    seen = {}
    for name, spk in split.items():
        for s in spk:
            if s in seen:
                raise ValueError(f"speaker {s} appears in both {seen[s]} and {name}")
            seen[s] = name


def split_rows(rows: list[dict], split: dict) -> dict:
    where = {s: name for name, spk in split.items() for s in spk}
    out = {k: [] for k in split}
    for r in rows:
        out[where[r["speaker"]]].append(r)
    return out
