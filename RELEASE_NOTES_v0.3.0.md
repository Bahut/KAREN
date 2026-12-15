# KAREN v0.3.0: speech emotion recognition

Audio-only, single-label, 6-class speech emotion recognition. Text models (v0.1.0, v0.2.0) are unchanged.

## What is new
- Speech pipeline in `karen/audio/`: dataset acquisition with integrity checks, speaker-independent split,
  DSP (STFT, Mel, MFCC, deltas, spectral/energy/pitch features), classical models (LogReg, SVM, random forest,
  dummy), a 242k-parameter log-Mel CNN, speaker-level bootstrap evaluation, resource and thermal guards.
- `karen audio ...` CLI: download, prepare, train, evaluate, inspect, predict, compare, record, visualise, benchmark.
- NumPy reference DSP (`dsp_reference.py`, `scripts/dsp_tutorial.py`) checked against librosa.
- 44 new tests (77 total) and a CPU-only CI job. No dataset, GPU, microphone or model download is needed in CI.

## Results (measured; `experiments/v0.3/`)
| | CREMA-D test (13 unseen speakers) | RAVDESS external (6 shared classes) |
|---|---|---|
| CNN plain (selected CNN) | macro F1 0.593 [0.531, 0.654] | 0.124 [0.086, 0.163] |
| LogReg (selected classical) | 0.554 [0.510, 0.596] | 0.229 [0.194, 0.257] |

Paired speaker-level bootstrap, CNN minus LogReg: CREMA-D macro F1 +0.039 [+0.009, +0.076]; RAVDESS -0.106
[-0.144, -0.064].

## Known limitations
- **Cross-dataset generalisation failed.** Every model loses most of its accuracy on RAVDESS, and the CNN that wins
  on CREMA-D is the worst real model there (it predicts `fear` for 847 of 1,056 clips). RAVDESS is about 8 dB
  quieter, has far more silence and different actors, sentences and recording conditions. The cause was not isolated.
- **Uncertainty is heuristic.** Scores are uncalibrated softmax / Platt outputs and the "uncertain" flag is a fixed
  rule (top score < 0.40 or top-two gap < 0.15). A 0.56 top score is not a 56% chance of being right.
- Acted speech, prescribed sentences shared across splits, 13 test speakers (wide intervals), one seed, no CNN
  hyperparameter search; the augmented CNN may be under-trained.
- Predictions describe acoustic patterns of acted speech, not a person's true emotional state.
- **GPU results are unavailable.** All training and inference ran on CPU. A short CUDA smoke test logged an NVRM
  out-of-memory kernel message, so GPU training and GPU benchmarks were not run. The cause of an earlier system freeze
  is not established.
- Live microphone capture was verified once by the owner; no accuracy is claimed from it.

## Data licences
CREMA-D: ODbL 1.0 / DbCL 1.0 (Cao et al., 2014). RAVDESS: CC BY-NC-SA 4.0 (Livingstone & Russo, 2018), so
non-commercial use only. Datasets are downloaded from their sources and are not redistributed.

## Upgrade
`uv sync --extra audio`, then see "Reproducing" in the README.
