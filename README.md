# KAREN

**Knowledge-Aware Responsive Emotional Network**: beyond understanding words, towards understanding humans.

KAREN is a research project on emotion recognition for supportive human-AI communication. The name comes
from Karen, Plankton's computer wife in *SpongeBob SquarePants*, and from the question: *what if Plankton wasn't
so weird after all?* The long-term goal is a local-first system that estimates emotional signals from text and
speech and adapts its communication, while staying transparent that it is an AI.

**Status: v0.3.0, speech emotion recognition (CREMA-D, RAVDESS) with handcrafted-feature classifiers and a log-Mel
CNN, on top of the v0.1.0/v0.2.0 text models.**
Everything below that is marked *implemented* exists in this repository and was run; numbers are copied from
the committed experiment outputs in `experiments/`.

Emotion predictions are uncertain estimates of the emotion *expressed in a piece of text or in the acoustics of
(mostly acted) speech*. They are not measurements of how a person feels and not a psychological assessment.

## What exists

| Component | State |
|---|---|
| GoEmotions acquisition with pinned source commit and SHA-256 checks | implemented |
| Dataset validation (schema, label ids, duplicate ids, cross-split id leakage) | implemented |
| Exploratory data analysis (`scripts/eda.py`) | implemented |
| Configurable preprocessing (minimal / extended) | implemented |
| TF-IDF word and character features, sparse throughout | implemented |
| Dummy, Multinomial NB, Logistic Regression, Linear SVM (one-vs-rest, multilabel) | implemented |
| Dev-set threshold tuning and model selection; single held-out test evaluation | implemented |
| Metrics, calibration check, bootstrap CIs, opt-in error examples, latency | implemented |
| CLI: download, inspect, train, evaluate, predict, interactive | implemented |
| DistilBERT fine-tuning (fp16, grad accumulation, epoch checkpoints with `--resume`), paired bootstrap vs SVM | implemented (v0.2.0) |
| CLI: compare, benchmark (CPU/CUDA); diagnostic sentence suite | implemented (v0.2.0) |
| Speech emotion recognition: DSP pipeline, 4 classical models, log-Mel CNN, speaker-independent splits, RAVDESS external test | implemented (v0.3.0) |
| CLI: `karen audio ...` (download, prepare, train, evaluate, inspect, predict, compare, record, visualise, benchmark) | implemented (v0.3.0) |
| Multimodal fusion, memory, response generation, styles | planned (v0.4.0+), not started |

## Installation

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/). Tested on Fedora 44, Python 3.11.16; v0.1.0 on CPU, v0.2.0 training on an RTX 4050 (CUDA 13.2).

```bash
git clone <repo-url> KAREN && cd KAREN
uv sync                      # creates .venv from uv.lock (numpy, scipy, scikit-learn, matplotlib, pytest)
uv run karen --version
```

Resolved versions used for the results below: scikit-learn 1.9.1, numpy 2.4.6, scipy 1.17.1,
matplotlib 3.11.2, joblib 1.6.0.

## Dataset

[GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions)
(Demszky et al., 2020): 58k English Reddit comments labelled with 27 emotions + neutral. KAREN uses the
official *simplified* splits (`train.tsv`, `dev.tsv`, `test.tsv`, `emotions.txt`), downloaded from
google-research commit `2adf640a14f11025ae5a9d0ec493b78530d276d3` and verified by SHA-256 (see `karen/data.py`).

**Licence.** The GoEmotions folder has no dataset-specific licence file. The containing google-research
repository is licensed under Apache-2.0. KAREN does not redistribute the data. `karen data download`
fetches it from the original source into `data/` (git-ignored).

**Validated statistics** (`karen data inspect`, `experiments/eda/stats.json`):

| | train | dev | test |
|---|---|---|---|
| examples | 43,410 | 5,426 | 5,427 |
| with ≥ 2 labels | 16.4% | 16.2% | 15.4% |
| duplicate texts within split | 183 | 3 | 6 |

- No duplicate or overlapping comment ids across splits. Identical texts with different ids occur across
  splits (train∩dev 41, train∩test 32, dev∩test 10). These are short, common phrases. They were kept because
  the official splits are the benchmark, and the overlap is reported here.
- Imbalance: `neutral` has 14,219 train examples, `grief` has 77 (ratio 185:1). Test supports for
  the rarest labels are tiny (grief 6, relief 11, pride 16, nervousness 23).
- Label frequencies differ between train and test by at most 0.5 percentage points.
- Texts are short: median 12 whitespace tokens (p95 24, max 33). 6,059 train texts contain the
  dataset's `[NAME]` mask, 723 contain emoji and none contain URLs.
- 1,396 train examples have `neutral` together with another emotion.
- Most frequent co-occurring pairs: admiration+gratitude (279), anger+annoyance (269),
  admiration+approval (246), confusion+curiosity (212).

Figures: `experiments/eda/label_frequency.png`, `text_length.png`, `label_cooccurrence.png`.

## Method

**Task.** Multilabel classification over 28 labels. Every example keeps all its labels and no sample is
dropped.

**Preprocessing** (`karen/preprocessing.py`, stateless, so it cannot leak across splits):
- `minimal`: Unicode NFKC and whitespace normalisation.
- `extended`: minimal, plus URL → `URL` token, emoji → `emoji_<unicode name>` tokens, contraction expansion,
  and negation scope marking (`not like it ,` → `not NOT_like NOT_it ,`).

Stop words and punctuation are kept, and the word tokeniser keeps `!`, `?` and emoji as tokens.

**Features** (`karen/models.py`): TF-IDF with sublinear TF, `min_df=2`, float32 sparse matrices:
word unigrams, word 1–2-grams, character 2–5-grams (`char_wb`), or a union of word 1–2 and char 2–5.
Vocabulary cap 20,000 per vectoriser, or no cap. Vectorisers are fitted on train only.

**Models**: one-vs-rest wrappers around `DummyClassifier(prior)`, `MultinomialNB(alpha)`,
`LogisticRegression(C, liblinear)` and `LinearSVC(C)`.

**Decision rule.** Each model outputs per-label scores. Thresholds are tuned on **dev**, either one global
threshold maximising micro F1 or one threshold per label maximising that label's F1. The per-label search is
exact (sort-and-cumsum over all cut points). An optional fallback predicts the top-margin label when nothing
passes.

**Selection.** Grid search over preprocessing × features × vocabulary cap × model hyperparameters ×
threshold mode × fallback: 640 configurations scored on dev (`configs/baseline.toml`). The selection metric is
**dev macro F1**, chosen so rare emotions count as much as `neutral`. The best SVM and LogReg sat on
the lower edge of their C grids, so `configs/refine.toml` extended C downward. Smaller C was worse for
both, which confirms interior optima. The test split is read only by `karen evaluate --split test`, after
selection was frozen.

## Results

### Dev (selection split): best configuration per model

From `experiments/baseline/dev_tables.md` (regenerate with `python scripts/summarize_dev.py`).

| model | best configuration | macro F1 | micro F1 | weighted F1 | Hamming | subset acc | fit time |
|---|---|---|---|---|---|---|---|
| dummy | prior; per-label thresholds collapse to "predict every label" | 0.0755 | 0.0806 | 0.2012 | 0.9580 | 0.0000 | 2.1 s |
| NB | minimal, word1-2+char2-5, cap 20k, α=0.1, per-label | 0.4371 | 0.5115 | 0.5182 | 0.0462 | 0.2905 | 1.0 s |
| LogReg | extended, word1-2+char2-5, cap 20k, C=1, per-label | 0.5280 | 0.5729 | 0.5783 | 0.0414 | 0.3491 | 25.6 s |
| **SVM (selected)** | extended, word1-2+char2-5, no cap, C=0.05, per-label | **0.5308** | 0.5799 | 0.5810 | 0.0402 | 0.3551 | 7.5 s |

**One-factor ablations.** Each cell is the best dev macro F1 with that factor fixed and every other factor free.

| factor | value | NB | LogReg | SVM |
|---|---|---|---|---|
| preprocessing | minimal | 0.4371 | 0.5192 | 0.5252 |
| | extended | 0.4201 | 0.5280 | 0.5308 |
| features | word 1 | 0.3072 | 0.5135 | 0.5235 |
| | word 1-2 | 0.3901 | 0.5051 | 0.5182 |
| | char 2-5 | 0.4172 | 0.5105 | 0.5223 |
| | word 1-2 + char 2-5 | 0.4371 | 0.5280 | 0.5308 |
| vocabulary cap | 20,000 | 0.4371 | 0.5280 | 0.5303 |
| | none | 0.3779 | 0.5253 | 0.5308 |
| thresholds | global | 0.4159 | 0.4642 | 0.4934 |
| | per label | 0.4371 | 0.5280 | 0.5308 |
| fallback | off | 0.4371 | 0.5280 | 0.5308 |
| | on | 0.4309 | 0.5127 | 0.5283 |

Readings: per-label thresholds are the largest single gain (+3.7 to +6.4 points). Combining word and character
features helps every model. Extended preprocessing gives LogReg and SVM about +0.6 to +0.9 points and costs NB
1.7 points. The URL rule has no effect on this data, because it contains no URLs. The vocabulary cap matters
only for NB.

### Held-out test (n = 5,427), evaluated once after selection

`experiments/baseline/test_*.json`. The 95% CIs come from a 500-sample example bootstrap (seed 0).
Only the SVM was the selected model. The other rows are reference points scored after selection was frozen.

| model | macro F1 [95% CI] | micro F1 [95% CI] | weighted F1 | micro P | micro R | Hamming | subset acc |
|---|---|---|---|---|---|---|---|
| dummy | 0.0748 [0.074, 0.076] | 0.0800 [0.079, 0.081] | 0.2035 | 0.0417 | 1.0000 | 0.9583 | 0.0000 |
| NB | 0.3953 [0.375, 0.415] | 0.4934 [0.483, 0.503] | 0.5017 | 0.4400 | 0.5615 | 0.0480 | 0.2744 |
| LogReg | 0.4824 [0.458, 0.500] | 0.5594 [0.550, 0.569] | 0.5641 | 0.4918 | 0.6486 | 0.0426 | 0.3289 |
| **SVM (selected)** | **0.4978 [0.470, 0.516]** | **0.5691 [0.559, 0.578]** | 0.5702 | 0.5049 | 0.6521 | 0.0411 | 0.3433 |

- Dev → test macro F1 drops from 0.531 to 0.498. Thresholds were tuned and the model was selected on the same dev
  split, so dev numbers are optimistic. Test is the number to quote.
- SVM and LogReg are not distinguishable: their CIs overlap, and the dev gap was 0.003.
- The SVM predicts 1.51 labels per example against 1.17 true. Per-label F1 thresholds favour recall.
- Per-label test F1 for the SVM ranges from 0.905 (gratitude), 0.797 (love) and 0.783 (amusement) down to
  0.214 (relief, support 11), 0.242 (nervousness, 23) and 0.264 (disappointment, 151). Rare-label F1
  rests on very few examples (grief 0.571 on 6 examples). Full per-label precision, recall, F1 and
  confusion counts are in the JSON reports.

### Are the scores probabilities?

- **SVM**: no. `LinearSVC` outputs signed decision distances. The CLI and reports label them
  `decision_function`, and no calibration metric is computed for them.
- **LogReg**: approximately, in the mid-range. On test, the bins with mean scores 0.35, 0.55 and 0.75 had
  positive rates 0.43, 0.58 and 0.73. The top bin is overconfident (0.97 vs 0.91) and low scores are
  slightly underconfident.
- **NB**: no. It is strongly overconfident: a mean score of 0.97 had a positive rate of 0.70, and 0.75 had 0.50.
- Pooled ECE (LogReg 0.006, NB 0.017) is **not** a useful summary here. 96% of (example, label) pairs are easy
  negatives near 0, and the constant dummy scores the best ECE (0.0005). Use the reliability bins in the JSON.
- These scores are reported as `probability_uncalibrated`. No post-hoc calibration was fitted in v0.1.0.

### Error analysis (SVM, test)

A random sample of misclassified test examples (reproduce with `karen evaluate --split test --errors 15`;
verbatim dataset texts are kept out of this repository) shows three recurring patterns:

- **Neighbouring emotions get confused.** Nervousness is predicted as fear, and gratitude comes with an extra
  admiration label. This matches the label co-occurrence matrix.
- **Negation and idiom are read lexically.** A short affirmation phrased with a negation received both
  approval and disapproval.
- **Some texts get no label at all.** Fallback is off in the selected model, so an ironic comment whose gold
  label is neutral received an empty prediction. Irony is not modelled.

Some errors are plausible alternative readings rather than model failures. Several sampled examples were
labelled neutral, yet their text carries a clear emotional cue.

### Resources

Measured on an i7-13650HX (20 threads), 12 GB RAM, CPU only.

| | value |
|---|---|
| Full grid (640 dev configs, `n_jobs=4`) | 31 min 3 s wall |
| Refinement grid | 4 min 50 s wall |
| Peak RSS, main process (`/usr/bin/time -v`) | 702 MB |
| Peak RSS, whole process tree incl. 4 joblib workers (0.5 s sampling, largest feature set) | ≈ 2.3 GB |
| Selected SVM fit (word+char, no cap) | 7.5 s |
| Single-text latency, selected SVM, in-process | median 11.4 ms, p95 13.9 ms |
| Batch throughput, selected SVM | 3,956 texts/s |
| Model artifacts (joblib, compressed) | SVM 25 MB, NB 22 MB, LogReg 8.7 MB, dummy 0.1 MB |

The CLI's end-to-end time is dominated by Python start-up and model loading, not inference.

## v0.2.0: DistilBERT

### Setup

`distilbert/distilbert-base-cased` (revision pinned in `configs/transformer.toml`), multilabel head with BCE loss,
max length 64 tokens (0.035% of train texts truncated), batch 16 x grad accumulation 2, AdamW lr 2e-5, linear
schedule with 10% warmup, up to 3 epochs, early stopping patience 1, fp16 autocast on CUDA, seed 0. Two runs:
`unweighted` and `sqrt_weighted` (pos_weight = clip(sqrt(neg/pos), 1, 10) from train only). After each epoch
per-label or global thresholds, with and without top-1 fallback, are tuned on dev. The selection rule is max dev
macro F1 over runs x epochs x threshold modes. The test split was read once, after selection.

Hardware: RTX 4050 Laptop GPU (6 GB), NVIDIA driver 620.85.02, PyTorch 2.15.0+cu132, transformers 5.27.1.

```bash
uv sync --extra transformer
uv run karen train --config configs/transformer.toml      # ~13 min on the RTX 4050, both runs
uv run karen evaluate --model transformer --split test --baseline svm --out experiments/v0.2/test_transformer.json
uv run python scripts/diagnostics.py > experiments/v0.2/diagnostics.md
uv run karen benchmark --model transformer --device cuda --out experiments/v0.2/bench_transformer_cuda.json
uv run python scripts/figures_v02.py
```

### Training (dev, n = 5,426)

| run | epoch | dev loss (unweighted BCE) | dev macro F1 | dev micro F1 |
|---|---|---|---|---|
| unweighted | 1 / 2 / 3 | 0.0961 / 0.0879 / 0.0864 | 0.4462 / 0.5041 / 0.5154 | 0.5230 / 0.5942 / 0.5999 |
| sqrt_weighted | 1 / 2 / 3 | 0.1211 / 0.1191 / 0.1144 | 0.5114 / 0.5325 / **0.5361** | 0.5693 / 0.5943 / 0.6034 |

Selected: `sqrt_weighted`, epoch 3, per-label thresholds. Dev macro F1 still rose at epoch 3 in both runs, so
3 epochs may be too few; more epochs were not tried. Each epoch took about 2 min; peak allocated VRAM 1.3 GB,
GPU temperature peaked at 87 °C (`experiments/transformer/gpu_monitor.csv`). Logs:
`experiments/transformer/<run>/log.jsonl`.

![loss curves](experiments/v0.2/loss_curves.png)

### Held-out test (n = 5,427)

| metric | Linear SVM (v0.1.0) | DistilBERT |
|---|---|---|
| macro F1 [95% CI] | 0.4978 [0.470, 0.516] | 0.5076 [0.483, 0.525] |
| micro F1 [95% CI] | 0.5691 [0.559, 0.578] | 0.5837 [0.574, 0.593] |
| weighted F1 | 0.5702 | 0.5870 |
| micro precision / recall | 0.5049 / 0.6521 | 0.5226 / 0.6611 |
| hamming loss | 0.0411 | 0.0393 |
| subset accuracy | 0.3433 | 0.3737 |
| Brier / ECE | n/a (decision scores) | 0.0319 / 0.0452 |

Paired bootstrap (DistilBERT minus SVM, same test examples, `experiments/v0.2/test_transformer.json`):

| subset | macro F1 diff [95% CI] | micro F1 diff [95% CI] |
|---|---|---|
| official test (n = 5,427) | +0.0098 [-0.0100, +0.0293] | +0.0146 [+0.0069, +0.0227] |
| train-duplicate texts removed (n = 5,385) | +0.0091 [-0.0121, +0.0309] | +0.0144 [+0.0067, +0.0221] |

DistilBERT is better on micro F1; the macro F1 difference is not distinguishable from zero. Removing the 42
test texts that also occur in train lowers both models slightly (DistilBERT macro 0.5033, SVM 0.4942) and
does not change the comparison. DistilBERT has the higher F1 on 20 of 28 labels. The rarest labels swing most
and rest on very few test examples: `grief` 0.571 -> 0.222 (6 test examples), `relief` 0.214 -> 0.500 (11).

![test comparison](experiments/v0.2/model_comparison.png)
![per-label F1](experiments/v0.2/per_label_f1.png)
![F1 difference vs label frequency](experiments/v0.2/f1_diff_vs_support.png)

### Diagnostic sentences

25 hand-written sentences in `configs/diagnostics.toml` (negation, sarcasm, ambiguity, mixed emotion,
indirect statements, length, rare labels), written before looking at outputs; all results in
`experiments/v0.2/diagnostics.md`. Both models read sarcasm literally ("Thanks a lot for ruining my
weekend." -> gratitude) and miss indirect cues ("I pretend to be happy." -> joy). DistilBERT handles plain
negation better ("I am not happy." -> disapproval, disappointment; the SVM also predicts joy) but labels "Phew,
the test results came back negative." as disapproval/disappointment instead of relief. 25 sentences show
behaviour; they are not a measurement.

### Inference benchmark (dev texts, 200 single-text calls after 20 warm-up, 2,048 texts in batches of 64)

| model / device | single text median (p95) | batch throughput | model size | peak RSS | peak VRAM |
|---|---|---|---|---|---|
| SVM / CPU | 13.8 ms (14.5) | 1,735 texts/s | 23.7 MB | 212 MB | n/a |
| DistilBERT / CPU (14 torch threads) | 29.0 ms (42.5) | 44 texts/s | 252 MB | 1,363 MB | n/a |
| DistilBERT / RTX 4050 | 5.4 ms (7.3) | 1,157 texts/s | 252 MB | 1,445 MB | 369 MB |

Files: `experiments/v0.2/bench_*.json`. One run each on a laptop, so treat timings as rough. CPU batch
throughput is below the single-text rate; this was measured, not explained.

### v0.2.0 limitations

- One seed per run and two runs; the dev gap between them (0.021) has no variance estimate.
- No hyperparameter search beyond class weighting; training stopped at the 3-epoch cap while dev F1 was
  still rising.
- Thresholds were tuned on the same dev set used for selection, so dev scores are optimistic.
- Transformer scores are uncalibrated sigmoid outputs, despite the low ECE.
- Per-label results for labels with fewer than ~20 test examples are noise-dominated.
- The checkpoint (252 MB) is git-ignored and must be retrained to reproduce; GPU kernels are not bitwise
  deterministic.

## v0.3.0: Speech emotion recognition

Single-label, 6-class speech emotion recognition from audio only. Text and audio results use different tasks and
metrics (multilabel F1 vs single-label macro F1) and must not be compared with each other.

```bash
uv sync --extra audio                           # librosa, soundfile, sounddevice (+ torch for the CNN)
```

### Data (acted speech, not spontaneous emotion)

| | CREMA-D (primary) | RAVDESS speech (external) |
|---|---|---|
| source, revision | [GitHub](https://github.com/CheyneyComputerScience/CREMA-D) commit `1658cd34`; audio via the Git LFS media endpoint | [Zenodo 1188976](https://zenodo.org/records/1188976) v1.0.0, `Audio_Speech_Actors_01-24.zip` |
| integrity | 7,442 / 7,442 files match the sha256 in their LFS pointer | zip md5 `bc696df6...` matches the Zenodo record |
| licence | ODbL 1.0 (database), DbCL 1.0 (contents) | CC BY-NC-SA 4.0 (non-commercial, share-alike) |
| files, speakers | 7,442 clips, 91 actors (48 male, 43 female, ages 20-74), 12 sentences | 1,440 clips, 24 actors, 2 sentences x 2 repetitions |
| format | 16 kHz mono PCM16 | 48 kHz PCM16 (5 stereo files), resampled to 16 kHz |
| labels | anger, disgust, fear, happiness, neutral, sadness (1,271 each; neutral 1,087) | 8 classes; **calm (192) and surprise (192) excluded**, not remapped; 1,056 clips kept |
| annotation | actors act the emotion; low/medium/high intensity is given only for sentence IEO (1,365 clips), `unspecified` elsewhere; labels are the intended emotion | actors act with normal/strong intensity; labels are the intended emotion |

Raw audio lives in `data/audio/` (git-ignored). One CREMA-D clip is digitally silent (`1076_MTI_SAD_XX`) and is
excluded automatically (7,441 usable). Three CREMA-D pairs are byte-identical audio with different labels (same
speaker, same split). 551 CREMA-D clips contain some clipped samples (21 above 1%), 13 RAVDESS clips do.
RAVDESS is about 8 dB quieter than CREMA-D (median RMS -40.1 vs -32.9 dBFS), longer (median 3.7 s vs 2.5 s),
and 62% of its frames sit below -50 dBFS (CREMA-D 0.9%). That is a large recording-condition difference.
Statistics: `experiments/v0.3/eda/stats.json`; figures in `experiments/v0.3/eda/`.

Citations: Cao, H., Cooper, D. G., Keutmann, M. K., Gur, R. C., Nenkova, A., & Verma, R. (2014). CREMA-D:
Crowd-sourced Emotional Multimodal Actors Dataset. *IEEE Trans. Affective Computing* 5(4), 377-390.
Livingstone, S. R., & Russo, F. A. (2018). The Ryerson Audio-Visual Database of Emotional Speech and Song
(RAVDESS). *PLoS ONE* 13(5), e0196391. https://doi.org/10.1371/journal.pone.0196391

### Speaker-independent split

Whole speakers are assigned to a split (seeded, stratified by sex), never individual recordings:

| split | speakers | utterances | female / male speakers |
|---|---|---|---|
| train | 65 | 5,316 (5,315 usable) | 31 / 34 |
| validation | 13 | 1,066 | 6 / 7 |
| test | 13 | 1,060 | 6 / 7 |

A test asserts that no speaker appears in two splits. Manifests: `experiments/v0.3/splits/`. Feature scaling and
CNN normalisation are fitted on training clips only, augmentation touches training clips only, and the test split
and RAVDESS are read once, after selection was written to `experiments/v0.3/frozen_selection.json`.
**Limitation:** all 12 scripted sentences occur in every split, so the text content is shared between train and
test. The sentence is not a label cue (each sentence is read in every emotion), but sentence-level accuracy
varies (0.42 to 0.63 for LogReg), see `evaluation.json`.

### DSP configuration

16 kHz mono, Hann window of 25 ms (400 samples), hop 10 ms (160), FFT 512 (31.25 Hz bins), 64 Mel bands
0-8 kHz, 20 MFCC, delta and delta-delta (width 9), RMS, zero-crossing rate, spectral centroid / bandwidth /
roll-off (85%), and pYIN pitch (65-500 Hz, voiced frames only). 16 kHz covers CREMA-D natively and loses nothing
below 8 kHz from RAVDESS. 25/10 ms is the usual quasi-stationary speech frame. No per-clip loudness
normalisation, because level separates emotions in this data (mean RMS: anger -22.8 dBFS, sadness -38.3 dBFS).
Invalid input (empty, unreadable, too short, non-finite, digitally silent, unsupported format) raises a clear
error. Clips are capped at 6 s (none exceed 5.3 s). The `karen/audio/dsp_reference.py` NumPy versions of the DFT,
FFT, STFT, Mel filter bank and MFCC match librosa (tests and `scripts/dsp_tutorial.py`, which also prints the
numerical differences). They are for teaching and are not used for inference.

### Models and selection (validation macro F1)

Features are extracted once per corpus into a local cache (`experiments/v0.3/cache/`, 543 MB, git-ignored).
Classical models use utterance statistics (mean, std, max) of the frame tracks: 3 nested feature groups
(MFCC 40-d; + deltas 120-d; + spectral, energy, pitch 139-d), standardised on train only. 45 configurations
(`experiments/v0.3/classical_selection.json`). The CNN (242,150 parameters) has 4 conv blocks with batch norm and ReLU, frequency
mean-pooling and masked mean+max pooling over time, trained on log-Mel with cross-entropy, AdamW, one-cycle
learning rate, 40 epochs, batch 4 x accumulation 8, seed 0; best epoch by validation macro F1.
The augmented run adds gain (+-3 dB), time shift, noise at 20-40 dB SNR and SpecAugment masks to training clips.

| model (best config) | feature group | val macro F1 |
|---|---|---|
| dummy (prior) | MFCC | 0.0486 |
| **logistic regression, C=1 (selected classical)** | MFCC + spectral + energy + pitch | **0.5714** |
| SVM RBF, C=10, gamma=0.003 | same | 0.5531 |
| random forest, 300 trees | same | 0.5005 |
| **CNN plain (selected CNN)**, epoch 36 | log-Mel | **0.5959** |
| CNN augmented, epoch 38 | log-Mel | 0.5013 |

Adding deltas and then spectral/energy/pitch features raised LogReg validation macro F1 from 0.508 to 0.536 to
0.571 (`classical_feature_groups.png`). The augmented CNN's validation F1 was still rising slowly at epoch 40 (0.44 at epoch 30, 0.50 at epoch 40), so it
may be under-trained; the augmentation strengths were not tuned. Both runs used one seed.

### Held-out test results (CREMA-D, 13 unseen speakers, 1,060 clips)

95% CIs come from 1,000 speaker-level bootstrap resamples (13 speakers, so intervals are wide).

| model | accuracy | macro F1 [95% CI] | weighted F1 | UAR |
|---|---|---|---|---|
| dummy | 0.171 | 0.049 | 0.050 | 0.167 |
| LogReg (selected classical) | 0.556 | 0.554 [0.510, 0.596] | 0.554 | 0.555 |
| SVM | 0.549 | 0.546 [0.502, 0.590] | 0.547 | 0.549 |
| random forest | 0.526 | 0.514 [0.470, 0.559] | 0.513 | 0.531 |
| **CNN plain (selected CNN)** | **0.599** | **0.593 [0.531, 0.654]** | 0.591 | 0.603 |
| CNN augmented | 0.517 | 0.508 [0.459, 0.555] | 0.507 | 0.519 |

Paired speaker-level bootstrap on identical clips, CNN plain minus LogReg: macro F1 +0.039 [+0.009, +0.076],
accuracy +0.043 [+0.014, +0.078], UAR +0.048 [+0.019, +0.083]. The CNN is better on held-out CREMA-D speakers,
modestly, and the interval is close to zero for macro F1. Per-class F1 (CNN / LogReg): anger 0.76 / 0.75,
disgust 0.55 / 0.56, fear 0.45 / 0.48, happiness 0.51 / 0.46, neutral 0.66 / 0.52, sadness 0.61 / 0.55
(`per_class_f1.png`). Fear is the weakest class and is mostly confused with sadness (52 of 181 CNN test clips)
and happiness; disgust is confused with sadness and neutral.

![test comparison](experiments/v0.3/figures/test_comparison.png)
![confusion matrices](experiments/v0.3/figures/confusion_matrices.png)

### External test (RAVDESS, 24 speakers, 1,056 clips, 6 shared classes)

| model | accuracy | macro F1 [95% CI] | UAR |
|---|---|---|---|
| dummy | 0.182 | 0.051 | 0.167 |
| LogReg | 0.282 | 0.229 [0.194, 0.257] | 0.260 |
| SVM | 0.313 | 0.253 [0.227, 0.281] | 0.288 |
| random forest | 0.362 | 0.326 [0.296, 0.356] | 0.336 |
| CNN plain | 0.224 | 0.124 [0.086, 0.163] | 0.206 |
| CNN augmented | 0.298 | 0.254 [0.225, 0.278] | 0.289 |

Chance for 6 balanced classes is about 0.17. Every model loses most of its accuracy. The CNN that wins on
CREMA-D is the worst real model on RAVDESS: it labels 847 of 1,056 clips as `fear` (anger 3 of 192 correct,
neutral 0 of 96). Paired difference CNN plain minus LogReg: macro F1 -0.106 [-0.144, -0.064], accuracy -0.058
[-0.091, -0.023]. LogReg instead sends most clips to `sadness`. The augmented CNN loses less (0.508 -> 0.254)
than the plain one (0.593 -> 0.124), which is consistent with, but does not prove, that augmentation helps
robustness. The random forest was best on RAVDESS, but it was not the selected model and was not chosen using
RAVDESS, so that ranking is exploratory.

Probable causes, not tested separately here: the loudness and silence differences above (CNN input keeps absolute
level), different recording chains and actors, different sentences and elicitation, and label alignment (the
two corpora define the same words with different acting instructions). Only the six shared classes are scored.

![internal vs external](experiments/v0.3/figures/internal_vs_external.png)

### Resources (CPU only; no CUDA was used for v0.3.0 results)

A system freeze during the first extraction attempt (six worker processes that each imported torch) was followed by
a single `NVRM: Out of memory [NV_ERR_NO_MEMORY]` kernel line; the same line reappeared during a short CUDA smoke
test, so GPU use was stopped. The cause of the freeze is not established. v0.3.0 therefore used a low-resource
profile: one in-process extraction worker with shard-resumable memory-mapped caching, at most 2 BLAS/OpenMP
threads, low priority, batch 4 x accumulation 8, memory/pressure/CPU-temperature guards logging to
`experiments/v0.3/resources_*.csv`, and `CUDA_VISIBLE_DEVICES=""`. Observed: minimum available memory 3.1 GB during CNN
training, peak process RSS 1.8 GB, memory pressure at most about 3%, CPU package at most 71 °C (stop limit 92 °C).
The only GPU use was a 2-epoch smoke test (peak 267 MB allocated, 53.7 °C, thermal policy pause 78 / stop 83 °C).

| | value |
|---|---|
| Feature extraction | CREMA-D 1,174 s (first run, 6 workers, before the low-resource profile); RAVDESS 1,193 s (one process); 0.82-0.94 s per clip (mostly pYIN) |
| Classical selection (45 configs, 2 threads) | 305 s |
| CNN training, 40 epochs, 2 CPU threads | plain 6,193 s; augmented 5,883 s (resumed across a shutdown) |
| Model size | LogReg 0.01 MB, SVM 2.9 MB, RF 13.7 MB, CNN 0.94 MB (242,150 params) |

Warm single-clip inference on 100 held-out CREMA-D clips (mean 2.59 s of audio, 10 warm-up clips, model load
timed separately; `experiments/v0.3/bench_cpu.json`):

| model | features (median ms) | inference | end-to-end | real-time factor | cold load |
|---|---|---|---|---|---|
| LogReg | 720 | 1.0 ms | 721 ms | 0.287 | 3 ms |
| SVM | 752 | 5.1 ms | 757 ms | 0.306 | 43 ms |
| RF | 733 | 99 ms | 842 ms | 0.345 | 823 ms |
| CNN | 4.6 | 13.8 ms | 18.5 ms | 0.0075 | 39 ms |

The classical path is dominated by pYIN pitch tracking. Audio decoding took a median 1.8 ms. Benchmark process
peak RSS 948 MB (process-specific, not system-wide). GPU inference was not benchmarked.

### Audio CLI

```bash
uv run --extra audio karen audio download                  # CREMA-D + RAVDESS, checksum-verified
uv run --extra audio karen audio prepare                   # manifests, validation, speaker split
uv run --extra audio karen audio train --stage classical   # features + selection (CPU)
uv run --extra audio karen audio train --stage cnn --train-device cpu [--resume]
uv run --extra audio karen audio evaluate                  # frozen test + external evaluation
uv run --extra audio karen audio inspect recording.wav
uv run --extra audio karen audio predict recording.wav --model cnn      # or svm, logreg, rf
uv run --extra audio karen audio compare recording.wav --models logreg cnn
uv run --extra audio karen audio visualise recording.wav --out viz.png
uv run --extra audio karen audio benchmark --out experiments/v0.3/bench_cpu.json
uv run --extra audio karen audio record --duration 5 --model cnn   # explicit, one bounded capture, nothing saved
```

The first prediction in a fresh process also pays librosa/numba start-up cost (about 1.6 s of feature time for the CNN
versus 4.6 ms warmed), so the benchmark numbers apply to a long-running process.

`predict` prints original and processing sampling rate, duration, label, per-class scores (softmax or Platt-scaled
scores, uncalibrated), a heuristic uncertainty flag, model version, decode / feature / inference latency and
device (CPU by default; `--device cuda` is opt-in). Recording needs an explicit command, is capped at 30 s,
processes audio locally and saves nothing unless `--save` is given. It never runs in tests; they inject a fake
device. `scripts/mic_test.sh` is a one-shot check for the owner to run (functionality verified live on 2026-12-15).
Classical model files are pickles, so only load ones you trust. CNN weights are a torch state dict loaded with
`weights_only=True`.

### v0.3.0 limitations

- Acted speech with prescribed sentences, not spontaneous emotion; the models estimate acted emotional
  acoustics and say nothing about how a speaker feels.
- Only 13 test speakers, so intervals are wide; single seed per model; CNN hyperparameters were not searched.
- External generalisation is poor (best model 0.33 macro F1 on RAVDESS) and the cause was not isolated.
- The 12 sentences are shared across splits; three byte-identical CREMA-D pairs carry different labels.
- Labels are actors' intended emotions (CREMA-D also has crowd ratings, not used here).
- CNN scores are softmax outputs, not calibrated probabilities; the uncertainty flag is a fixed heuristic.
- The live microphone path was verified once by the owner (5 s, 16 kHz, CNN on CPU: the pipeline ran end to end,
  predicted `fear` with top softmax score 0.564, not flagged uncertain). That run had no ground-truth label, so it says
  nothing about accuracy; a flat top score of 0.56 is also not a calibrated probability. CI uses a simulated device.
- No GPU training or inference results (stopped after a driver memory error); training time is CPU time.

## Reproducing

```bash
uv sync
uv run karen data download                 # fetch + checksum
uv run karen data inspect                  # integrity checks and statistics
uv run python scripts/eda.py               # experiments/eda/{stats.json,*.png}
uv run karen train --config configs/baseline.toml   # ~31 min, writes experiments/baseline/, models/baseline/
uv run karen train --config configs/refine.toml     # ~5 min, C-range check
uv run python scripts/summarize_dev.py     # dev tables
uv run karen evaluate --model models/baseline/svm.joblib --split test --out experiments/baseline/test_svm.json
uv run pytest
```

v0.3.0 (audio) reproduction, CPU only:

```bash
uv sync --extra audio && export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2
uv run --extra audio karen audio download && uv run --extra audio karen audio prepare
uv run --extra audio karen audio train --stage classical             # extracts features first (~2 h, one process)
uv run --extra audio karen audio train --stage cnn --train-device cpu  # ~3.4 h for both runs
uv run --extra audio karen audio evaluate
uv run --extra audio python scripts/audio_eda.py && uv run --extra audio python scripts/figures_v03.py
uv run --extra audio python scripts/dsp_tutorial.py
```

Seeds are fixed (`seed = 0`). liblinear and the threshold search are deterministic, and a rerun of the
refinement grid reproduced the baseline dev scores to four decimals.

## CLI

```bash
uv run karen predict "I'm fine, don't worry about me."
uv run karen predict "Thank you so much, this made my day!" --json
uv run karen interactive
uv run karen evaluate --split dev             # default model: models/baseline/selected.txt
```

Real output:

```
input:   I'm fine, don't worry about me.
  caring          score=-0.0514 threshold=-0.6098 margin=+0.5584
score type: decision_function (not a probability)
model: baseline-svm (karen 0.1.0)  latency: 17.15 ms
note: an estimate of emotion expressed in the text, not a measurement of how anyone feels.
```

The output reports labels, raw scores, per-label thresholds and margins, the score type, model version and
latency, plus an `uncertain` flag. The flag is raised when no label passes its threshold, the fallback was
used, or a predicted label sits within 0.05 of its threshold. That fixed margin ignores score scale and is
a heuristic.

`--model` accepts a model directory or a `.joblib` file. Model files are pickles: only load ones you trust.

## Tests

`uv run --extra transformer --extra audio pytest` runs 77 tests (23 classical, 10 transformer with a tiny offline model, 44 audio with generated sounds) on a synthetic 900-example fixture. No dataset download or
full training is needed. GitHub Actions (`.github/workflows/tests.yml`) runs them on Python 3.11–3.13; the transformer job installs the CPU-only torch wheel. They cover dataset parsing and rejection of malformed rows, checksum mismatch, id-leakage
detection, multilabel encoding, both preprocessing modes, train-only vocabulary, sparse feature unions,
the threshold search against brute force, fallback, metrics and calibration, end-to-end training (beats
dummy), save/load round-trip, score-type labelling, prediction output and invalid input, and the CLI
(`predict`, `evaluate`, `interactive`, missing model).

## Limitations

- **Text only, single comments.** No conversation context, speaker history, prosody or facial
  signals. Irony and sarcasm are not modelled.
- **Dataset.** English Reddit comments annotated by a limited rater pool (see the GoEmotions paper for
  rater demographics and agreement). The labels reflect what raters read into a text, not what the author felt. Domain shift to other platforms, languages or spoken input is untested.
- **Rare labels.** grief, relief, pride and nervousness have 6–23 test examples, so their F1 values carry
  wide uncertainty.
- **Optimistic dev scores.** Thresholds and model choice both used dev. A nested or cross-validated
  threshold search would remove this bias.
- **Metrics.** Micro F1 is dominated by `neutral`. Macro F1 weights a 6-example label like a
  1,787-example one. Subset accuracy is harsh for multilabel data. Hamming loss looks good for any model that
  predicts few labels, because most pairs are negative. Report several metrics together.
- **Uncalibrated scores.** No model's scores should be read as probabilities. LogReg is closest.
- **Bag-of-n-grams.** No word order beyond bigrams and no semantics. Negation marking is a rule-based
  approximation.
- **Memory measurement.** Process-tree RSS was sampled, not traced, and RSS double-counts shared pages.

## Roadmap

v0.2.0 transformer fine-tuning (DistilBERT, done) · v0.3.0 speech emotion recognition (done) ·
v0.4.0 multimodal fusion · v0.5.0 real-time inference · v0.6.0 user-controlled memory · v0.7.0 response
generation · v0.8.0 communication styles · v0.9.0 optimisation · v1.0.0 documented research release.
Nothing after v0.3.0 exists yet.

## References

- Demszky, D., Movshovitz-Attias, D., Ko, J., Cowen, A., Nemade, G., & Ravi, S. (2020). GoEmotions: A Dataset of
  Fine-Grained Emotions. *Proceedings of the 58th Annual Meeting of the ACL*, 4040–4054.
  https://doi.org/10.18653/v1/2020.acl-main.372
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12(85), 2825–2830.
  https://jmlr.org/papers/v12/pedregosa11a.html
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *ICML*,
  PMLR 70, 1321–1330. https://proceedings.mlr.press/v70/guo17a.html. KAREN uses their equal-width-bin
  ECE, applied to pooled binary (example, label) pairs rather than top-class confidence.

## Licence

Code: MIT (see `LICENSE`). Data: GoEmotions (Demszky et al.), CREMA-D (ODbL/DbCL) and RAVDESS (CC BY-NC-SA 4.0)
are not included and are fetched from their sources; see the licence notes above. If you use the data, cite the papers.
