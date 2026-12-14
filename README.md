# KAREN

**Knowledge-Aware Responsive Emotional Network**: beyond understanding words, towards understanding humans.

KAREN is a research project on emotion recognition for supportive human-AI communication. The name comes
from Karen, Plankton's computer wife in *SpongeBob SquarePants*, and from the question: *what if Plankton wasn't
so weird after all?* The long-term goal is a local-first system that estimates emotional signals from text and
speech and adapts its communication, while staying transparent that it is an AI.

**Status: v0.2.0, a fine-tuned DistilBERT compared against the v0.1.0 classical baseline for multilabel text
emotion classification.**
Everything below that is marked *implemented* exists in this repository and was run; numbers are copied from
the committed experiment outputs in `experiments/`.

Emotion predictions are uncertain estimates of the emotion *expressed in a piece of text*. They are not
measurements of how a person feels and not a psychological assessment.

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
| Speech, multimodal fusion, memory, response generation, styles | planned (v0.3.0+), not started |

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

`uv run pytest` runs 33 tests (23 classical, 10 transformer with a tiny offline model) on a synthetic 900-example fixture. No dataset download or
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

v0.2.0 transformer fine-tuning (DistilBERT, done) · v0.3.0 speech emotion recognition ·
v0.4.0 multimodal fusion · v0.5.0 real-time inference · v0.6.0 user-controlled memory · v0.7.0 response
generation · v0.8.0 communication styles · v0.9.0 optimisation · v1.0.0 documented research release.
Nothing after v0.2.0 exists yet.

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

Code: MIT (see `LICENSE`). Data: GoEmotions by Demszky et al. (Google Research), not included in this
repository and fetched from its source. See the dataset licence note above. If you use the data, cite the paper.
