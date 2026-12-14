"""Feature extraction, classifiers, threshold tuning and the saved model artifact."""

import time
from dataclasses import dataclass, field

import joblib
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

from karen import __version__
from karen.preprocessing import preprocess_batch

# Keeps punctuation and emoji as their own tokens; the sklearn default drops them.
WORD_TOKENS = r"(?u)\w+|[^\w\s]"
FEATURES = ("word_1", "word_12", "char_25", "word12_char25")
MODELS = ("dummy", "nb", "logreg", "svm")


def build_features(name: str, max_features: int | None = None):
    def word(ngrams):
        return TfidfVectorizer(token_pattern=WORD_TOKENS, ngram_range=ngrams, min_df=2,
                               sublinear_tf=True, max_features=max_features, dtype=np.float32)

    def char():
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                               sublinear_tf=True, max_features=max_features, dtype=np.float32)

    if name == "word_1":
        return word((1, 1))
    if name == "word_12":
        return word((1, 2))
    if name == "char_25":
        return char()
    if name == "word12_char25":
        return FeatureUnion([("word", word((1, 2))), ("char", char())])
    raise ValueError(f"unknown feature set {name!r}; expected one of {FEATURES}")


def build_classifier(name: str, params: dict, seed: int = 0, n_jobs: int = 1):
    if name == "dummy":
        base = DummyClassifier(strategy="prior")
    elif name == "nb":
        base = MultinomialNB(**params)
    elif name == "logreg":
        base = LogisticRegression(solver="liblinear", random_state=seed, **params)
    elif name == "svm":
        base = LinearSVC(random_state=seed, **params)
    else:
        raise ValueError(f"unknown model {name!r}; expected one of {MODELS}")
    return OneVsRestClassifier(base, n_jobs=n_jobs)


def score_type(clf_name: str) -> str:
    return "decision_function" if clf_name == "svm" else "probability_uncalibrated"


def raw_scores(clf, X, kind: str) -> np.ndarray:
    s = clf.decision_function(X) if kind == "decision_function" else clf.predict_proba(X)
    return np.asarray(s, dtype=np.float64)


def best_threshold(scores: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Exact F1-maximising threshold for one label. Returns (threshold, f1).

    Sort scores descending; predicting the top k gives F1 = 2*tp_k / (k + P).
    Only cut points between distinct scores are valid (ties go together).
    """
    P = int(y.sum())
    if P == 0:
        return float(scores.max()) + 1.0, 0.0
    order = np.argsort(-scores, kind="stable")
    s, tp = scores[order], np.cumsum(y[order])
    k = np.arange(1, len(s) + 1)
    valid = np.append(s[:-1] > s[1:], True)
    f1 = np.where(valid, 2 * tp / (k + P), -1.0)
    i = int(np.argmax(f1))
    thr = s[i] if i == len(s) - 1 else (s[i] + s[i + 1]) / 2
    return float(thr), float(f1[i])


def tune_thresholds(S: np.ndarray, Y: np.ndarray, mode: str) -> np.ndarray:
    """per_label: maximise each label's F1. global: one threshold maximising micro F1.
    default: 0.5 for every label (only meaningful for [0, 1] scores)."""
    if mode == "default":
        return np.full(S.shape[1], 0.5)
    if mode == "per_label":
        return np.array([best_threshold(S[:, j], Y[:, j])[0] for j in range(S.shape[1])])
    if mode == "global":
        return np.full(S.shape[1], best_threshold(S.ravel(), Y.ravel())[0])
    raise ValueError(f"unknown threshold mode {mode!r}")


def apply_thresholds(S: np.ndarray, thresholds: np.ndarray, fallback: bool) -> tuple[np.ndarray, np.ndarray]:
    """Returns (binary predictions, bool mask of rows that used the top-1 fallback)."""
    margin = S - thresholds
    Y = (margin >= 0).astype(np.int8)
    empty = Y.sum(1) == 0
    if fallback and empty.any():
        Y[np.where(empty)[0], margin[empty].argmax(1)] = 1
    return Y, empty if fallback else np.zeros(len(S), bool)


@dataclass
class KarenModel:
    pipeline: Pipeline
    thresholds: np.ndarray
    fallback: bool
    labels: list[str]
    score_type: str
    meta: dict = field(default_factory=dict)

    @classmethod
    def assemble(cls, prep_mode, vectorizer, clf, clf_name, thresholds, fallback, labels, meta):
        pipe = Pipeline([
            ("preprocess", FunctionTransformer(preprocess_batch, kw_args={"mode": prep_mode})),
            ("features", vectorizer),
            ("clf", clf),
        ])
        meta = {"karen_version": __version__, "sklearn_version": sklearn.__version__, **meta}
        return cls(pipe, np.asarray(thresholds), fallback, list(labels), score_type(clf_name), meta)

    def scores(self, texts) -> np.ndarray:
        X = self.pipeline[:-1].transform(texts)
        return raw_scores(self.pipeline[-1], X, self.score_type)

    def predict(self, texts) -> np.ndarray:
        return apply_thresholds(self.scores(texts), self.thresholds, self.fallback)[0]

    def explain(self, text: str) -> dict:
        """Single-text prediction with scores, margins and latency."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("input text must be a non-empty string")
        t0 = time.perf_counter()
        S = self.scores([text])
        Y, used_fallback = apply_thresholds(S, self.thresholds, self.fallback)
        latency_ms = (time.perf_counter() - t0) * 1000
        s, margin = S[0], S[0] - self.thresholds
        predicted = [
            {"label": self.labels[j], "score": round(float(s[j]), 4), "threshold": round(float(self.thresholds[j]), 4),
             "margin": round(float(margin[j]), 4)}
            for j in np.argsort(-margin) if Y[0, j]
        ]
        return {
            "input": text,
            "predicted": predicted,
            "score_type": self.score_type,
            # shortcut: fixed 0.05 margin ignores per-model score scale; replace with dev-calibrated bands.
            "uncertain": bool(used_fallback[0]) or not predicted or any(abs(p["margin"]) < 0.05 for p in predicted),
            "fallback_used": bool(used_fallback[0]),
            "model_version": self.meta.get("name", "unknown"),
            "karen_version": self.meta.get("karen_version"),
            "latency_ms": round(latency_ms, 2),
        }

    def save(self, path):
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path) -> "KarenModel":
        # joblib uses pickle: only load model files you produced or trust.
        model = joblib.load(path)
        if not isinstance(model, KarenModel):
            raise TypeError(f"{path} is not a KarenModel artifact")
        return model
