"""Configurable text normalisation. Stateless, so it cannot leak information between splits.

Stop words and punctuation are deliberately kept: "not", "!" and "?" carry emotion.
Lowercasing and tokenisation are left to the TF-IDF vectoriser.
"""

import re
import unicodedata

MODES = ("minimal", "extended")

_WS = re.compile(r"\s+")
_URL = re.compile(r"(https?://\S+|www\.\S+)", re.I)
_CONTRACTIONS = [
    (re.compile(r"\bwon't\b", re.I), "will not"),
    (re.compile(r"\bcan't\b", re.I), "can not"),
    (re.compile(r"\bain't\b", re.I), "is not"),
    (re.compile(r"n't\b", re.I), " not"),
    (re.compile(r"'re\b", re.I), " are"),
    (re.compile(r"'m\b", re.I), " am"),
    (re.compile(r"'ve\b", re.I), " have"),
    (re.compile(r"'ll\b", re.I), " will"),
    (re.compile(r"'d\b", re.I), " would"),
]
_NEGATORS = {"not", "no", "never", "nothing", "nobody", "none", "neither", "nor", "cannot", "without"}
_CLAUSE_END = re.compile(r"[.,!?;:]")
_TOKEN = re.compile(r"\w+|[^\w\s]")


def _is_emoji(ch: str) -> bool:
    return ord(ch) >= 0x2190 and unicodedata.category(ch) == "So"


def _emoji_to_token(ch: str) -> str:
    name = unicodedata.name(ch, "").lower().replace(" ", "_").replace("-", "_")
    return f" emoji_{name} " if name else " "


def mark_negation(text: str) -> str:
    """Prefix tokens after a negator with NOT_ until the next clause punctuation."""
    out, negated = [], False
    for tok in _TOKEN.findall(text):
        if _CLAUSE_END.fullmatch(tok):
            negated = False
            out.append(tok)
        elif negated and tok[0].isalnum():
            out.append("NOT_" + tok)
        else:
            out.append(tok)
            if tok.lower() in _NEGATORS:
                negated = True
    return " ".join(out)


def preprocess(text: str, mode: str = "minimal") -> str:
    if mode not in MODES:
        raise ValueError(f"unknown preprocessing mode {mode!r}; expected one of {MODES}")
    text = unicodedata.normalize("NFKC", text)
    if mode == "extended":
        text = text.replace("’", "'").replace("‘", "'")
        text = _URL.sub(" URL ", text)
        text = "".join(_emoji_to_token(c) if _is_emoji(c) else c for c in text)
        for pattern, repl in _CONTRACTIONS:
            text = pattern.sub(repl, text)
        text = mark_negation(text)
    return _WS.sub(" ", text).strip()


def preprocess_batch(texts, mode: str = "minimal") -> list[str]:
    return [preprocess(t, mode) for t in texts]
