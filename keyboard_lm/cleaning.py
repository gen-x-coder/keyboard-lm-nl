"""Per-line cleaning: pure `clean_line(str) -> str | None` decisions.

Returning None means "drop this line". `clean_lines` first cuts paragraphs that
are too long (common in web text) into groups of whole sentences, so they are
used instead of thrown away. The function is pure and side-effect-free
so it is 100% unit-testable; the CLI (02_clean_training_data.py) wraps it with
multiprocessing + checkpoint/resume.
"""

import re

from .filters import (
    expand_abbreviations,
    has_foreign_latin,
    has_foreign_script,
    looks_like_language,
)

MIN_WORDS = 3
MAX_WORDS = 60
MAX_CHARS = 600  # longer = junk without spaces (base64, minified code, glued URLs)
MAX_DIGIT_RATIO = 0.30
MAX_CAPS_RATIO = 0.50

_URL_RE = re.compile(r"(?:https?://|www\.)\S+")
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_WS_RE = re.compile(r"\s+")

_PUNCT_NORMALIZE = {
    ord("„"): '"',
    ord("”"): '"',
    ord("“"): '"',
    ord("‟"): '"',
    ord("«"): '"',
    ord("»"): '"',
    ord("‘"): "'",
    ord("’"): "'",
    ord("‚"): "'",
    ord("–"): "-",
    ord("—"): "-",
    ord("―"): "-",
    ord("…"): "...",
}


def normalize(text: str) -> str:
    """Strip control chars, drop URLs/emails, normalize quotes/dashes, collapse
    whitespace."""
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _CONTROL_RE.sub("", text)
    text = text.translate(_PUNCT_NORMALIZE)
    return _WS_RE.sub(" ", text).strip()


def clean_line(line: str) -> str | None:
    """Return a cleaned line in the active language, or None to drop it."""
    text = normalize(line)
    if not text:
        return None

    if has_foreign_script(text) or has_foreign_latin(text):
        return None

    words = text.split()
    if len(words) < MIN_WORDS or len(words) > MAX_WORDS or len(text) > MAX_CHARS:
        return None

    non_space = [c for c in text if not c.isspace()]
    digits = sum(c.isdigit() for c in non_space)
    if digits / len(non_space) > MAX_DIGIT_RATIO:
        return None

    alpha = [c for c in non_space if c.isalpha()]
    if alpha and sum(c.isupper() for c in alpha) / len(alpha) > MAX_CAPS_RATIO:
        return None

    if not looks_like_language(text):
        return None

    return expand_abbreviations(text)


# A sentence ends at . ! or ? followed by space and something that starts a new
# sentence: a capital (incl. accented / Latin Extended-A, so Ł and É count), a
# digit, or an opening quote/parenthesis before one.
_SENTENCE_END_RE = re.compile(
    r"(?<=[.!?])\s+(?=[\"'(]?[A-Z0-9\u00c0-\u00d6\u00d8-\u00de\u0100-\u017e])"
)


def split_long(text: str, max_words: int = MAX_WORDS) -> list[str]:
    """Split a paragraph longer than `max_words` into groups of consecutive
    whole sentences, each at most `max_words` long where possible. Short text
    comes back unchanged; a single over-long sentence stays one (too long) item,
    which `clean_line` then drops."""
    if len(text.split()) <= max_words:
        return [text]
    groups: list[str] = []
    current: list[str] = []
    count = 0
    for sentence in _SENTENCE_END_RE.split(text):
        n = len(sentence.split())
        if current and count + n > max_words:
            groups.append(" ".join(current))
            current, count = [], 0
        current.append(sentence)
        count += n
    groups.append(" ".join(current))
    return groups


def clean_lines(line: str) -> list[str]:
    """Clean one raw line into zero or more training lines (see `split_long`)."""
    text = normalize(line)
    if not text:
        return []
    out = []
    for part in split_long(text):
        cleaned = clean_line(part)
        if cleaned is not None:
            out.append(cleaned)
    return out
