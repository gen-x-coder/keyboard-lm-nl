"""Language filters for cleaning: is this line in the active language?

We KEEP the language's own accented letters and DROP other scripts and foreign
latin diacritics (for Dutch: ß, ł, č, ã ...), while leaving plain ASCII English
alone (keyboard text mixes English freely: "even checken of de meeting doorgaat").

Detection relies on distinctly-native function words from the profile. For
languages where any accented letter is itself a strong signal (Polish), the
profile sets `accents_mark_language = true`.
"""

import re
import string
import unicodedata

from . import language

_FOREIGN_SCRIPT_RE = re.compile(
    "["
    "Ͱ-Ͽ"  # Greek
    "Ѐ-ӿ"  # Cyrillic
    "԰-֏"  # Armenian
    "֐-׿"  # Hebrew
    "؀-ۿ"  # Arabic
    "ऀ-ॿ"  # Devanagari
    "぀-ヿ"  # Hiragana + Katakana
    "㐀-䶿"  # CJK Extension A
    "一-鿿"  # CJK Unified
    "가-힯"  # Hangul
    "]"
)


def has_foreign_script(text: str) -> bool:
    """True if `text` contains Cyrillic/Greek/CJK/Arabic/Hebrew/etc. characters."""
    return bool(_FOREIGN_SCRIPT_RE.search(text))


def has_foreign_latin(text: str) -> bool:
    """True if `text` contains a latin letter with a diacritic that the active
    language does not use. Plain ASCII and the language's own accents are fine."""
    letters = language.active().letters
    for ch in text:
        if ch in letters:
            continue
        try:
            name = unicodedata.name(ch)
        except ValueError:
            continue
        if name.startswith("LATIN"):
            return True
    return False


def looks_like_language(text: str) -> bool:
    """Cheap language gate: a native function word (or, if the profile says so,
    any native accented letter) is enough to keep a line."""
    lang = language.active()
    if lang.accents_mark_language and any(ch in lang.accents for ch in text):
        return True
    tokens = {t.strip(string.punctuation).lower() for t in text.split()}
    return bool(tokens & lang.function_words)


def expand_abbreviations(text: str) -> str:
    """Expand the profile's abbreviations token-by-token (case-insensitive)."""
    abbreviations = language.active().abbreviations
    return " ".join(abbreviations.get(tok.lower(), tok) for tok in text.split(" "))
