"""Accent folding for the active language.

FUTO Keyboard's autocorrect/swipe path only knows base-latin characters
<CHAR_A>..<CHAR_Z> (TrainingDataGenerator.kt: permittedCharacters =
"abcdefghijklmnopqrstuvwxyz'-"). The user types base letters on the main layer
(accents via long-press) and swipe traces base letters. So the model must learn:

    base-latin input  ->  correctly-spelled word *with* its accents
    (nl: ideeen -> ideeën, belgie -> België;  pl: lozko -> łóżko)

The XBU generator folds the *input* side to base latin (this module) while
keeping the *truth* side intact. Which letters fold to what comes from the
language profile's [accents] table (languages/<code>.toml).
"""

from . import language


def fold_to_ascii(text: str) -> str:
    """Replace the active language's accented letters with base latin, preserving case."""
    return language.active().fold_to_ascii(text)


def has_diacritic(text: str) -> bool:
    """True if `text` contains at least one accented letter of the active language."""
    accents = language.active().accents
    return any(ch in accents for ch in text)
