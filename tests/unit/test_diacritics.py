import pytest

from keyboard_lm import diacritics


@pytest.mark.parametrize(
    "src,expected",
    [
        ("ideeën", "ideeen"),
        ("België", "Belgie"),
        ("café", "cafe"),
        ("reünie", "reunie"),
        ("coördinatie", "coordinatie"),
        ("crème brûlée", "creme brulee"),
        ("vóór dáár", "voor daar"),
        ("façade", "facade"),
        ("ĲSSEL", "IJSSEL"),
        ("ĳs", "ijs"),
        ("ÀÁÂÄÈÉÊËÌÍÎÏÒÓÔÖÙÚÛÜÇÑ", "AAAAEEEEIIIIOOOOUUUUCN"),
    ],
)
def test_fold_to_ascii_folds_each_accent_preserving_case(src, expected):
    assert diacritics.fold_to_ascii(src) == expected


def test_fold_leaves_non_dutch_characters_untouched():
    # ASCII, punctuation, digits and foreign diacritics pass through.
    assert diacritics.fold_to_ascii("hallo, wereld 123") == "hallo, wereld 123"
    assert diacritics.fold_to_ascii("łdź ß ø") == "łdź ß ø"


def test_fold_is_idempotent():
    text = "De financiële coördinatie van ideeën in België"
    once = diacritics.fold_to_ascii(text)
    assert diacritics.fold_to_ascii(once) == once


def test_has_diacritic():
    assert diacritics.has_diacritic("ideeën") is True
    assert diacritics.has_diacritic("Één keer") is True
    assert diacritics.has_diacritic("ideeen") is False
    assert diacritics.has_diacritic("") is False


def test_polish_profile_folds_polish_letters(polish):
    assert diacritics.fold_to_ascii("Zażółć gęślą jaźń") == "Zazolc gesla jazn"
    assert diacritics.fold_to_ascii("café") == "café"  # é is not Polish


def test_profile_letter_sets_are_consistent(dutch):
    # Every accent has a fold entry, and fold targets are base latin a-z.
    for ch in dutch.accents:
        assert all(c in "abcdefghijklmnopqrstuvwxyz" for c in dutch.fold[ch].lower())
    assert "a" in dutch.letters and "A" in dutch.letters
    assert "ë" in dutch.letters and "Ë" in dutch.letters
    assert "ł" not in dutch.letters
    assert "ß" not in dutch.letters
