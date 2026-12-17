import pytest

from keyboard_lm import filters


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Ik kom er zo aan", True),
        ("Dat is niet zo handig", True),
        ("Heb je de meeting al gecheckt? Het is morgen", True),
        ("the quick brown fox", False),  # English
        ("c'est la vie en rose", False),  # French: "en"/"la" are not markers
        ("", False),
    ],
)
def test_looks_like_language(text, expected):
    assert filters.looks_like_language(text) is expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Привет мир", True),
        ("Γειά σου", True),
        ("日本語", True),
        ("gewone Nederlandse zin", False),
    ],
)
def test_has_foreign_script(text, expected):
    assert filters.has_foreign_script(text) is expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Das ist größer", True),  # ö is fine, ß is not Dutch
        ("łódź", True),  # Polish letters
        ("São Paulo", True),  # ã
        ("ideeën café coördinatie", False),  # all Dutch
        ("plain ascii", False),
    ],
)
def test_has_foreign_latin(text, expected):
    assert filters.has_foreign_latin(text) is expected


def test_has_foreign_latin_ignores_non_letters():
    # Symbols/emoji have no LATIN name -> not flagged.
    assert filters.has_foreign_latin("123 !? 😀") is False
    # Characters without a unicode name (control chars) are skipped, not crashed on.
    assert filters.has_foreign_latin("a\x01b") is False


def test_expand_abbreviations():
    assert filters.expand_abbreviations("bijv. een kat enz.") == "bijvoorbeeld een kat enzovoort"
    assert filters.expand_abbreviations("Ik heb o.a. een hond") == "Ik heb onder andere een hond"
    assert filters.expand_abbreviations("Bijv. morgen") == "bijvoorbeeld morgen"
    assert filters.expand_abbreviations("zonder afkortingen") == "zonder afkortingen"


def test_polish_profile_uses_accents_as_language_signal(polish):
    # pl sets accents_mark_language: a Polish letter alone keeps the line.
    assert filters.looks_like_language("zażółć gęślą jaźń") is True
    assert filters.looks_like_language("Dat is een kat") is False
    assert filters.has_foreign_latin("ideeën") is True  # ë is not Polish
    assert filters.expand_abbreviations("np. kot") == "na przykład kot"
