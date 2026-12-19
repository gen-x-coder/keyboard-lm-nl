import copy

import pytest

from keyboard_lm import language
from keyboard_lm.language import ProfileError

MINIMAL = {
    "code": "xx",
    "name": "Test",
    "accents": {"é": "e", "ß": "ss"},
    "detect": {"function_words": ["het"]},
    "sources": [{"key": "a", "path": "org/a", "field": "text", "limit": 10}],
    "benchmarks": {"accents": [["cafe", "café"]], "next_word": [["tot", "ziens"]]},
    "synthetic": {"prompt": "{n} zinnen over {topic}", "topics": ["x"]},
}


def _parse(**changes):
    data = copy.deepcopy(MINIMAL)
    for key, value in changes.items():
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
    return language.parse(data)


def test_parse_minimal_profile():
    lang = _parse()
    assert (lang.code, lang.name) == ("xx", "Test")
    assert lang.fold["é"] == "e" and lang.fold["É"] == "E"
    assert lang.fold["ß"] == "ss"  # upper-case ß is "SS" (2 chars) -> only lower kept
    assert "SS" not in lang.fold
    assert lang.sources["a"].limit == 10 and lang.sources["a"].split == "train"
    assert lang.accent_benchmark == (("cafe", "café"),)
    assert "é" in lang.letters and "q" in lang.letters


def test_name_defaults_to_code_and_optional_sections_may_be_missing():
    lang = _parse(name=None, synthetic=None, benchmarks=None, accents=None)
    assert lang.name == "xx"
    assert lang.synthetic_prompt == "" and lang.accent_benchmark == ()


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"code": None}, "'code' is missing"),
        ({"code": 5}, "must be a str"),
        ({"accents": {"é": ""}}, "invalid"),
        ({"accents": {"ab": "a"}}, "invalid"),
        ({"accents": {"é": "É"}}, "must map to a-z"),
        ({"detect": {"function_words": []}}, "function_words"),
        ({"sources": []}, "no [[sources]]"),
        ({"sources": [{"key": "a", "path": "p", "field": "f"}] * 2}, "appears twice"),
        ({"sources": [{"key": "a", "path": "p", "field": "f", "limit": 0}]}, "positive"),
        ({"sources": [{"key": "a", "field": "f"}]}, "'path' is missing"),
        ({"sources": [{"key": "a", "urls": []}]}, "non-empty list of web addresses"),
        ({"sources": [{"key": "a", "urls": ["no-scheme.txt"]}]}, "web addresses"),
        ({"sources": [{"key": "a", "path": "p", "urls": ["https://x/a.txt"]}]}, "not both"),
        ({"sources": [{"key": "a", "path": "p", "field": "f", "repeat": 0}]}, "1 to 100"),
        ({"sources": [{"key": "a", "path": "p", "field": "f", "repeat": 2.5}]}, "1 to 100"),
        ({"benchmarks": {"accents": "x"}}, "list"),
        ({"benchmarks": {"accents": [["a"]]}}, "not an [input, expected] pair"),
        ({"benchmarks": {"accents": [["cafe", "thé"]]}}, "not 'thé' without accents"),
        ({"synthetic": {"prompt": "zonder plekken"}}, "{n} and {topic}"),
        ({"model": {"maker": "x"}}, "unknown field 'maker'"),
        ({"model": {"author": 5}}, "must be text"),
    ],
)
def test_parse_rejects_mistakes_with_a_readable_message(changes, message):
    with pytest.raises(ProfileError, match=message.replace("[", r"\[").replace("{", r"\{")):
        _parse(**changes)


def test_bundled_profiles_load_and_are_listed():
    codes = dict(language.available())
    assert codes["nl"] == "Nederlands" and codes["pl"] == "Polski"
    for code in ("nl", "pl"):
        lang = language.load(code)
        assert lang.code == code and lang.sources and lang.path.name == f"{code}.toml"


def test_load_errors(tmp_path):
    with pytest.raises(ProfileError, match="not found.*available: .*nl"):
        language.load("zz")
    bad = tmp_path / "bad.toml"
    bad.write_text("code = ", encoding="utf-8")
    with pytest.raises(ProfileError, match="not valid TOML"):
        language.load(str(bad))


def test_available_reports_broken_profiles(tmp_path, monkeypatch):
    (tmp_path / "ok.toml").write_text(
        (language.LANGUAGES_DIR / "nl.toml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tmp_path / "kapot.toml").write_text("code = 'kapot'\n", encoding="utf-8")
    monkeypatch.setattr(language, "LANGUAGES_DIR", tmp_path)
    found = dict(language.available())
    assert found["nl"] == "Nederlands"
    assert found["kapot"].startswith("ERROR:")


def test_profile_path_accepts_codes_and_paths(tmp_path):
    assert language.profile_path("nl") == language.LANGUAGES_DIR / "nl.toml"
    assert language.profile_path("x/y.toml").name == "y.toml"
    assert language.profile_path(str(tmp_path)) == tmp_path  # existing path as-is


def test_active_loads_env_language_lazily(monkeypatch):
    monkeypatch.setattr(language, "_active", None)
    monkeypatch.setenv(language.ENV_VAR, "pl")
    assert language.active().code == "pl"
    language.use(language.load("nl"))  # a Language object is accepted as-is
    assert language.active().code == "nl"


def test_model_info_is_optional_and_parsed():
    assert _parse().model_info == {}
    info = {"description": "d", "author": "a", "license": "l"}
    assert _parse(model=info).model_info == info
    assert language.load("nl").model_info["author"] == "Lucas Bonsel"


def test_url_source_with_repeat():
    urls = ["https://x/a.txt", "https://x/b.gz"]
    lang = _parse(sources=[{"key": "cv", "urls": urls, "repeat": 3}])
    src = lang.sources["cv"]
    assert src.path is None and src.text_field == "text"
    assert src.urls == ("https://x/a.txt", "https://x/b.gz") and src.repeat == 3
    assert _parse().sources["a"].urls == () and _parse().sources["a"].repeat == 1
