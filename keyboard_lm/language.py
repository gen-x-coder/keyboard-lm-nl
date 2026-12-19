"""Language profiles: everything language-specific, loaded from languages/<code>.toml.

The rest of the library asks `active()` for the current language at call time,
so the same code trains Dutch, Polish or any other Latin-script language. The
CLIs pick the language with `--lang` (default: $KBLM_LANG, else "nl").

A profile is plain data (see languages/nl.toml for the annotated reference). This
module parses and *validates* it up front, with messages aimed at someone
editing the TOML by hand, so a typo fails at load time instead of hours into a
training run.
"""

from __future__ import annotations

import os
import string
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

LANGUAGES_DIR = Path(__file__).resolve().parent.parent / "languages"
DEFAULT_LANG = "nl"
ENV_VAR = "KBLM_LANG"

_ASCII_LOWER = set(string.ascii_lowercase)
MODEL_INFO_KEYS = ("description", "author", "license")


class ProfileError(ValueError):
    """A language profile is missing something or contains an invalid value."""


@dataclass(frozen=True)
class Source:
    """Where a source's lines come from: a HuggingFace streaming dataset (`path`)
    or plain-text files on the web (`urls`, one sentence per line, .gz allowed)."""

    key: str  # name in the app / CLI
    path: str | None  # HF dataset path, e.g. "allenai/c4"; None for a `urls` source
    config: str | None  # HF config / subset name
    split: str
    text_field: str  # may be dotted, e.g. "translation.nl"
    trust_remote_code: bool = False
    data_files: str | None = None  # pin one file when a repo holds several
    limit: int | None = None  # default number of lines the app downloads
    urls: tuple[str, ...] = ()  # plain-text files instead of a HF dataset
    repeat: int = 1  # write the lines this many times (weight for a small source)


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    fold: Mapping[str, str]  # accented letter -> base latin, both cases
    function_words: frozenset[str]
    accents_mark_language: bool
    abbreviations: Mapping[str, str]
    sources: Mapping[str, Source]
    accent_benchmark: tuple[tuple[str, str], ...]
    next_word_benchmark: tuple[tuple[str, str], ...]
    synthetic_prompt: str
    synthetic_topics: tuple[str, ...]
    model_info: Mapping[str, str] = field(default_factory=dict)  # description/author/license
    path: Path | None = None
    accents: frozenset[str] = field(init=False)
    letters: frozenset[str] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "accents", frozenset(self.fold))
        object.__setattr__(self, "letters", frozenset(string.ascii_letters) | frozenset(self.fold))

    def fold_to_ascii(self, text: str) -> str:
        fold = self.fold
        return "".join(fold.get(ch, ch) for ch in text)


# ── parsing ───────────────────────────────────────────────────────────────────


def _req(data: Mapping, key: str, where: str, kind: type = str):
    if key not in data:
        raise ProfileError(f"{where}: '{key}' is missing")
    value = data[key]
    if not isinstance(value, kind):
        raise ProfileError(f"{where}: '{key}' must be a {kind.__name__}")
    return value


def _pairs(raw: object, where: str) -> tuple[tuple[str, str], ...]:
    if not isinstance(raw, list):
        raise ProfileError(f"{where}: must be a list of [input, expected] pairs")
    out = []
    for item in raw:
        if not (
            isinstance(item, list) and len(item) == 2 and all(isinstance(x, str) for x in item)
        ):
            raise ProfileError(f"{where}: {item!r} is not an [input, expected] pair")
        out.append((item[0], item[1]))
    return tuple(out)


def parse(data: Mapping, path: Path | None = None) -> Language:
    """Build a validated `Language` from a parsed TOML mapping."""
    where = str(path) if path else "profile"
    code = _req(data, "code", where)
    name = data.get("name", code)

    fold: dict[str, str] = {}
    for letter, base in dict(data.get("accents", {})).items():
        if len(letter) != 1 or not isinstance(base, str) or not base:
            raise ProfileError(f"{where} [accents]: '{letter}' = {base!r} is invalid")
        if not set(base) <= _ASCII_LOWER:
            raise ProfileError(f"{where} [accents]: '{letter}' must map to a-z, not to {base!r}")
        fold[letter.lower()] = base
        fold[letter.upper()] = base.upper() if len(letter.upper()) == 1 else base
    # Some letters upper-case to two chars (ß -> SS); keep only 1-char keys.
    fold = {k: v for k, v in fold.items() if len(k) == 1}

    detect = dict(data.get("detect", {}))
    words = detect.get("function_words", [])
    if not words or not all(isinstance(w, str) for w in words):
        raise ProfileError(f"{where} [detect]: 'function_words' must be a non-empty list")
    accents_mark = bool(detect.get("accents_mark_language", False))

    abbreviations = {str(k).lower(): str(v) for k, v in dict(data.get("abbreviations", {})).items()}

    sources: dict[str, Source] = {}
    for i, raw in enumerate(data.get("sources", [])):
        w = f"{where} [[sources]] #{i + 1}"
        key = _req(raw, "key", w)
        if key in sources:
            raise ProfileError(f"{w}: key '{key}' appears twice")
        limit = raw.get("limit")
        if limit is not None and (not isinstance(limit, int) or limit <= 0):
            raise ProfileError(f"{w}: 'limit' must be a positive number")
        repeat = raw.get("repeat", 1)
        if not isinstance(repeat, int) or not 1 <= repeat <= 100:
            raise ProfileError(f"{w}: 'repeat' must be a whole number from 1 to 100")
        urls = raw.get("urls")
        if urls is not None:
            if not urls or not all(isinstance(u, str) and "://" in u for u in urls):
                raise ProfileError(f"{w}: 'urls' must be a non-empty list of web addresses")
            if "path" in raw:
                raise ProfileError(f"{w}: give either 'path' or 'urls', not both")
            src_path, text_field, urls = None, "text", tuple(urls)
        else:
            src_path, text_field, urls = _req(raw, "path", w), _req(raw, "field", w), ()
        sources[key] = Source(
            key=key,
            path=src_path,
            config=raw.get("config"),
            split=raw.get("split", "train"),
            text_field=text_field,
            trust_remote_code=bool(raw.get("trust_remote_code", False)),
            data_files=raw.get("files"),
            limit=limit,
            urls=urls,
            repeat=repeat,
        )
    if not sources:
        raise ProfileError(f"{where}: no [[sources]] given")

    bench = dict(data.get("benchmarks", {}))
    accent_bench = _pairs(bench.get("accents", []), f"{where} [benchmarks] accents")
    next_bench = _pairs(bench.get("next_word", []), f"{where} [benchmarks] next_word")

    synth = dict(data.get("synthetic", {}))
    prompt = synth.get("prompt", "")
    if prompt and ("{n}" not in prompt or "{topic}" not in prompt):
        raise ProfileError(f"{where} [synthetic]: 'prompt' must contain {{n}} and {{topic}}")
    topics = tuple(synth.get("topics", []))

    model_info = {}
    for key, value in dict(data.get("model", {})).items():
        if key not in MODEL_INFO_KEYS:
            raise ProfileError(
                f"{where} [model]: unknown field '{key}' (choose from {', '.join(MODEL_INFO_KEYS)})"
            )
        if not isinstance(value, str):
            raise ProfileError(f"{where} [model]: '{key}' must be text")
        model_info[key] = value

    lang = Language(
        code=code,
        name=name,
        fold=fold,
        function_words=frozenset(w.lower() for w in words),
        accents_mark_language=accents_mark,
        abbreviations=abbreviations,
        sources=sources,
        accent_benchmark=accent_bench,
        next_word_benchmark=next_bench,
        synthetic_prompt=prompt,
        synthetic_topics=topics,
        model_info=model_info,
        path=path,
    )
    for typed, truth in accent_bench:
        if lang.fold_to_ascii(truth).lower() != typed:
            raise ProfileError(
                f"{where} [benchmarks] accents: '{typed}' is not '{truth}' without accents"
            )
    return lang


# ── loading / the active language ─────────────────────────────────────────────


def profile_path(code_or_path: str) -> Path:
    """'nl' -> languages/nl.toml; an existing path is used as-is."""
    p = Path(code_or_path)
    if p.suffix == ".toml" or p.exists():
        return p
    return LANGUAGES_DIR / f"{code_or_path}.toml"


def load(code_or_path: str) -> Language:
    path = profile_path(code_or_path)
    if not path.is_file():
        known = ", ".join(c for c, _ in available()) or "none"
        raise ProfileError(f"language profile not found: {path} (available: {known})")
    with path.open("rb") as f:
        try:
            data = tomllib.load(f)
        except tomllib.TOMLDecodeError as e:
            raise ProfileError(f"{path}: not valid TOML ({e})") from e
    return parse(data, path)


def available() -> list[tuple[str, str]]:
    """(code, name) of every profile in languages/, sorted by code. Broken profiles
    are listed with their error instead of a name, so the app can show them."""
    out = []
    for p in sorted(LANGUAGES_DIR.glob("*.toml")):
        try:
            lang = load(str(p))
            out.append((lang.code, lang.name))
        except ProfileError as e:
            out.append((p.stem, f"ERROR: {e}"))
    return out


_active: Language | None = None


def use(code_or_path: str | Language) -> Language:
    """Make a language the active one for this process and return it."""
    global _active
    _active = code_or_path if isinstance(code_or_path, Language) else load(code_or_path)
    return _active


def active() -> Language:
    """The active language; loads $KBLM_LANG (or "nl") on first use."""
    if _active is None:
        return use(os.environ.get(ENV_VAR) or DEFAULT_LANG)
    return _active
