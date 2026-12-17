"""Streaming text sources (from the language profile) + record→line extraction.

The heavy `datasets.load_dataset(..., streaming=True)` call lives in the CLI
(`cli/download.py:_load_dataset`, marked `# pragma: no cover`); everything here
operates on plain record mappings, so it is fully unit-testable with in-memory
dicts. Each source streams records; `iter_lines` turns a record's text field
into one-line-per-paragraph training input for the cleaner (`02`).
"""

from collections.abc import Iterable, Iterator, Mapping

from . import language
from .language import Source

__all__ = ["Source", "get_field", "get_sources", "iter_lines"]


def get_sources() -> Mapping[str, Source]:
    """The active language's [[sources]], keyed by name."""
    return language.active().sources


def get_field(record: Mapping[str, object], path: str) -> object:
    """Look up a possibly dotted field path ("translation.nl") in a record.
    Returns None if any step is missing or not a mapping."""
    value: object = record
    for part in path.split("."):
        if not isinstance(value, Mapping):
            return None
        value = value.get(part)
    return value


def iter_lines(records: Iterable[Mapping[str, object]], text_field: str) -> Iterator[str]:
    """Yield stripped, non-empty lines from each record's `text_field`.

    Records whose field is missing or not a string are skipped; multi-paragraph
    text is split so each yielded item is a single line the cleaner can judge.
    """
    for record in records:
        value = get_field(record, text_field)
        if not isinstance(value, str):
            continue
        for line in value.splitlines():
            line = line.strip()
            if line:
                yield line
