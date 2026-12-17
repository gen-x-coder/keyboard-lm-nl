"""Synthetic sentence generation: prompt building + response parsing.

Prompt and topics come from the language profile ([synthetic] in languages/<code>.toml).

The LLM call is injected as a `Callable[[str], str]`, so generation is fully
unit-testable with a fake client; the real Ollama HTTP client lives in
`cli/synthetic.py:_ollama_client` (marked `# pragma: no cover`). Synthetic data
covers registers and loanword/code-switching that web corpora under-represent.
"""

import re
from collections.abc import Callable, Iterator, Sequence

from . import language


def topics() -> tuple[str, ...]:
    """Default topics from the language profile's [synthetic] section."""
    return language.active().synthetic_topics


# Leading list markers an LLM tends to add despite instructions: "1. ", "2) ",
# "- ", "* ", "• " — one or more, in any combination.
_LIST_MARKER = re.compile(r"^\s*(?:\d+[.)]\s*|[-*•]\s+)+")


def build_prompt(topic: str, n: int) -> str:
    """The profile's instruction asking for `n` one-per-line sentences about `topic`."""
    prompt = language.active().synthetic_prompt
    if not prompt:
        raise ValueError(f"no [synthetic] prompt in the '{language.active().code}' profile")
    return prompt.format(n=n, topic=topic)


def parse_response(text: str, min_words: int = 3) -> list[str]:
    """Turn a raw LLM reply into clean training lines.

    Strips leading numbering/bullets and a pair of surrounding quotes, then keeps
    only lines with at least `min_words` words (drops fragments and headers).
    """
    lines: list[str] = []
    for raw in text.splitlines():
        line = _LIST_MARKER.sub("", raw).strip()
        if len(line) >= 2 and line[0] in "\"'" and line[-1] == line[0]:
            line = line[1:-1].strip()
        if len(line.split()) >= min_words:
            lines.append(line)
    return lines


def generate(
    client: Callable[[str], str],
    topics: Sequence[str],
    per_topic: int,
    min_words: int = 3,
) -> Iterator[str]:
    """Prompt `client` once per topic and yield the parsed lines, in order."""
    for topic in topics:
        yield from parse_response(client(build_prompt(topic, per_topic)), min_words)
