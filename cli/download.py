"""01_download: stream a text source to a local file.

A source is either a HuggingFace dataset (`path`) or plain-text files on the web
(`urls`). `main` (source resolution, line writing, limit, repeat) is unit-tested
with the loaders mocked; `_load_dataset` and `_open_url` do the real network work
and are marked `# pragma: no cover`.
"""

import argparse
import gzip
import io
import logging
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

from cli import _runtime
from keyboard_lm import sources

log = logging.getLogger("keyboard_lm")


def _load_dataset(source: sources.Source):  # pragma: no cover - network + datasets streaming
    import datasets

    kwargs = {"split": source.split, "streaming": True}
    if source.data_files:
        kwargs["data_files"] = source.data_files
    # datasets >= 4 removed loading-script support and warns/errors on this
    # argument, so only pass it for a source that explicitly needs it.
    if source.trust_remote_code:
        kwargs["trust_remote_code"] = True
    return datasets.load_dataset(source.path, source.config, **kwargs)


def _open_url(url: str):  # pragma: no cover - network
    import urllib.request

    req = urllib.request.Request(url, headers={"User-Agent": "keyboard-lm-nl"})
    return urllib.request.urlopen(req, timeout=60)


def _load_urls(source: sources.Source, opener: Callable = _open_url) -> Iterator[dict]:
    """Records {"text": line} from each plain-text file in turn (.gz is unpacked)."""
    for url in source.urls:
        log.info("fetching %s", url)
        with opener(url) as raw:
            stream = gzip.GzipFile(fileobj=raw) if url.endswith(".gz") else raw
            for line in io.TextIOWrapper(stream, encoding="utf-8", errors="replace"):
                yield {"text": line}


def _records(source: sources.Source):
    return _load_urls(source) if source.urls else _load_dataset(source)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Stream a text source (from the language profile).")
    p.add_argument("--source", required=True, help="A [[sources]] key from the profile.")
    p.add_argument("--output", required=True, help="Output file (one line per paragraph).")
    p.add_argument("--limit", type=int, default=None, help="Max lines to write (default: all).")
    _runtime.add_common_args(p)
    args = p.parse_args(argv)
    _runtime.configure(args)

    available = sources.get_sources()
    if args.source not in available:
        print(
            f"unknown source {args.source!r} for this language; choose from: "
            + ", ".join(sorted(available)),
            file=sys.stderr,
        )
        return 2
    source = available[args.source]
    out = Path(args.output)
    log.info("streaming %s -> %s (limit=%s)", args.source, out, args.limit)

    n = 0
    lines = sources.iter_lines(_records(source), source.text_field)
    with _runtime.atomic_output(out) as f:
        # A repeated source is written once, then copied: copies end up far
        # apart in the file, so training never sees a sentence twice in a row.
        first = f if source.repeat == 1 else tempfile.TemporaryFile("w+", encoding="utf-8")
        with first:
            for line in _runtime.progress(
                lines, desc=f"download {args.source}", log=log, total=args.limit
            ):
                first.write(line + "\n")
                n += 1
                if args.limit is not None and n >= args.limit:
                    break
            if first is not f:
                for _ in range(source.repeat):
                    first.seek(0)
                    shutil.copyfileobj(first, f)

    extra = f" ({n} different, each {source.repeat}x)" if source.repeat > 1 else ""
    print(f"wrote {n * source.repeat} lines{extra} from {args.source} -> {out}")
    return 0
