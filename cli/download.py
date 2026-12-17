"""01_download: stream a HuggingFace text source to a local file.

`main` (source resolution, line writing, limit) is unit-tested with the dataset
loader mocked; `_load_dataset` does the real `datasets` streaming download and is
marked `# pragma: no cover` (network + heavy dependency).
"""

import argparse
import logging
import sys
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
    lines = sources.iter_lines(_load_dataset(source), source.text_field)
    with _runtime.atomic_output(out) as f:
        for line in _runtime.progress(
            lines, desc=f"download {args.source}", log=log, total=args.limit
        ):
            f.write(line + "\n")
            n += 1
            if args.limit is not None and n >= args.limit:
                break

    print(f"wrote {n} lines from {args.source} -> {out}")
    return 0
