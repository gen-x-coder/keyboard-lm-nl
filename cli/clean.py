"""02_clean_training_data: filter raw text into cleaned training lines (all CPU cores)."""

import argparse
import logging
from pathlib import Path

from cli import _runtime
from keyboard_lm import logging_setup
from keyboard_lm.cleaning import clean_lines

log = logging.getLogger("keyboard_lm")


def _clean_chunk(job: tuple) -> tuple[int, list[str]]:
    """Worker: (chunk index, raw lines) -> (lines seen, cleaned lines)."""
    _index, lines = job
    out: list[str] = []
    for line in lines:
        out.extend(clean_lines(line))
    return len(lines), out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Clean raw text into training lines (active language).")
    p.add_argument("--input", nargs="+", required=True, help="Input text file(s).")
    p.add_argument("--output", required=True, help="Output file (one clean line each).")
    _runtime.add_workers_arg(p)
    _runtime.add_common_args(p)
    args = p.parse_args(argv)
    _runtime.configure(args)

    args.input = _runtime.expand_inputs(args.input)
    out = Path(args.output)

    workers = max(1, args.workers)
    log.info("cleaning with %d worker process(es)", workers)
    kept = seen = 0
    with _runtime.atomic_output(out) as fout:
        for inp in args.input:
            log.info("cleaning %s", inp)
            with open(inp, encoding="utf-8", errors="replace") as fin:
                lines = _runtime.progress(fin, desc=f"clean {Path(inp).name}", log=log)
                for n_seen, cleaned in _runtime.map_chunks(lines, _clean_chunk, (), workers):
                    seen += n_seen
                    kept += len(cleaned)
                    if cleaned:
                        fout.write("\n".join(cleaned) + "\n")
                        log.log(logging_setup.DEV, "kept %d lines", len(cleaned))

    print(f"kept {kept} lines from {seen} raw lines -> {out}")
    return 0
