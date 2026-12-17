"""05_make_xbu_data: expand clean sentences into XBU autocorrect training lines.

The work (simulating typos for every sentence) is pure CPU, so it is spread over
all cores (see `_runtime.map_chunks`); results are written in the original
order. Each chunk gets its own RNG seeded from (--seed, chunk number), so the
output is identical whatever the number of workers.
"""

import argparse
import logging
import os
import random

from cli import _runtime
from keyboard_lm.xbu import augment_line

log = logging.getLogger("keyboard_lm")

CHUNK_LINES = 5_000


def _augment_chunk(job: tuple) -> tuple[int, list[str]]:
    """Worker: (chunk index, lines, seed, proportion, correctness, copies) ->
    (sentences used, output lines)."""
    index, lines, seed, proportion, correctness, copies = job
    rng = random.Random(f"{seed}:{index}")
    out: list[str] = []
    used = 0
    for line in lines:
        line = line.strip()
        if not line:
            continue
        used += 1
        out.extend(augment_line(line, rng, proportion, correctness, copies))
    return used, out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Generate XBU autocorrect training data.")
    p.add_argument("--input", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument(
        "--proportion", type=float, default=0.333, help="Fraction of words per sentence to convert."
    )
    p.add_argument(
        "--correctness",
        type=float,
        default=0.8,
        help="Typing correctness 0-1 (lower = more typos).",
    )
    p.add_argument("--copies", type=int, default=3, help="Augmented copies per sentence.")
    p.add_argument("--seed", type=int, default=42)
    _runtime.add_workers_arg(p)
    _runtime.add_common_args(p)
    args = p.parse_args(argv)
    _runtime.configure(args)
    args.input = _runtime.expand_inputs(args.input)
    workers = max(1, args.workers)
    log.info("augmenting with %d worker process(es)", workers)

    n_in = n_out = 0
    with _runtime.atomic_output(args.output) as fout:
        for inp in args.input:
            log.info("augmenting %s", inp)
            with open(inp, encoding="utf-8", errors="replace") as fin:
                lines = _runtime.progress(fin, desc=f"xbu {os.path.basename(inp)}", log=log)
                extra = (args.seed, args.proportion, args.correctness, args.copies)
                for used, out_lines in _runtime.map_chunks(
                    lines, _augment_chunk, extra, workers, CHUNK_LINES
                ):
                    n_in += used
                    n_out += len(out_lines)
                    if out_lines:
                        fout.write("\n".join(out_lines) + "\n")

    print(f"{n_in} sentences -> {n_out} lines -> {args.output}")
    return 0
