"""Shared CLI runtime helpers: common flags (``--loglevel``, ``--lang``), logger
setup, progress reporting, safe output files and Windows-friendly globbing.

Progress has two modes:
  - normal: a tqdm progress bar (what you see when running a script by hand);
  - app mode ($KBLM_UI=1, set by app.py): compact machine-readable
    ``@@progress {...}`` lines on stderr, at most twice a second, which the app
    turns into its own overview. No bar drawing, so nearly free.
"""

import contextlib
import glob
import json
import logging
import multiprocessing
import os
import sys
import time
from itertools import islice
from pathlib import Path

from keyboard_lm import language, logging_setup

UI_ENV = "KBLM_UI"
PROGRESS_PREFIX = "@@progress "


def add_common_args(parser) -> None:
    """Register the options every CLI shares."""
    logging_setup.add_argument(parser)
    parser.add_argument(
        "--lang",
        default=os.environ.get(language.ENV_VAR) or language.DEFAULT_LANG,
        help="Language profile: a code from languages/ (nl, pl, ...) or a path to a .toml file.",
    )


def _utf8_console() -> None:
    """Make stdout/stderr UTF-8 with replacement, so printing accents (or a
    stray Greek character in a log line) never crashes on a Windows console or
    a redirected file that defaults to cp1252."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):  # pragma: no cover - exotic streams
                pass


def configure(args) -> logging.Logger:
    """Configure console, language and logger from parsed args; return the logger."""
    _utf8_console()
    language.use(getattr(args, "lang", None) or language.DEFAULT_LANG)
    return logging_setup.configure(args.loglevel)


def expand_inputs(patterns: list[str]) -> list[str]:
    """Expand wildcard patterns ourselves.

    Linux shells turn ``raw/*.txt`` into a list of files before Python sees it;
    PowerShell and cmd.exe pass the literal pattern through. Expanding here makes
    every ``--input`` behave the same on both. A pattern that matches nothing is
    kept as-is, so the caller's "file not found" handling still reports it.
    Order is preserved and duplicates are dropped.
    """
    out: list[str] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern)) if glob.has_magic(pattern) else []
        for path in matches or [pattern]:
            if path not in out:
                out.append(path)
    return out


@contextlib.contextmanager
def atomic_output(path, mode: str = "w"):
    """Open ``<path>.part`` for writing and rename it to ``path`` only when the
    block finishes without error. An interrupted step therefore never leaves a
    half-written file that looks finished."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    kwargs = {} if "b" in mode else {"encoding": "utf-8"}
    with part.open(mode, **kwargs) as f:
        yield f
    os.replace(part, path)


class _AppProgress:
    """tqdm stand-in for app mode: iterates and reports ``@@progress`` JSON."""

    def __init__(self, iterable, desc, total, unit, initial, stream=None, interval=0.5):
        self._it = iterable
        self.desc = desc
        self.total = total
        self.unit = unit
        self.n = initial
        self.postfix: dict[str, str] = {}
        self._stream = stream or sys.stderr
        self._interval = interval
        self._last = 0.0

    def _emit(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last < self._interval:
            return
        self._last = now
        msg = {"desc": self.desc, "n": self.n, "total": self.total, "unit": self.unit}
        if self.postfix:
            msg["postfix"] = self.postfix
        self._stream.write(PROGRESS_PREFIX + json.dumps(msg, ensure_ascii=False) + "\n")
        self._stream.flush()

    def __iter__(self):
        self._emit(force=True)
        for item in self._it:
            yield item
            self.n += 1
            self._emit()
        self._emit(force=True)

    def set_postfix(self, **kwargs) -> None:
        self.postfix = {k: str(v) for k, v in kwargs.items()}

    def close(self) -> None:
        self._emit(force=True)


def progress(iterable, *, desc, log, total=None, unit="it", initial=0):
    """Wrap ``iterable`` for progress reporting.

    App mode (see module doc) gets ``@@progress`` lines; otherwise a tqdm bar,
    shown only at INFO+ verbosity so it tracks the other informational output.
    ``initial`` lets a resumed run start part-way.
    """
    if os.environ.get(UI_ENV) == "1":
        return _AppProgress(iterable, desc, total, unit, initial)
    from tqdm import tqdm

    return tqdm(
        iterable,
        desc=desc,
        total=total,
        unit=unit,
        initial=initial,
        disable=not log.isEnabledFor(logging.INFO),
    )


def default_workers() -> int:
    """All CPU cores but one, so the computer stays usable."""
    return max(1, (os.cpu_count() or 2) - 1)


def add_workers_arg(parser) -> None:
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers(),
        help="Parallel processes (default: number of CPU cores minus one).",
    )


def map_chunks(
    lines, func, extra: tuple, workers: int, chunk_lines: int = 5_000, per_worker: int = 4
):
    """Run ``func((index, chunk, *extra))`` over consecutive chunks of ``lines``
    on ``workers`` processes and yield the results **in input order**.

    Only ``workers * per_worker`` chunks are in flight at a time, so memory stays
    small however big the input is. ``func`` must be a top-level function (it is
    sent to the worker processes). Workers start with the active language.
    """
    from keyboard_lm import language

    lines = iter(lines)
    pool = None
    if workers > 1:
        pool = multiprocessing.Pool(
            workers, initializer=language.use, initargs=(str(language.active().path or "nl"),)
        )
    index = 0
    try:
        while True:
            batch = []
            for _ in range(max(1, workers) * per_worker):
                chunk = list(islice(lines, chunk_lines))
                if not chunk:
                    break
                batch.append((index, chunk, *extra))
                index += 1
            if not batch:
                return
            yield from (pool.map(func, batch) if pool else map(func, batch))
    finally:
        if pool is not None:
            pool.close()
            pool.join()


def read_lines(path, limit: int | None = None) -> list[str]:
    """Up to `limit` stripped non-empty lines of a text file, read line by line
    (never the whole file at once, so a multi-GB file is fine)."""
    out: list[str] = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(line)
                if limit is not None and len(out) >= limit:
                    break
    return out
