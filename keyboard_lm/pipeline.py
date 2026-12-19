"""The step plan and bookkeeping behind app.py (pure, no processes or UI).

A *step* is one run of one numbered script (download a source, clean, train ...).
`plan()` turns a language profile + options into the ordered list of steps.
`Status` remembers in <workdir>/status.json which steps finished and when; a
step counts as done only if it finished *after* all the steps it depends on,
so re-running an early step (say, downloading more text) automatically marks
everything after it as "to do" again. The one exception is the tokenizer: once
it exists it is kept, so new data continues the current model (see plan()).

Everything here is plain data in, plain data out, so it is unit-tested without
starting a single process.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from .language import Language

DONE = "done"
PAUSED = "paused"
FAILED = "failed"


@dataclass
class Options:
    workdir: Path
    tier: str = "low"
    steps: int = 200_000
    max_hours: float | None = None
    trial: int | None = None  # trial run: train only this many steps, separately
    synthetic: bool = False
    llama_quantize: str | None = None  # path to llama-quantize, or None if not found
    train_extra: list[str] = field(default_factory=list)  # passed through to 06_train_model
    keep_tokenizer: bool = True  # once built, new data doesn't rebuild it (see plan())


@dataclass
class Step:
    key: str  # unique id, e.g. "download:fineweb2", "train", "train:trial"
    title: str  # shown in the app
    script: str  # numbered script to run
    args: list[str]
    deps: list[str] = field(default_factory=list)
    adopt: Path | None = None  # a finished output that may already exist (downloads)
    total_from: list[str] = field(default_factory=list)  # steps whose counts sum to our total
    skip_reason: str | None = None  # set when the step cannot run (e.g. no llama-quantize)
    stop_file: Path | None = None  # graceful-stop file the script watches (training)
    checkpoint: Path | None = None  # training checkpoint (to detect a changed tokenizer)
    target: int | None = None  # training steps asked for; raising it reopens the step


def plan(lang: Language, opts: Options) -> list[Step]:
    """All steps for `lang`, in run order."""
    w = opts.workdir
    code = lang.code
    raw = w / "raw"
    clean = w / "data" / "clean.txt"
    xbu = w / "data" / "xbu.txt"
    tok_prefix = w / "data" / "tok" / code
    sp_model = Path(f"{tok_prefix}.model")

    steps: list[Step] = []
    downloads: list[str] = []
    for src in lang.sources.values():
        out = raw / f"{src.key}.txt"
        args = ["--source", src.key, "--output", str(out)]
        if src.limit:
            args += ["--limit", str(src.limit)]
        key = f"download:{src.key}"
        steps.append(Step(key, f"Download {src.key}", "01_download.py", args, adopt=out))
        downloads.append(key)
    if opts.synthetic:
        out = raw / "synthetic.txt"
        steps.append(
            Step(
                "synthetic",
                "Extra sentences (Ollama)",
                "03_generate_synthetic.py",
                ["--output", str(out)],
            )
        )
        downloads.append("synthetic")

    steps += [
        Step(
            "clean",
            "Clean",
            "02_clean_training_data.py",
            ["--input", str(raw / "*.txt"), "--output", str(clean)],
            deps=list(downloads),
            total_from=list(downloads),
        ),
        Step(
            "tokenizer",
            "Train tokenizer",
            "04_train_tokenizer.py",
            ["--input", str(clean), "--model-prefix", str(tok_prefix)],
            # Once built, the tokenizer is kept when the data changes (a new
            # source, a higher limit): a new tokenizer would make training start
            # over, while the existing one can spell any word in sub-word pieces.
            # Training then simply continues on the new data. To rebuild it on
            # purpose: --redo tokenizer.
            deps=[] if opts.keep_tokenizer and sp_model.is_file() else ["clean"],
        ),
        Step(
            "check",
            "Check tokenizer",
            "04b_check_tokenizer.py",
            ["--model", str(sp_model)],
            deps=["tokenizer"],
        ),
        Step(
            "xbu",
            "Autocorrect data",
            "05_make_xbu_data.py",
            ["--input", str(clean), "--output", str(xbu)],
            deps=["clean"],
            total_from=["clean"],
        ),
    ]

    name = "trial" if opts.trial else code
    suffix = ":trial" if opts.trial else ""
    model_dir = w / "models" / name
    f16 = w / "gguf" / f"{name}-f16.gguf"
    train_args = [
        "--input", str(clean), str(xbu),
        "--sp-model", str(sp_model),
        "--tier", opts.tier,
        "--output-dir", str(model_dir),
        "--steps", str(opts.trial or opts.steps),
    ]  # fmt: skip
    if opts.max_hours is not None:
        train_args += ["--max-hours", str(opts.max_hours)]
    train_args += opts.train_extra
    steps.append(
        Step(
            "train" + suffix,
            "Train (trial run)" if opts.trial else "Train",
            "06_train_model.py",
            train_args,
            deps=["check", "xbu"],
            stop_file=model_dir / "STOP",
            checkpoint=model_dir / "checkpoint.pt",
            target=opts.trial or opts.steps,
        )
    )
    steps.append(
        Step(
            "convert" + suffix,
            "Convert to GGUF",
            "07_convert_to_gguf.py",
            ["--model-dir", str(model_dir), "--sp-model", str(sp_model), "--output", str(f16)],
            deps=["train" + suffix],
        )
    )
    quant = Step(
        "quantize" + suffix,
        "Quantize (Q6_K etc.)",
        "08_quantize.py",
        ["--input", str(f16)],
        deps=["convert" + suffix],
    )
    if opts.llama_quantize:
        quant.args += ["--llama-quantize", opts.llama_quantize]
    else:
        quant.skip_reason = "llama-quantize not found (see --llama-quantize)"
    steps.append(quant)
    return steps


# ── status.json ───────────────────────────────────────────────────────────────


class Status:
    """What has run, persisted as JSON. Records look like
    {"state": "done", "finished": <epoch>, "seconds": 12.3, "summary": "...", "count": 123}.
    """

    def __init__(self, path: Path, data: dict | None = None):
        self.path = path
        self.steps: dict[str, dict] = (data or {}).get("steps", {})

    @classmethod
    def load(cls, path: Path) -> Status:
        try:
            return cls(path, json.loads(path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            return cls(path)
        except (OSError, ValueError):
            # Unreadable/corrupt: start fresh rather than refuse to run. Downloads
            # are re-adopted from their files; the rest simply runs again.
            return cls(path)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps({"steps": self.steps}, indent=2, ensure_ascii=False), "utf-8")
        tmp.replace(self.path)

    def record(self, key: str, state: str, **info) -> None:
        self.steps[key] = {"state": state, "finished": info.pop("finished", time.time()), **info}

    def forget(self, key: str) -> None:
        self.steps.pop(key, None)

    def finished_at(self, key: str) -> float | None:
        rec = self.steps.get(key)
        return rec["finished"] if rec and rec.get("state") == DONE else None

    def is_done(self, step: Step) -> bool:
        """Done, and not older than any dependency (else it is stale)."""
        t = self.finished_at(step.key)
        if t is None:
            return False
        done_target = self.steps[step.key].get("target")
        if step.target and done_target and done_target < step.target:
            return False  # asked to train longer than last time
        for dep in step.deps:
            dt = self.finished_at(dep)
            if dt is not None and dt > t:
                return False
        return True

    def adopt_existing(self, steps: list[Step]) -> list[str]:
        """Mark downloads whose output file already exists as done (files are
        written as .part and renamed at the end, so an existing file is a
        finished one). Returns the adopted step keys."""
        adopted = []
        for step in steps:
            if step.adopt is None or step.key in self.steps:
                continue
            if step.adopt.is_file() and step.adopt.stat().st_size > 0:
                mb = step.adopt.stat().st_size / 1e6
                self.record(
                    step.key,
                    DONE,
                    finished=step.adopt.stat().st_mtime,
                    summary=f"already present ({mb:,.0f} MB)",
                    count=None,
                )
                adopted.append(step.key)
        return adopted

    def total_hint(self, step: Step) -> int | None:
        """Expected item count for a step whose script can't know it up front
        (the cleaner reads all raw lines; the XBU step reads all clean lines)."""
        counts = [self.steps.get(k, {}).get("count") for k in step.total_from]
        if not counts or any(c is None for c in counts):
            return None
        return sum(counts)


def invalidate(status: Status, steps: list[Step], key: str) -> list[str]:
    """Forget `key` and every step that (transitively) depends on it, so they
    run again. Returns the forgotten keys in plan order."""
    by_key = {s.key: s for s in steps}
    if key not in by_key:
        raise KeyError(key)
    gone = {key}
    changed = True
    while changed:
        changed = False
        for s in steps:
            if s.key not in gone and gone & set(s.deps):
                gone.add(s.key)
                changed = True
    ordered = [s.key for s in steps if s.key in gone]
    for k in ordered:
        status.forget(k)
    return ordered


def extra_args(step: Step, status: Status) -> list[str]:
    """Run-time flags. Training resumes from its checkpoint by default, but if
    the tokenizer was rebuilt after that checkpoint was written, resuming would
    continue with token ids that now mean different things: start fresh."""
    if step.checkpoint is None or not step.checkpoint.is_file():
        return []
    tok = status.finished_at("tokenizer")
    if tok is not None and tok > step.checkpoint.stat().st_mtime:
        return ["--fresh"]
    return []


# ── reading what a script printed ─────────────────────────────────────────────

_COUNT_PATTERNS = [
    re.compile(r"^wrote (\d+) lines"),  # 01 download
    re.compile(r"^wrote (\d+) synthetic lines"),  # 03
    re.compile(r"^kept (\d+) lines"),  # 02 clean
    re.compile(r"^\d+ sentences -> (\d+) lines"),  # 05 xbu
]
_PAUSED_RE = re.compile(r"^paused at step (\d+)/(\d+)")


def parse_count(line: str) -> int | None:
    """The item count a script reports in its final line, if any."""
    for pat in _COUNT_PATTERNS:
        m = pat.match(line)
        if m:
            return int(m.group(1))
    return None


def parse_paused(line: str) -> tuple[int, int] | None:
    """(step, total) if the training script reported a pause."""
    m = _PAUSED_RE.match(line)
    return (int(m.group(1)), int(m.group(2))) if m else None


# ── formatting (Dutch style) ──────────────────────────────────────────────────


def fmt_int(n: float | int) -> str:
    """12345678 -> '12,345,678'."""
    return f"{int(n):,}"


def fmt_compact(n: float | int) -> str:
    """Short number for tight columns: 950, 12.3k, 4.5M."""
    n = float(n)
    for div, unit in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(n) >= div:
            return f"{n / div:.1f}{unit}"
    return str(int(n))


def fmt_duration(seconds: float | None) -> str:
    """45 -> '45s', 125 -> '2m 05s', 3725 -> '1h 02m', 90000 -> '1d 01h'."""
    if seconds is None or seconds != seconds or seconds < 0:
        return "?"
    s = int(round(seconds))
    if s < 60:
        return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    if h < 24:
        return f"{h}h {m:02d}m"
    d, h = divmod(h, 24)
    return f"{d}d {h:02d}h"


def bar(fraction: float, width: int = 24) -> str:
    fraction = min(max(fraction, 0.0), 1.0)
    full = int(round(fraction * width))
    return "█" * full + "░" * (width - full)


class Rate:
    """Items/second and ETA from progress samples, over a sliding window so the
    estimate follows the current speed (training speeds up after warm-up,
    cleaning slows down on long web pages)."""

    def __init__(self, window: float = 60.0):
        self.window = window
        self.samples: list[tuple[float, float]] = []

    def add(self, t: float, n: float) -> None:
        self.samples.append((t, n))
        while len(self.samples) > 2 and t - self.samples[0][0] > self.window:
            self.samples.pop(0)

    def per_second(self) -> float | None:
        if len(self.samples) < 2:
            return None
        (t0, n0), (t1, n1) = self.samples[0], self.samples[-1]
        if t1 <= t0 or n1 <= n0:
            return None
        return (n1 - n0) / (t1 - t0)

    def eta(self, n: float, total: float | None) -> float | None:
        rate = self.per_second()
        if not rate or not total or n >= total:
            return None
        return (total - n) / rate
