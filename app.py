#!/usr/bin/env python3
"""Train a FUTO Keyboard language model for your language with one command.

    python app.py                  # Dutch (languages/nl.toml): everything still to do
    python app.py --trial          # short trial run (3,000 steps) to test the whole chain
    python app.py --max-hours 8    # train for 8 hours, then pause cleanly
    python app.py --status         # only show what is done and what is left
    python app.py --lang pl        # another language (languages/pl.toml)

The app runs the numbered scripts (01 ... 08) one by one, remembers what is done
(in <workdir>/status.json) and shows progress on one screen. Starting it again
continues where you left off.

Stopping: Ctrl+C lets the running step finish and then stops (training only
finishes the current training step and saves). Press Ctrl+C again to stop at
once; training then loses at most the last quarter of an hour.

The app itself uses almost nothing: only the standard library, and the screen
is redrawn once a second. The scripts do the heavy work.
"""

from __future__ import annotations

import argparse
import os
import queue
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from keyboard_lm import language  # noqa: E402
from keyboard_lm import pipeline as pl  # noqa: E402

PROGRESS_PREFIX = "@@progress "
UNITS = {
    "01_download.py": "lines",
    "03_generate_synthetic.py": "rounds",
    "02_clean_training_data.py": "lines",
    "05_make_xbu_data.py": "lines",
    "06_train_model.py": "steps",
    "07_convert_to_gguf.py": "tensors",
    "08_quantize.py": "variants",
}
SINGULAR = {
    "lines": "line",
    "steps": "step",
    "tensors": "tensor",
    "variants": "variant",
    "rounds": "round",
}
APP_NAME = "keyboard-lm-nl"
LOG_TAIL = 4
IS_WINDOWS = os.name == "nt"


# ── terminal ──────────────────────────────────────────────────────────────────


class Term:
    """Minimal ANSI screen: redraws a block of lines in place. Falls back to
    plain line-by-line output when stdout is not a terminal (e.g. redirected
    to a file), so it also works in a log."""

    def __init__(self) -> None:
        self.tty = sys.stdout.isatty()
        if IS_WINDOWS:
            os.system("")  # turns on ANSI escape handling in the classic console
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
        self.started = False

    def color(self, code: str, text: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if self.tty else text

    def draw(self, lines: list[str]) -> None:
        if not self.tty:
            return
        width = shutil.get_terminal_size((100, 30)).columns
        out = []
        if not self.started:
            out.append("\x1b[2J\x1b[?25l")  # clear once, hide cursor
            self.started = True
        out.append("\x1b[H")
        for line in lines:
            out.append(_clip(line, width - 1) + "\x1b[K\n")
        out.append("\x1b[J")
        sys.stdout.write("".join(out))
        sys.stdout.flush()

    def say(self, text: str) -> None:
        """A plain line (non-tty mode, or after the live screen is done)."""
        print(text, flush=True)

    def restore(self) -> None:
        if self.tty and self.started:
            sys.stdout.write("\x1b[?25h")
            sys.stdout.flush()


def _clip(line: str, width: int) -> str:
    """Cut a line to `width` visible characters, ignoring ANSI codes."""
    visible = 0
    out = []
    i = 0
    while i < len(line):
        if line[i] == "\x1b":
            j = line.find("m", i)
            if j == -1:
                break
            out.append(line[i : j + 1])
            i = j + 1
            continue
        if visible >= width:
            break
        out.append(line[i])
        visible += 1
        i += 1
    return "".join(out) + ("\x1b[0m" if "\x1b" in line else "")


# ── one running step ──────────────────────────────────────────────────────────


class Live:
    """What we know about the step that is running right now."""

    def __init__(self, step: pl.Step, total_hint: int | None):
        self.step = step
        self.started = time.monotonic()
        self.n = 0
        self.total = total_hint
        self.postfix: dict[str, str] = {}
        self.rate = pl.Rate()
        self.tail: list[str] = []
        self.last_out = ""
        self.paused: tuple[int, int] | None = None

    def on_progress(self, msg: dict) -> None:
        self.n = msg.get("n") or 0
        if msg.get("total"):
            self.total = msg["total"]
        self.postfix = msg.get("postfix") or self.postfix
        self.rate.add(time.monotonic(), self.n)

    def on_line(self, line: str, stdout: bool) -> None:
        if stdout:
            self.last_out = line
            self.paused = self.paused or pl.parse_paused(line)
        if line.strip():
            self.tail = (self.tail + [line.rstrip()])[-LOG_TAIL:]


# ── the app ───────────────────────────────────────────────────────────────────


class App:
    def __init__(self, lang: language.Language, opts: pl.Options, term: Term):
        self.lang = lang
        self.opts = opts
        self.term = term
        self.steps = pl.plan(lang, opts)
        self.status = pl.Status.load(opts.workdir / "status.json")
        self.live: Live | None = None
        self.proc: subprocess.Popen | None = None
        self.stop_requests = 0
        self.session_start = datetime.now()
        self.failed_key: str | None = None
        self.failure: tuple[Live, Path] | None = None
        self.message = ""
        self.finished = False

    # ── state per step for the overview ───────────────────────────────────────

    def state(self, step: pl.Step) -> str:
        if self.live and self.live.step is step:
            return "running"
        if step.key == self.failed_key:
            return "failed"
        if self.status.is_done(step):
            return "done"
        rec = self.status.steps.get(step.key, {})
        if rec.get("state") == pl.PAUSED:
            return "paused"
        if rec.get("state") == pl.DONE:
            if step.target and (rec.get("target") or 0) < step.target:
                return "longer"  # finished, but now asked to train longer
            return "stale"  # finished once, but an earlier step ran again since
        if step.skip_reason:
            return "skipped"
        return "todo"

    def row(self, step: pl.Step) -> str:
        t = self.term
        state = self.state(step)
        rec = self.status.steps.get(step.key, {})
        icon = {
            "done": t.color("32", "✓"),
            "running": t.color("36;1", "▶"),
            "failed": t.color("31;1", "✗"),
            "paused": t.color("33", "⏸"),
            "stale": t.color("33", "↻"),
            "longer": t.color("33", "↻"),
            "skipped": t.color("90", "–"),
            "todo": t.color("90", "·"),
        }[state]
        title = f"{step.title:<26}"
        unit = UNITS.get(step.script, "")
        if state == "running":
            return f"  {icon} {t.color('1', title)} {self._live_detail(unit)}"
        if state == "done":
            detail = self._done_detail(step, rec, unit)
            secs = rec.get("seconds")
            right = pl.fmt_duration(secs) if secs else ""
            return f"  {icon} {title} {detail:<34} {t.color('90', right)}"
        if state == "paused":
            return f"  {icon} {title} {t.color('33', rec.get('summary', 'paused'))}"
        if state == "failed":
            return f"  {icon} {title} {t.color('31', 'failed - see below')}"
        if state == "longer":
            return (
                f"  {icon} {title} {t.color('33', f'train on to {pl.fmt_int(step.target)} steps')}"
            )
        if state == "stale":
            return f"  {icon} {title} {t.color('33', 'redo: input has changed')}"
        if state == "skipped":
            return (
                f"  {icon} {t.color('90', title)} {t.color('90', 'skipped: ' + step.skip_reason)}"
            )
        return f"  {icon} {t.color('90', title)}"

    def _done_detail(self, step: pl.Step, rec: dict, unit: str) -> str:
        if rec.get("count") is not None:
            return f"{pl.fmt_int(rec['count'])} {unit}"
        if step.script == "06_train_model.py" and rec.get("target"):
            return f"{pl.fmt_int(rec['target'])} steps"
        if step.script in ("07_convert_to_gguf.py", "08_quantize.py"):
            return "done → " + str(self.opts.workdir / "gguf")
        if step.script == "04b_check_tokenizer.py":
            return "ok"
        summary = rec.get("summary", "done")
        return summary if summary.startswith("already present") else "done"

    def _live_detail(self, unit: str) -> str:
        live = self.live
        assert live is not None
        if live.total:
            frac = live.n / live.total if live.total else 0
            text = (
                f"{pl.bar(frac)} {frac * 100:5.1f}%  "
                f"{pl.fmt_compact(live.n)}/{pl.fmt_compact(live.total)} {unit}"
            )
        elif live.n:
            text = f"{pl.fmt_int(live.n)} {unit}"
        else:
            spin = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[int(time.monotonic() * 2) % 10]
            text = f"{spin} working"
        if "loss" in live.postfix:
            text += f"  loss {live.postfix['loss']}"
        eta = live.rate.eta(live.n, live.total)
        if eta is not None:
            text += f"  {pl.fmt_duration(eta)} left"
        return text

    def screen(self) -> list[str]:
        t = self.term
        width = min(shutil.get_terminal_size((100, 30)).columns - 1, 100)
        rule = t.color("90", "─" * width)
        workdir = os.path.relpath(self.opts.workdir) if self._is_relative() else self.opts.workdir
        head = f" {APP_NAME} · {self.lang.name} ({self.lang.code}) · workdir {workdir}"
        lines = [t.color("1", head) + t.color("90", f"   {datetime.now():%H:%M}"), rule]
        lines += [self.row(s) for s in self.steps]
        lines.append(rule)
        if self.live:
            lines += self._live_block()
            lines.append(rule)
        lines.append(self._footer())
        return lines

    def _is_relative(self) -> bool:
        try:
            Path(self.opts.workdir).resolve().relative_to(Path.cwd().resolve())
            return True
        except ValueError:
            return False

    def _live_block(self) -> list[str]:
        t = self.term
        live = self.live
        assert live is not None
        elapsed = time.monotonic() - live.started
        bits = [t.color("1", live.step.title), f"running {pl.fmt_duration(elapsed)}"]
        rate = live.rate.per_second()
        unit = UNITS.get(live.step.script, "")
        if rate:
            per = (
                f"{pl.fmt_int(rate)} {unit}/s"
                if rate >= 1
                else f"{1 / rate:.1f} s per {SINGULAR.get(unit, unit)}"
            )
            bits.append(per)
        eta = live.rate.eta(live.n, live.total)
        if eta is not None:
            done_at = datetime.now() + timedelta(seconds=eta)
            bits.append(
                f"done around {done_at:%a %H:%M}"
                if eta > 20 * 3600
                else f"done around {done_at:%H:%M}"
            )
        lines = ["  " + "  ·  ".join(bits)]
        if live.step.script == "06_train_model.py" and self.opts.max_hours is not None:
            pause_at = self.session_start + timedelta(hours=self.opts.max_hours)
            lines.append(
                t.color(
                    "90",
                    f"  pauses automatically around {pause_at:%H:%M} (--max-hours {self.opts.max_hours:g})",
                )
            )
        for line in live.tail:
            lines.append(t.color("90", "  │ " + line))
        return lines

    def _footer(self) -> str:
        t = self.term
        if self.finished:
            return ""
        if self.message:
            return "  " + self.message
        if self.stop_requests == 1 and self.live:
            what = (
                "training finishes the current step and saves (a few seconds)"
                if self.live.step.stop_file
                else f"'{self.live.step.title}' will finish, then the app stops"
            )
            return t.color("33;1", f"  ⏸ Stop requested - {what}. Ctrl+C again = stop now.")
        if self.stop_requests >= 2:
            return t.color("31;1", "  ■ Stopping now…")
        return t.color(
            "90",
            "  Ctrl+C = stop cleanly (the running step finishes)  ·  2× Ctrl+C = stop now",
        )

    # ── running ───────────────────────────────────────────────────────────────

    def on_sigint(self, *_):
        self.stop_requests += 1
        live = self.live
        if self.stop_requests == 1 and live and live.step.stop_file:
            try:
                live.step.stop_file.parent.mkdir(parents=True, exist_ok=True)
                live.step.stop_file.touch()
            except OSError:
                pass
        elif self.stop_requests >= 2 and self.proc and self.proc.poll() is None:
            self.proc.terminate()
        self.redraw()

    def redraw(self) -> None:
        self.term.draw(self.screen())

    def run(self) -> int:
        adopted = self.status.adopt_existing(self.steps)
        if adopted:
            self.status.save()
        signal.signal(signal.SIGINT, self.on_sigint)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, self.on_sigint)
        if not self.term.tty:
            self.term.say(f"{APP_NAME} · {self.lang.name} ({self.lang.code}) · {self.opts.workdir}")

        result = 0
        for step in self.steps:
            if self.stop_requests:
                break
            if self.state(step) in ("done", "skipped"):
                continue
            outcome = self.run_step(step)
            if outcome == "failed":
                result = 1
                break
            if outcome in ("paused", "stopped"):
                break
        self.finish()
        return result

    def _lang_arg(self) -> str:
        """How the scripts find the same profile: its code for a bundled one,
        else the file itself (a profile given as a path, e.g. a test copy)."""
        path = self.lang.path
        if path is None or path.resolve().parent == language.LANGUAGES_DIR:
            return self.lang.code
        return str(path.resolve())

    def run_step(self, step: pl.Step) -> str:
        argv = [
            sys.executable, "-u", str(ROOT / step.script), *step.args,
            *pl.extra_args(step, self.status), "--lang", self._lang_arg(),
        ]  # fmt: skip
        env = dict(os.environ, KBLM_UI="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        env.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        kwargs: dict = {}
        if IS_WINDOWS:
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True  # Ctrl+C goes to us only, not the script

        log_dir = self.opts.workdir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / (step.key.replace(":", "_") + ".log")
        live = Live(step, self.status.total_hint(step))
        self.live = live
        events: queue.Queue = queue.Queue()

        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n=== {datetime.now():%Y-%m-%d %H:%M:%S}  {' '.join(argv)}\n")
            self.proc = subprocess.Popen(
                argv,
                cwd=os.getcwd(),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                **kwargs,
            )
            for name, stream in (("out", self.proc.stdout), ("err", self.proc.stderr)):
                threading.Thread(target=_pump, args=(name, stream, events), daemon=True).start()

            open_streams = 2
            last_draw = 0.0
            while open_streams:
                try:
                    kind, line = events.get(timeout=0.25)
                except queue.Empty:
                    kind, line = None, None
                if kind == "eof":
                    open_streams -= 1
                elif kind is not None:
                    if kind == "err" and line.startswith(PROGRESS_PREFIX):
                        try:
                            live.on_progress(_json(line[len(PROGRESS_PREFIX) :]))
                        except ValueError:
                            pass
                    else:
                        log.write(line + "\n")
                        live.on_line(line, stdout=(kind == "out"))
                now = time.monotonic()
                if now - last_draw >= 1.0:
                    self.redraw()
                    last_draw = now
                    log.flush()
            rc = self.proc.wait()
            seconds = time.monotonic() - live.started

        self.proc = None
        if step.stop_file and step.stop_file.exists():
            step.stop_file.unlink(missing_ok=True)

        if live.paused:
            done, total = live.paused
            self.status.record(
                step.key, pl.PAUSED, seconds=seconds,
                summary=f"paused at {pl.fmt_int(done)} / {pl.fmt_int(total)} steps",
            )  # fmt: skip
            outcome = "paused"
        elif rc == 0 and self.stop_requests < 2:
            self.status.record(
                step.key, pl.DONE, seconds=seconds,
                summary=live.last_out[:60] or "done", count=pl.parse_count(live.last_out),
                target=step.target,
            )  # fmt: skip
            outcome = "stopped" if self.stop_requests else "done"
        elif self.stop_requests >= 2:
            outcome = "stopped"
        else:
            self.failed_key = step.key
            self.message = self.term.color("31", f"Failed (exit code {rc}). Full log: {log_path}")
            outcome = "failed"
        self.status.save()
        if outcome == "failed":
            self.failure = (live, log_path)  # shown by finish(), after the last redraw
        self.live = None
        self.redraw()
        return outcome

    def _show_failure(self, live: Live, log_path: Path) -> None:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
        self.term.say("")
        self.term.say(
            self.term.color("31;1", f"✗ {live.step.title} failed. Last lines of {log_path}:")
        )
        for line in lines:
            self.term.say("   " + line)

    def finish(self) -> None:
        self.live = None
        self.message = ""
        self.finished = True
        self.redraw()
        self.term.restore()
        if self.failed_key:
            if self.failure:
                self._show_failure(*self.failure)
            self.term.say("\nFix the problem and start the app again; finished steps are skipped.")
            return
        todo = [s for s in self.steps if self.state(s) in ("todo", "stale", "longer", "paused")]
        paused = [s for s in self.steps if self.state(s) == "paused"]
        if paused:
            rec = self.status.steps[paused[0].key]
            self.term.say(f"\n⏸ Training {rec.get('summary', 'paused')}.")
            self.term.say("  Run the same command again to continue.")
        elif self.stop_requests:
            self.term.say("\n⏸ Stopped at your request. Start the app again to continue.")
        elif not todo:
            self._show_result()
        self.term.say("")

    def _show_result(self) -> None:
        gguf_dir = self.opts.workdir / "gguf"
        files = sorted(gguf_dir.glob("*.gguf")) if gguf_dir.is_dir() else []
        self.term.say("\n✓ All done!")
        best = f"{'trial' if self.opts.trial else self.lang.code}-Q6_K.gguf"
        for f in files:
            mark = "  ← put this one on your phone" if f.name == best else ""
            self.term.say(f"  {f}  ({f.stat().st_size / 1e6:.0f} MB){mark}")
        if files and not any(f.name.endswith("Q6_K.gguf") for f in files):
            self.term.say(
                "  (Without llama-quantize there is only the large f16 version; it works, but is slower.)"
            )


def _pump(name: str, stream, events: queue.Queue) -> None:
    for line in iter(stream.readline, ""):
        events.put((name, line.rstrip("\r\n")))
    events.put(("eof", None))


def _json(text: str) -> dict:
    import json

    return json.loads(text)


# ── command line ──────────────────────────────────────────────────────────────


def find_llama_quantize(given: str | None, workdir: Path) -> str | None:
    if given:
        return given if Path(given).is_file() or shutil.which(given) else None
    exe = "llama-quantize.exe" if IS_WINDOWS else "llama-quantize"
    for candidate in (ROOT / "tools" / exe, workdir / "tools" / exe):
        if candidate.is_file():
            return str(candidate)
    return shutil.which("llama-quantize")


def print_status(app: App) -> None:
    app.status.adopt_existing(app.steps)
    term = app.term
    term.say(f"{APP_NAME} · {app.lang.name} ({app.lang.code}) · workdir {app.opts.workdir}")
    for step in app.steps:
        term.say(app.row(step))
    nxt = next(
        (s for s in app.steps if app.state(s) in ("todo", "stale", "longer", "paused")), None
    )
    term.say(f"\nNext step: {nxt.title} ({nxt.key})" if nxt else "\nEverything is done.")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="app.py",
        description="Train a FUTO Keyboard language model, step by step, with an overview.",
    )
    p.add_argument(
        "--lang",
        default=os.environ.get(language.ENV_VAR) or "nl",
        help="language profile (languages/<code>.toml), default nl",
    )
    p.add_argument("--workdir", help="folder for data and models (default: work/<lang>)")
    p.add_argument(
        "--trial",
        nargs="?",
        type=int,
        const=3000,
        metavar="STEPS",
        help="short trial run (default 3000 steps), separate from the real training",
    )
    p.add_argument(
        "--steps",
        type=int,
        default=200_000,
        help="training steps for the real model (default 200,000)",
    )
    p.add_argument(
        "--tier",
        default="low",
        choices=["low", "medium", "high"],
        help="model size (default low, ~57M parameters)",
    )
    p.add_argument(
        "--max-hours",
        type=float,
        help="pause training cleanly after this many hours (e.g. 8 for one night)",
    )
    p.add_argument(
        "--synthetic", action="store_true", help="also generate extra sentences with Ollama"
    )
    p.add_argument(
        "--train-extra",
        default="",
        metavar="OPTIONS",
        help='extra options for 06_train_model.py, e.g. "--batch-size 16 --grad-accum 16"',
    )
    p.add_argument("--llama-quantize", help="path to llama-quantize(.exe); default: tools/ or PATH")
    p.add_argument(
        "--redo",
        metavar="STEP",
        help="redo a step (and everything after it), e.g. clean or download:fineweb2",
    )
    p.add_argument("--status", action="store_true", help="only show what is done and what is left")
    p.add_argument("--languages", action="store_true", help="list the available language profiles")
    args = p.parse_args(argv)

    term = Term()
    if args.languages:
        for code, name in language.available():
            term.say(f"  {code:<6} {name}")
        return 0
    try:
        lang = language.use(args.lang)
    except language.ProfileError as e:
        term.say(f"Error in language profile: {e}")
        return 2

    workdir = Path(args.workdir) if args.workdir else Path("work") / lang.code
    opts = pl.Options(
        workdir=workdir,
        tier=args.tier,
        steps=args.steps,
        max_hours=args.max_hours,
        trial=args.trial,
        synthetic=args.synthetic,
        llama_quantize=find_llama_quantize(args.llama_quantize, workdir),
        train_extra=shlex.split(args.train_extra, posix=not IS_WINDOWS),
    )
    app = App(lang, opts, term)

    if args.redo:
        try:
            gone = pl.invalidate(app.status, app.steps, args.redo)
        except KeyError:
            term.say(
                f"Unknown step '{args.redo}'. Choose from: " + ", ".join(s.key for s in app.steps)
            )
            return 2
        app.status.save()
        term.say("Will be redone: " + ", ".join(gone))
        if args.redo.startswith("download:"):
            src = app.steps[[s.key for s in app.steps].index(args.redo)].adopt
            if src and src.exists():
                src.unlink()  # else the old file would simply be adopted again

    if args.status:
        print_status(app)
        return 0
    try:
        return app.run()
    finally:
        term.restore()


if __name__ == "__main__":
    raise SystemExit(main())
