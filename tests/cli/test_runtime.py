import io
import sys

from cli import _runtime


def test_expand_inputs_globs_keeps_literals_and_dedupes(tmp_path):
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    (tmp_path / "b.txt").write_text("x", encoding="utf-8")
    pattern = str(tmp_path / "*.txt")
    a = str(tmp_path / "a.txt")
    missing = str(tmp_path / "nope-*.txt")

    out = _runtime.expand_inputs([pattern, a, missing, "plain.txt"])

    assert out == [a, str(tmp_path / "b.txt"), missing, "plain.txt"]


def test_utf8_console_skips_streams_without_reconfigure(monkeypatch):
    # A replaced stream (e.g. io.StringIO in a test harness) has no reconfigure().
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    _runtime._utf8_console()  # must not raise
