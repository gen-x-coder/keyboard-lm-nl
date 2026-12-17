import io
import json

import pytest

from cli import _runtime


def test_atomic_output_renames_only_on_success(tmp_path):
    target = tmp_path / "sub" / "out.txt"
    with _runtime.atomic_output(target) as f:
        f.write("ideeën\n")
        assert not target.exists() and (tmp_path / "sub" / "out.txt.part").exists()
    assert target.read_text(encoding="utf-8") == "ideeën\n"
    assert not (tmp_path / "sub" / "out.txt.part").exists()

    with pytest.raises(RuntimeError), _runtime.atomic_output(target) as f:
        f.write("half")
        raise RuntimeError("onderbroken")
    assert target.read_text(encoding="utf-8") == "ideeën\n"  # old file untouched

    with _runtime.atomic_output(tmp_path / "b.bin", "wb") as f:
        f.write(b"\x00")
    assert (tmp_path / "b.bin").read_bytes() == b"\x00"


def _messages(stream):
    lines = stream.getvalue().splitlines()
    assert all(line.startswith(_runtime.PROGRESS_PREFIX) for line in lines)
    return [json.loads(line[len(_runtime.PROGRESS_PREFIX) :]) for line in lines]


def test_app_progress_reports_json_throttled_with_postfix():
    stream = io.StringIO()
    prog = _runtime._AppProgress(range(5), "train", 10, "step", 5, stream=stream, interval=3600)
    assert list(prog) == [0, 1, 2, 3, 4]
    prog.set_postfix(loss="2.5")
    prog.close()
    msgs = _messages(stream)
    # first + last forced; the 1-hour interval throttles everything in between.
    assert msgs[0] == {"desc": "train", "n": 5, "total": 10, "unit": "step"}
    assert msgs[1]["n"] == 10
    assert msgs[-1]["postfix"] == {"loss": "2.5"}


def test_app_progress_emits_again_after_interval(monkeypatch):
    stream = io.StringIO()
    prog = _runtime._AppProgress(range(3), "x", None, "it", 0, stream=stream, interval=0.0)
    list(prog)
    assert [m["n"] for m in _messages(stream)] == [0, 1, 2, 3, 3]


def test_progress_switches_to_app_mode_via_env(monkeypatch):
    import logging

    monkeypatch.setenv(_runtime.UI_ENV, "1")
    assert isinstance(
        _runtime.progress([], desc="d", log=logging.getLogger("t")), _runtime._AppProgress
    )


def test_read_lines_streams_and_stops_at_the_limit(tmp_path):
    f = tmp_path / "t.txt"
    f.write_text("een\n\n  twee  \ndrie\nvier\n", encoding="utf-8")
    assert _runtime.read_lines(f) == ["een", "twee", "drie", "vier"]
    assert _runtime.read_lines(f, 2) == ["een", "twee"]
