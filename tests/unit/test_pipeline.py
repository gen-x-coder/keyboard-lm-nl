import os
import time

import pytest

from keyboard_lm import language
from keyboard_lm import pipeline as pl


@pytest.fixture
def opts(tmp_path):
    return pl.Options(workdir=tmp_path / "work", llama_quantize="/bin/llama-quantize")


def _keys(steps):
    return [s.key for s in steps]


# ── plan ──────────────────────────────────────────────────────────────────────


def test_plan_has_every_step_in_order(dutch, opts):
    steps = pl.plan(dutch, opts)
    assert _keys(steps) == [
        "download:fineweb2",
        "download:opensubtitles",
        "download:c4",
        "download:wikipedia",
        "download:commonvoice",
        "clean",
        "tokenizer",
        "check",
        "xbu",
        "train",
        "convert",
        "quantize",
    ]
    by = {s.key: s for s in steps}
    assert by["clean"].deps == [k for k in _keys(steps) if k.startswith("download:")]
    assert "--limit" in by["download:fineweb2"].args
    assert "--limit" not in by["download:opensubtitles"].args  # whole dataset
    assert by["train"].target == 200_000 and "--max-hours" not in by["train"].args
    assert by["train"].stop_file == opts.workdir / "models" / "nl" / "STOP"
    assert by["quantize"].args[-2:] == ["--llama-quantize", "/bin/llama-quantize"]
    assert by["quantize"].skip_reason is None


def test_plan_options_trial_synthetic_hours_and_missing_quantizer(dutch, tmp_path):
    opts = pl.Options(
        workdir=tmp_path, trial=3000, synthetic=True, max_hours=8, train_extra=["--batch-size", "4"]
    )
    by = {s.key: s for s in pl.plan(dutch, opts)}
    assert "synthetic" in by["clean"].deps
    train = by["train:trial"]
    assert train.title == "Train (trial run)" and train.target == 3000
    assert train.args[train.args.index("--steps") + 1] == "3000"
    assert train.args[-4:] == ["--max-hours", "8", "--batch-size", "4"]
    assert str(tmp_path / "gguf" / "trial-f16.gguf") in by["convert:trial"].args
    assert by["quantize:trial"].skip_reason.startswith("llama-quantize not found")


def test_plan_follows_the_profile(polish, opts):
    keys = _keys(pl.plan(polish, opts))
    assert "download:opensubtitles" not in keys and "download:fineweb2" in keys


# ── status ────────────────────────────────────────────────────────────────────


def test_status_roundtrip_and_corrupt_file(tmp_path):
    path = tmp_path / "status.json"
    st = pl.Status.load(path)  # missing -> empty
    st.record("clean", pl.DONE, count=5, finished=100.0)
    st.save()
    again = pl.Status.load(path)
    assert again.steps["clean"] == {"state": "done", "finished": 100.0, "count": 5}
    path.write_text("{kapot", encoding="utf-8")
    assert pl.Status.load(path).steps == {}
    (tmp_path / "dir.json").mkdir()
    assert pl.Status.load(tmp_path / "dir.json").steps == {}  # unreadable -> fresh


def test_done_goes_stale_when_a_dependency_runs_again(dutch, opts):
    steps = {s.key: s for s in pl.plan(dutch, opts)}
    st = pl.Status(opts.workdir / "s.json")
    st.record("clean", pl.DONE, finished=10.0)
    st.record("tokenizer", pl.DONE, finished=20.0)
    assert st.is_done(steps["tokenizer"])
    st.record("clean", pl.DONE, finished=30.0)  # cleaned again (more data)
    assert not st.is_done(steps["tokenizer"])
    st.record("train", pl.PAUSED, finished=40.0)
    assert st.finished_at("train") is None and not st.is_done(steps["train"])
    assert not st.is_done(steps["xbu"])  # never ran


def test_training_reopens_when_more_steps_are_requested(dutch, opts):
    train = {s.key: s for s in pl.plan(dutch, opts)}["train"]
    st = pl.Status(opts.workdir / "s.json")
    st.record("train", pl.DONE, target=100_000)
    assert not st.is_done(train)  # now asked for 200.000
    st.record("train", pl.DONE, target=200_000)
    assert st.is_done(train)


def test_adopt_existing_downloads(dutch, opts):
    steps = pl.plan(dutch, opts)
    raw = opts.workdir / "raw"
    raw.mkdir(parents=True)
    (raw / "fineweb2.txt").write_text("x" * 2_000_000, encoding="utf-8")
    (raw / "c4.txt").write_text("", encoding="utf-8")  # empty: not adopted
    st = pl.Status(opts.workdir / "s.json")
    st.record("download:wikipedia", pl.DONE, count=7)  # already known: left alone
    assert st.adopt_existing(steps) == ["download:fineweb2"]
    rec = st.steps["download:fineweb2"]
    assert rec["summary"] == "already present (2 MB)" and rec["count"] is None
    assert rec["finished"] == pytest.approx(os.path.getmtime(raw / "fineweb2.txt"))


def test_total_hint_sums_known_counts(dutch, opts):
    by = {s.key: s for s in pl.plan(dutch, opts)}
    st = pl.Status(opts.workdir / "s.json")
    for i, key in enumerate(by["clean"].deps):
        st.record(key, pl.DONE, count=10 * (i + 1))
    assert st.total_hint(by["clean"]) == 150  # 10+20+30+40+50
    st.record("download:c4", pl.DONE, count=None)  # adopted file: count unknown
    assert st.total_hint(by["clean"]) is None
    assert st.total_hint(by["tokenizer"]) is None  # no total_from


def test_invalidate_forgets_step_and_everything_after(dutch, opts):
    steps = pl.plan(dutch, opts)
    st = pl.Status(opts.workdir / "s.json")
    for s in steps:
        st.record(s.key, pl.DONE)
    gone = pl.invalidate(st, steps, "xbu")
    assert gone == ["xbu", "train", "convert", "quantize"]
    assert "tokenizer" in st.steps and "xbu" not in st.steps
    with pytest.raises(KeyError):
        pl.invalidate(st, steps, "bestaat-niet")


def test_extra_args_restarts_training_after_a_new_tokenizer(dutch, opts):
    train = {s.key: s for s in pl.plan(dutch, opts)}["train"]
    st = pl.Status(opts.workdir / "s.json")
    assert pl.extra_args(train, st) == []  # no checkpoint yet
    train.checkpoint.parent.mkdir(parents=True)
    train.checkpoint.write_bytes(b"x")
    assert pl.extra_args(train, st) == []  # no tokenizer record
    st.record("tokenizer", pl.DONE, finished=time.time() - 3600)
    assert pl.extra_args(train, st) == []  # tokenizer older than checkpoint
    st.record("tokenizer", pl.DONE, finished=time.time() + 3600)
    assert pl.extra_args(train, st) == ["--fresh"]


# ── parsing + formatting ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "line,count",
    [
        ("wrote 3000000 lines from fineweb2 -> raw/f.txt", 3_000_000),
        ("wrote 120 synthetic lines -> raw/s.txt", 120),
        ("kept 2616 lines from 3204 raw lines -> data/clean.txt", 2616),
        ("2616 sentences -> 10464 lines -> data/xbu.txt", 10_464),
        ("saved model to models/nl", None),
    ],
)
def test_parse_count(line, count):
    assert pl.parse_count(line) == count


def test_parse_paused():
    assert pl.parse_paused("paused at step 202/5000 (Ctrl+C). Run …") == (202, 5000)
    assert pl.parse_paused("saved model to x") is None


def test_formatting():
    assert pl.fmt_int(12345678) == "12,345,678"
    assert [pl.fmt_compact(n) for n in (950, 12_300, 4_500_000, 2e9)] == [
        "950",
        "12.3k",
        "4.5M",
        "2.0G",
    ]
    assert [pl.fmt_duration(s) for s in (45, 125, 3725, 90_000)] == [
        "45s",
        "2m 05s",
        "1h 02m",
        "1d 01h",
    ]
    assert pl.fmt_duration(None) == pl.fmt_duration(-1) == pl.fmt_duration(float("nan")) == "?"
    assert pl.bar(0.5, 4) == "██░░" and pl.bar(2, 2) == "██" and pl.bar(-1, 2) == "░░"


def test_rate_and_eta_use_a_sliding_window():
    r = pl.Rate(window=10)
    assert r.per_second() is None and r.eta(0, 100) is None
    r.add(0, 0)
    r.add(5, 50)
    assert r.per_second() == 10 and r.eta(50, 100) == 5
    assert r.eta(100, 100) is None and r.eta(50, None) is None
    r.add(20, 50)  # stalled: window drops the oldest sample, no progress since
    assert r.per_second() is None
    r2 = pl.Rate()
    r2.add(1, 5)
    r2.add(1, 6)  # same timestamp
    assert r2.per_second() is None


def test_profile_is_active_dutch_by_default():
    assert language.active().code == "nl"


def test_tokenizer_is_kept_once_built_so_new_data_continues_the_model(dutch, opts):
    by = {s.key: s for s in pl.plan(dutch, opts)}
    assert by["tokenizer"].deps == ["clean"]  # not built yet: built from the clean text

    tok = opts.workdir / "data" / "tok" / "nl.model"
    tok.parent.mkdir(parents=True)
    tok.write_bytes(b"x")
    steps = pl.plan(dutch, opts)
    by = {s.key: s for s in steps}
    assert by["tokenizer"].deps == []

    status = pl.Status(opts.workdir / "status.json")
    for i, key in enumerate(["tokenizer", "check", "xbu", "train"]):
        status.record(key, pl.DONE, finished=100 + i)
    status.record("clean", pl.DONE, finished=500)  # new data cleaned afterwards
    assert status.is_done(by["tokenizer"]) and status.is_done(by["check"])
    assert not status.is_done(by["xbu"])
    status.record("xbu", pl.DONE, finished=600)
    assert not status.is_done(by["train"])  # continues on the new data
    assert pl.invalidate(status, steps, "clean") == ["clean", "xbu", "train", "convert", "quantize"]

    rebuilt = pl.plan(dutch, pl.Options(workdir=opts.workdir, keep_tokenizer=False))
    assert {s.key: s for s in rebuilt}["tokenizer"].deps == ["clean"]
