from cli import download
from keyboard_lm import sources


def test_download_writes_extracted_lines_and_drains_source(tmp_path, monkeypatch, capsys):
    records = [
        {"text": "Pierwsze.\nDrugie."},
        {"text": ""},
        {"other": "skip"},
        {"text": "Trzecie."},
    ]
    monkeypatch.setattr(download, "_load_dataset", lambda source: records)
    out = tmp_path / "raw" / "c4.txt"

    rc = download.main(["--source", "c4", "--output", str(out)])

    assert rc == 0
    assert out.read_text(encoding="utf-8").splitlines() == ["Pierwsze.", "Drugie.", "Trzecie."]
    assert "wrote 3 lines from c4" in capsys.readouterr().out


def test_download_respects_limit_on_an_unbounded_source(tmp_path, monkeypatch):
    def endless(source):
        while True:
            yield {"text": "x y z"}

    seen = {}

    def fake_loader(source):
        seen["s"] = source
        return endless(source)

    monkeypatch.setattr(download, "_load_dataset", fake_loader)
    out = tmp_path / "fw.txt"

    rc = download.main(["--source", "fineweb2", "--output", str(out), "--limit", "2"])

    assert rc == 0
    assert out.read_text(encoding="utf-8").splitlines() == ["x y z", "x y z"]
    # The CLI passed the resolved Source for the requested key through to the loader.
    assert seen["s"] is sources.get_sources()["fineweb2"]


def test_download_rejects_a_source_the_language_does_not_have(tmp_path, capsys):
    rc = download.main(["--source", "nope", "--output", str(tmp_path / "x.txt")])
    assert rc == 2
    err = capsys.readouterr().err
    assert "choose from: c4, commonvoice, fineweb2, opensubtitles, wikipedia" in err


def test_download_passes_data_files_and_trust_flags(monkeypatch):
    import sys
    import types

    calls = {}
    fake = types.SimpleNamespace(load_dataset=lambda *a, **k: calls.update(args=a, kwargs=k) or [])
    monkeypatch.setitem(sys.modules, "datasets", fake)
    src = sources.Source("s", "org/s", None, "train", "t", True, "train.jsonl.gz")
    download._load_dataset(src)
    assert calls["kwargs"] == {
        "split": "train",
        "streaming": True,
        "data_files": "train.jsonl.gz",
        "trust_remote_code": True,
    }


def test_url_source_reads_plain_and_gzipped_files(monkeypatch):
    import gzip
    import io

    files = {
        "https://x/a.txt": b"Eerste zin.\n\nTweede zin.\n",
        "https://x/b.txt.gz": gzip.compress(b"Derde zin.\n"),
    }
    src = sources.Source("cv", None, None, "train", "text", urls=tuple(files))
    records = list(download._load_urls(src, opener=lambda url: io.BytesIO(files[url])))
    assert list(sources.iter_lines(records, "text")) == ["Eerste zin.", "Tweede zin.", "Derde zin."]


def test_repeated_source_is_written_whole_n_times(tmp_path, monkeypatch, capsys):
    import dataclasses

    base = sources.get_sources()["commonvoice"]
    monkeypatch.setattr(sources, "get_sources", lambda: {"cv": dataclasses.replace(base, repeat=3)})
    monkeypatch.setattr(download, "_load_urls", lambda source: [{"text": "a"}, {"text": "b"}])
    out = tmp_path / "cv.txt"

    assert download.main(["--source", "cv", "--output", str(out), "--limit", "2"]) == 0
    assert out.read_text(encoding="utf-8").splitlines() == ["a", "b"] * 3
    assert "wrote 6 lines (2 different, each 3x) from cv" in capsys.readouterr().out
