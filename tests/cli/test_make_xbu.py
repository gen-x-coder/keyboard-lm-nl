from cli import make_xbu


def test_make_xbu_writes_original_plus_variants_deterministically(tmp_path):
    src = tmp_path / "in.txt"
    src.write_text("zażółć gęślą jaźń kot pies dom\n\nala ma kota tutaj\n", encoding="utf-8")
    out = tmp_path / "out" / "xbu.txt"

    rc = make_xbu.main(["--input", str(src), "--output", str(out), "--seed", "1", "--copies", "2"])

    assert rc == 0
    text = out.read_text(encoding="utf-8")
    assert "zażółć gęślą jaźń kot pies dom" in text  # original always kept
    assert "<XBU>" in text  # at least one augmented variant

    # same seed -> identical output (determinism)
    out2 = tmp_path / "out2.txt"
    make_xbu.main(["--input", str(src), "--output", str(out2), "--seed", "1", "--copies", "2"])
    assert out.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8")


def test_make_xbu_output_does_not_depend_on_worker_count(tmp_path, monkeypatch):
    monkeypatch.setattr(make_xbu, "CHUNK_LINES", 3)  # several chunks from a small file
    src = tmp_path / "in.txt"
    src.write_text(
        "\n".join(f"Dit is zin nummer {i} over de ideeën van België" for i in range(20)) + "\n",
        encoding="utf-8",
    )
    outs = []
    for workers in ("1", "2"):
        out = tmp_path / f"w{workers}.txt"
        assert make_xbu.main(["--input", str(src), "--output", str(out), "--workers", workers]) == 0
        outs.append(out.read_text(encoding="utf-8"))
    assert outs[0] == outs[1]
    assert outs[0].count("Dit is zin nummer") >= 20  # every original kept


def test_default_workers_leaves_a_core_free(monkeypatch):
    from cli import _runtime

    monkeypatch.setattr(_runtime.os, "cpu_count", lambda: 8)
    assert _runtime.default_workers() == 7
    monkeypatch.setattr(_runtime.os, "cpu_count", lambda: None)
    assert _runtime.default_workers() == 1


def test_make_xbu_skips_a_chunk_of_only_blank_lines(tmp_path, monkeypatch):
    monkeypatch.setattr(make_xbu, "CHUNK_LINES", 2)
    src = tmp_path / "in.txt"
    src.write_text("\n\nDat is een kat hier\n", encoding="utf-8")
    out = tmp_path / "out.txt"
    assert make_xbu.main(["--input", str(src), "--output", str(out), "--workers", "1"]) == 0
    assert out.read_text(encoding="utf-8").startswith("Dat is een kat hier\n")
