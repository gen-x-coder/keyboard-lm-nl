from cli import clean


def test_clean_main_writes_kept_lines_from_multiple_inputs(tmp_path, capsys):
    f1 = tmp_path / "a.txt"
    f1.write_text("Dat is een kleine kat\nПривет это een kat hier\n", encoding="utf-8")
    f2 = tmp_path / "b.txt"
    f2.write_text("Ik heb goede ideeën voor België\nkat hond\n", encoding="utf-8")
    out = tmp_path / "sub" / "out.txt"  # parent dir must be created

    rc = clean.main(["--input", str(f1), str(f2), "--output", str(out)])

    assert rc == 0
    lines = out.read_text(encoding="utf-8").splitlines()
    assert "Dat is een kleine kat" in lines  # kept
    assert "Ik heb goede ideeën voor België" in lines  # kept, accents intact
    assert "kat hond" not in lines  # dropped: too few words
    assert not any("Привет" in ln for ln in lines)  # dropped: foreign script
    assert "kept" in capsys.readouterr().out


def test_clean_main_expands_wildcards_itself(tmp_path):
    # PowerShell passes "raw/*.txt" through literally; the CLI must expand it.
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a.txt").write_text("Dat is een kleine kat\n", encoding="utf-8")
    (raw / "b.txt").write_text("Waar is de sleutel nou\n", encoding="utf-8")
    out = tmp_path / "out.txt"

    rc = clean.main(["--input", str(raw / "*.txt"), "--output", str(out)])

    assert rc == 0
    assert out.read_text(encoding="utf-8").splitlines() == [
        "Dat is een kleine kat",
        "Waar is de sleutel nou",
    ]


def test_clean_output_does_not_depend_on_worker_count(tmp_path, monkeypatch):
    from cli import _runtime

    real = _runtime.map_chunks
    monkeypatch.setattr(_runtime, "map_chunks", lambda *a, **k: real(*a[:4], chunk_lines=2, **k))
    src = tmp_path / "in.txt"
    src.write_text(
        "kort\n" + "\n".join(f"Dit is regel {i} en het is lang genoeg" for i in range(9)) + "\n",
        encoding="utf-8",
    )
    outs = []
    for workers in ("1", "2"):
        out = tmp_path / f"w{workers}.txt"
        assert clean.main(["--input", str(src), "--output", str(out), "--workers", workers]) == 0
        outs.append(out.read_text(encoding="utf-8"))
    assert outs[0] == outs[1] and outs[0].count("\n") == 9


def test_clean_writes_nothing_for_a_chunk_without_keepers(tmp_path):
    src = tmp_path / "in.txt"
    src.write_text("kort\nook kort\n", encoding="utf-8")
    out = tmp_path / "out.txt"
    assert clean.main(["--input", str(src), "--output", str(out), "--workers", "1"]) == 0
    assert out.read_text(encoding="utf-8") == ""
