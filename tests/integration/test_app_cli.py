"""app.py command-line paths that need no training (fast, no torch)."""

import app


def test_status_shows_plan_and_adopts_existing_downloads(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw = tmp_path / "work" / "nl" / "raw"
    raw.mkdir(parents=True)
    (raw / "fineweb2.txt").write_text("Dit is een zin\n", encoding="utf-8")
    assert app.main(["--status"]) == 0
    out = capsys.readouterr().out
    assert "keyboard-lm-nl · Nederlands (nl)" in out
    assert "✓ Download fineweb2" in out and "already present" in out
    assert "skipped: llama-quantize not found" in out
    assert "Next step: Download opensubtitles" in out


def test_languages_lists_profiles(capsys):
    assert app.main(["--languages"]) == 0
    out = capsys.readouterr().out
    assert "nl" in out and "Nederlands" in out and "Polski" in out


def test_bad_language_and_unknown_step(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert app.main(["--lang", "zz"]) == 2
    assert "Error in language profile" in capsys.readouterr().out
    assert app.main(["--redo", "does-not-exist", "--status"]) == 2
    assert "Choose from: download:fineweb2" in capsys.readouterr().out


def test_redo_download_removes_the_file_so_it_is_fetched_again(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw = tmp_path / "work" / "nl" / "raw"
    raw.mkdir(parents=True)
    (raw / "c4.txt").write_text("oud\n", encoding="utf-8")
    assert app.main(["--status"]) == 0  # adopts c4
    assert app.main(["--redo", "download:c4", "--status"]) == 0
    out = capsys.readouterr().out
    assert "Will be redone: download:c4, clean" in out
    assert not (raw / "c4.txt").exists()


def test_find_llama_quantize(tmp_path, monkeypatch):
    exe = tmp_path / "llama-quantize"
    exe.write_text("", encoding="utf-8")
    assert app.find_llama_quantize(str(exe), tmp_path) == str(exe)
    assert app.find_llama_quantize(str(tmp_path / "nope"), tmp_path) is None
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / ("llama-quantize.exe" if app.IS_WINDOWS else "llama-quantize")).write_text("")
    monkeypatch.setattr(app, "ROOT", tmp_path / "elders")
    assert app.find_llama_quantize(None, tmp_path).startswith(str(tools))


def test_clip_counts_visible_characters_only():
    assert app._clip("abcdef", 3) == "abc"
    assert app._clip("\x1b[32mabcdef\x1b[0m", 2) == "\x1b[32mab\x1b[0m"


def test_scripts_get_the_same_profile_as_the_app(tmp_path):
    from keyboard_lm import language
    from keyboard_lm import pipeline as pl

    opts = pl.Options(workdir=tmp_path)
    bundled = app.App(language.load("nl"), opts, app.Term())
    assert bundled._lang_arg() == "nl"
    copy = tmp_path / "mine.toml"
    copy.write_text((language.LANGUAGES_DIR / "nl.toml").read_text("utf-8"), "utf-8")
    custom = app.App(language.load(str(copy)), opts, app.Term())
    assert custom._lang_arg() == str(copy.resolve())
