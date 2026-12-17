from cli import convert_gguf


def test_convert_main_validates_then_invokes_converter(tmp_path, monkeypatch):
    called = {}
    monkeypatch.setattr(convert_gguf, "_convert", lambda *a: called.setdefault("args", a))
    out = tmp_path / "sub" / "pl.gguf"  # parent must be created

    rc = convert_gguf.main(
        [
            "--model-dir",
            str(tmp_path),
            "--sp-model",
            str(tmp_path / "t.model"),
            "--output",
            str(out),
        ]
    )

    assert rc == 0
    model_dir, sp_model, out_path, name, languages, features, info = called["args"]
    assert model_dir == str(tmp_path)
    assert languages == ["nl"] and name == "nl_keyboard"
    assert info["author"] == "Lucas Bonsel" and info["license"] == "CC-BY-NC-4.0"
    assert features == convert_gguf.gguf_meta.DEFAULT_FEATURES
    assert out.parent.exists()


def test_convert_main_refuses_unsupported_features(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(convert_gguf, "_convert", lambda *a: None)
    rc = convert_gguf.main(
        [
            "--model-dir",
            "m",
            "--sp-model",
            "s",
            "--output",
            str(tmp_path / "o.gguf"),
            "--features",
            "totally_made_up_feature",
        ]
    )
    assert rc == 1
    assert "refusing to write Unsupported" in capsys.readouterr().err


def test_convert_main_flags_override_profile_model_info(tmp_path, monkeypatch):
    called = {}
    monkeypatch.setattr(convert_gguf, "_convert", lambda *a: called.setdefault("args", a))
    args = ["--model-dir", str(tmp_path), "--sp-model", "t.model", "--output", str(tmp_path / "x")]
    assert convert_gguf.main([*args, "--author", "Iemand", "--description", "Test"]) == 0
    info = called["args"][-1]
    assert info == {
        "description": "Test",
        "author": "Iemand",
        "license": "CC-BY-NC-4.0",
    }
