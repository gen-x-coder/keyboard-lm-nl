"""Pause / resume of 06_train_model, for real (tiny CPU model, seconds).

Covers every way a night's training can end: --max-hours, Ctrl+C, a leftover
STOP file, and continuing afterwards from checkpoint.pt — plus the guard against
resuming with a different model shape.
"""

import pytest

torch = pytest.importorskip("torch")
spm = pytest.importorskip("sentencepiece")
pytest.importorskip("transformers")

from cli import train_model  # noqa: E402
from keyboard_lm import datamix  # noqa: E402
from tests.integration.test_convert_smoke import _train_tiny_tokenizer  # noqa: E402

TINY = ["--tier", "low", "--hidden", "32", "--layers", "2", "--heads", "2", "--ffn", "64"]


def _args(corpus, sp_model, out, steps, *extra):
    return [
        "--input",
        str(corpus),
        "--sp-model",
        sp_model,
        "--output-dir",
        str(out),
        *TINY,
        "--batch-size",
        "2",
        "--grad-accum",
        "1",
        "--steps",
        str(steps),
        "--device",
        "cpu",
        *extra,
    ]


def _ckpt(out):
    return torch.load(out / "checkpoint.pt", weights_only=False)


def test_max_hours_pauses_then_same_command_resumes_and_finishes(tmp_path, capsys):
    sp_model, corpus = _train_tiny_tokenizer(tmp_path)
    out = tmp_path / "m"

    # --max-hours 0: stops cleanly right after the first step.
    assert train_model.main(_args(corpus, sp_model, out, 5, "--max-hours", "0")) == 0
    first = capsys.readouterr().out
    assert "paused at step 1/5" in first
    assert "saved model to" not in first  # a pause is not "done"
    assert _ckpt(out)["step"] == 1
    assert (out / "config.json").exists()  # half-trained model is convertible already
    w1 = _ckpt(out)["model"]["model.embed_tokens.weight"].clone()

    # Same command without the limit: continues at step 1 and finishes.
    assert train_model.main(_args(corpus, sp_model, out, 5)) == 0
    second = capsys.readouterr().out
    assert "resuming at step 1/5" in second
    assert "saved model to" in second
    state = _ckpt(out)
    assert state["step"] == 5
    assert not torch.equal(state["model"]["model.embed_tokens.weight"], w1)  # it trained on
    assert state["optimizer"]["state"]  # Adam moments survived the pause

    # Running it again is a no-op that says so.
    assert train_model.main(_args(corpus, sp_model, out, 5)) == 0
    assert "already finished (5/5 steps)" in capsys.readouterr().out


def test_ctrl_c_keeps_finished_steps(tmp_path, capsys, monkeypatch):
    sp_model, corpus = _train_tiny_tokenizer(tmp_path)
    out = tmp_path / "m"
    real = datamix.tokenize_and_chunk

    def interrupted(*a, **k):
        # batch=2, grad_accum=1: chunks 0-5 feed steps 1-3; Ctrl+C during step 4.
        for i, chunk in enumerate(real(*a, **k)):
            if i == 6:
                raise KeyboardInterrupt
            yield chunk

    monkeypatch.setattr(datamix, "tokenize_and_chunk", interrupted)
    assert train_model.main(_args(corpus, sp_model, out, 10)) == 0
    assert "paused at step 3/10 (Ctrl+C)" in capsys.readouterr().out
    assert _ckpt(out)["step"] == 3


def test_leftover_stop_file_is_cleared_and_fresh_restarts(tmp_path, capsys):
    sp_model, corpus = _train_tiny_tokenizer(tmp_path)
    out = tmp_path / "m"
    out.mkdir()
    (out / "STOP").write_text("", encoding="utf-8")  # from an earlier session

    assert train_model.main(_args(corpus, sp_model, out, 2)) == 0
    assert "saved model to" in capsys.readouterr().out  # not stopped at once
    assert not (out / "STOP").exists()

    assert train_model.main(_args(corpus, sp_model, out, 3, "--fresh")) == 0
    assert "resuming" not in capsys.readouterr().out
    assert _ckpt(out)["step"] == 3


def test_resume_refuses_a_different_model_shape(tmp_path):
    sp_model, corpus = _train_tiny_tokenizer(tmp_path)
    out = tmp_path / "m"
    assert train_model.main(_args(corpus, sp_model, out, 1)) == 0

    other = _args(corpus, sp_model, out, 3)
    other[other.index("--hidden") + 1] = "64"
    with pytest.raises(SystemExit, match="different model shape"):
        train_model.main(other)


def test_resume_loads_the_checkpoint_on_the_cpu(tmp_path, monkeypatch):
    # On a GPU, loading straight to "cuda" turned the saved RNG state into a CUDA
    # tensor, which torch.set_rng_state rejects. It must always load on the CPU.
    sp_model, corpus = _train_tiny_tokenizer(tmp_path)
    out = tmp_path / "m"
    assert train_model.main(_args(corpus, sp_model, out, 1)) == 0
    seen = []
    real_load = torch.load

    def spy(*a, **k):
        seen.append(k.get("map_location"))
        return real_load(*a, **k)

    monkeypatch.setattr(torch, "load", spy)
    assert train_model.main(_args(corpus, sp_model, out, 2)) == 0
    assert seen == ["cpu"]
