# Contributing

Issues and pull requests are welcome, especially new language profiles.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"            # light: library + tests
pip install -e ".[dev,train]"      # full: also torch/transformers for training
```

## Before you open a pull request

```bash
ruff check . && ruff format --check .
pytest -q
```

The library in `keyboard_lm/` is pure and kept at 100% line and branch coverage
(`pytest --cov=keyboard_lm --cov=cli --cov-branch`, with the `[train]` extra installed).
The heavy parts (GPU training, dataset streaming, llama-quantize) are marked
`# pragma: no cover` and exercised by the small CPU integration tests in `tests/integration/`.

## Adding a language

1. Copy `languages/nl.toml` to `languages/<code>.toml` and fill it in (it is commented).
2. Check it loads: `python app.py --lang <code> --status`.
3. Do a trial run: `python app.py --lang <code> --trial`, and try the model in FUTO.
4. Open a pull request with the profile, and mention which FUTO version you tested.

Latin-script languages only: FUTO's autocorrect input knows just `a`–`z`.
