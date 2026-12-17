# Changelog

## [0.3.0] - 2026-12-17

First public release.

- Dutch language profile; Polish profile as a second example. Everything
  language-specific (accents, language detection, abbreviations, data sources,
  benchmarks, Ollama prompt, model description) lives in `languages/<code>.toml`.
- `app.py`: runs the whole pipeline with a live overview, remembers what is
  done, resumes where it left off, redoes steps whose input changed, graceful
  Ctrl+C, trial runs (`--trial`) and nightly sessions (`--max-hours`).
- Pausable training: periodic atomic checkpoints, resume on CPU or GPU,
  `STOP` file, `--fresh`.
- Training: cosine learning-rate schedule with warm-up, scattered data reads so
  every batch mixes all sources, background batch preparation, fused AdamW.
- Cleaning and autocorrect-data generation use all CPU cores; long paragraphs
  are split into sentences instead of dropped; outputs are written atomically.
- Windows support: wildcard inputs in PowerShell, UTF-8 console output.
- GGUF metadata includes description, author and licence (shown in FUTO).

Derived from [keyboard-lm-pl](https://codeberg.org/arek/keyboard-lm-pl), whose
own history covers the original pipeline.
