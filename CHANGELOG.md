# Changelog

## [0.4.0] - 2026-12-19

- Add data to a trained model: the tokenizer is now kept once it exists, so a new
  source (or a higher limit) continues training the current model instead of
  starting over. Rebuild it on purpose with `--redo tokenizer`.
- Sources can be plain-text files on the web (`urls`, `.gz` allowed), and a
  small source can be given more weight (`repeat`).
- Dutch profile: Common Voice sentences added (short sentences written to be
  read aloud, CC0).
- A language profile given as a file path now also reaches the step scripts.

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
