# keyboard-lm-nl

Train a **Dutch** transformer model for next-word prediction and autocorrect in
[FUTO Keyboard](https://keyboard.futo.org) (Android), and import it on your phone as a `.gguf`
file. FUTO only ships an English transformer model
([issue #1212](https://github.com/futo-org/android-keyboard/issues/1212)).

What the model learns:

- **next word:** `Met vriendelijke` → `groet`, `Verenigde` → `Staten`
- **typo correction:** `vabdaag` → `vandaag`
- **restoring accents:** `belgie` → `België`, `cafe` → `café`, `coordinatie` → `coördinatie`

Dutch is the default, but everything language-specific lives in **one profile file**, so the same
pipeline trains other Latin-script languages too (a Polish profile is included as a second
example).

```
 keyboard-lm-nl · Nederlands (nl) · workdir work/nl                          21:14
 ─────────────────────────────────────────────────────────────────────────────────
  ✓ Download fineweb2          20,000,000 lines                           4m 12s
  ✓ Download opensubtitles     7,412,330 lines                            1m 10s
  ✓ Clean                      27,995,241 lines                          34m 36s
  ✓ Train tokenizer            done                                          41s
  ✓ Check tokenizer            ok                                             0s
  ✓ Autocorrect data           106,563,951 lines                         35m 32s
  ▶ Train                      ████████░░░░░░░░░░░░░░░░  33.0%  26.4k/80.0k steps  loss 2.418  23h 41m left
  · Convert to GGUF
  · Quantize (Q6_K etc.)
 ─────────────────────────────────────────────────────────────────────────────────
  Train  ·  running 1h 25m  ·  1.6 s per step  ·  done around Wed 17:35
  pauses automatically around 06:00 (--max-hours 8)
 ─────────────────────────────────────────────────────────────────────────────────
  Ctrl+C = stop cleanly (the running step finishes)  ·  2× Ctrl+C = stop now
```

> **Status / caveat.** This produces a *community* model in FUTO's current transformer import
> format. FUTO has said its ML parts are being revisited, so a future FUTO version may stop
> accepting models made this way. Tested with FUTO Keyboard on Android in December 2026.

## Just want the model?

Download `nl-Q6_K.gguf` from [Hugging Face](https://huggingface.co/deliciousagony/keyboard-lm-nl/tree/main), then on your phone:
FUTO Keyboard → Settings → **Languages & Models** → Dutch → transformer model → import the file,
and switch on **Transformer LM** under text prediction.

## Train it yourself

Needs Python 3.11–3.12, git and an NVIDIA GPU. On a laptop RTX 4070 (8 GB) an 80,000-step run of
the default model (~57M parameters) takes about 35 hours, which you can spread over several nights.

### 1. Install (Windows, PowerShell)

```powershell
git clone https://github.com/gen-x-coder/keyboard-lm-nl
cd keyboard-lm-nl
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu132
pip install -e ".[dev,train]"
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Install torch **first**, from the CUDA index; otherwise pip installs the CPU build and training
takes weeks. The last line must print `... True`. Pick the CUDA index that matches your driver on
[pytorch.org](https://pytorch.org/get-started/locally/). On Linux, `pip install -e ".[dev,train]"`
alone usually gets a CUDA build.

**Optional:** put the contents of the llama.cpp Windows zip (`...-bin-win-cpu-x64.zip` from the
[llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases)) in `tools\`. The app then
also makes the smaller `Q6_K` file, which runs faster on a phone. Without it you get only the
large `f16` file, which works but is slower.

### 2. Trial run (1–2 hours)

```powershell
python app.py --trial
```

This downloads text, cleans it, builds the tokenizer and autocorrect data, trains 3,000 steps and
converts the result to `work\nl\gguf\trial-*.gguf`. Import it on your phone to check the whole
chain works before training for days. The trial is kept separate: the real run starts at step 0.

### 3. The real run, spread over nights

```powershell
python app.py --steps 80000 --max-hours 8
```

- **Next night:** run the same command again. Finished steps are skipped and training continues
  where it paused.
- **Sleep mode:** turn it off and keep the lid open while training:
  `powercfg /change standby-timeout-ac 0`.

## Stopping and continuing

| You do | What happens |
|---|---|
| **Ctrl+C** (once) | The running step finishes, then the app stops. During training only the current training step finishes and everything is saved: a matter of seconds. |
| **Ctrl+C** (twice) | Stop now. Training loses at most the last 15 minutes (it saves every 15 minutes); a half-finished download or clean simply runs again next time. |
| `--max-hours 8` | Training pauses by itself after 8 hours. |
| Window closed, power cut, crash | Same as Ctrl+C twice. |

Everything lives in `work\<lang>\`:

| Folder / file | Contents |
|---|---|
| `raw\` | downloaded text |
| `data\` | cleaned text, tokenizer, autocorrect data |
| `models\` | the model and its checkpoint |
| `gguf\` | the files for your phone |
| `logs\` | full output of every step |
| `status.json` | what is done |

## Useful options

| Command | What it does |
|---|---|
| `python app.py --status` | show what is done and what is left |
| `python app.py --redo clean` | redo a step (and everything after it) |
| `python app.py --redo download:fineweb2` | download that source again, e.g. after raising its `limit` |
| `python app.py --steps 116000` | train on from where the last run ended |
| `python app.py --tier medium` | bigger model (better, slower, more memory) |
| `python app.py --synthetic` | also generate informal sentences with a local Ollama |
| `python app.py --train-extra "--batch-size 16 --grad-accum 16"` | if you run out of GPU memory |
| `python app.py --languages` | list the available language profiles |

The app also handles two cases by itself:

- **Changed input:** when an earlier step is redone, the steps after it are redone too.
- **The tokenizer is kept:** once it exists, new data doesn't rebuild it, so training continues
  from the current model. It can spell any word in sub-word pieces, so new words are no problem.
  To rebuild it on purpose: `--redo tokenizer`. Training then starts over, because an old
  checkpoint doesn't fit the new tokens.

## Adding data to a trained model

1. Add a `[[sources]]` entry to `languages/nl.toml`, or raise the `limit` of an existing one
   (then also `--redo download:<key>`).
2. Run the app with a higher step count, e.g. `python app.py --steps 150000 --max-hours 8`.

The app downloads the new source, cleans and builds the autocorrect data again (about an hour),
then continues training from the current model on the combined data.

A source can also be plain-text files on the web, one sentence per line (`.gz` is fine):

```toml
[[sources]]
key = "mytexts"
urls = ["https://example.org/sentences.txt"]
repeat = 3   # optional: give a small source more weight
```

Different *kinds* of text help most. The default model (~57M parameters) is close to full on web
text, so more of the same adds little.

Measure a model with `09_eval.py`:

```powershell
python 09_eval.py --model-dir work\nl\models\nl --sp-model work\nl\data\tok\nl.model --eval-file <some-held-out-text.txt> --show-examples
```

It reports accent restoration, next-word accuracy and perplexity.

## Another language

Everything language-specific is in **one file**: `languages/nl.toml`. To add one, for example
German:

1. Copy `languages/nl.toml` to `languages/de.toml`.
2. Edit it. It is fully commented; the parts are:
   - the language code
   - the accented letters (`ä` → `a`, `ö` → `o`, `ü` → `u`)
   - typical function words for language detection
   - abbreviations
   - the data sources (`deu_Latn`, `de`, `20231101.de`)
   - test cases
   - the Ollama prompt
3. Run `python app.py --lang de`.

Mistakes in a profile are reported straight away, with what is wrong. **Limitation:** Latin-script
languages only, because FUTO's autocorrect input knows just `a`–`z`.

## How it works

`app.py` runs the numbered scripts one by one; each also works on its own (`--help`, `--lang`):

| Script | Step |
|---|---|
| `01_download.py` | stream text from Hugging Face datasets |
| `02_clean_training_data.py` | language filter, cleanup, long paragraphs split into sentences (all CPU cores) |
| `03_generate_synthetic.py` | optional extra sentences via Ollama |
| `04_train_tokenizer.py` / `04b_check_tokenizer.py` | SentencePiece tokenizer + FUTO's special-token contract |
| `05_make_xbu_data.py` | autocorrect training data from simulated typos (all CPU cores) |
| `06_train_model.py` | Llama model training: bf16, cosine LR schedule, scattered data reads, pausable |
| `07_convert_to_gguf.py` | GGUF with FUTO's `keyboardlm.*` metadata |
| `08_quantize.py` | `Q3_K_M`, `Q4_0`, `Q6_K`, `Q8_0` via llama-quantize |
| `09_eval.py` / `10_release_notes.py` | metrics and release notes |

The library code is in `keyboard_lm/` and is fully unit-tested:

```bash
pip install -e ".[dev]"
pytest -q          # tests needing torch skip themselves without the [train] extra
ruff check .
```

## Credits and licence

- Based on [keyboard-lm-pl](https://codeberg.org/arek/keyboard-lm-pl) by arek (Polish), which
  in turn followed [keyboard-lm-de](https://github.com/jblechert/keyboard-lm-de) by jblechert.
  The FUTO format contract, tokenizer setup and much of the training pipeline come from there.
  This project adds the language profiles, the Windows support, the pausable training and the
  app.
- **Code:** MIT, keeping the original copyright (see [LICENSE](LICENSE)).
- **Released model weights:** CC BY-NC 4.0, like the Polish and German models.
- **Training data** has its own licences: FineWeb-2 and C4 (ODC-By), Wikipedia (CC BY-SA),
  OpenSubtitles, Common Voice (CC0). Mention them when you share a model.
