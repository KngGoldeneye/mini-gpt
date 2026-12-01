# mini-gpt: a small GPT trained from scratch

A small transformer language model in PyTorch, with a hand-written BPE tokenizer,
trained from scratch on Python code and writing about Python, and runnable
entirely in the browser.

The website runs **v3**: 15.8M parameters, trained on 36 MB of Python code and
documentation on a free Colab T4 GPU in about 32 minutes, reaching validation
perplexity 12.6. Training instructions are in [`colab_setup.md`](colab_setup.md).

**Try it in your browser:** https://knggoldeneye.github.io/mini-gpt/

The web demo runs the trained model in plain JavaScript, with no server. Type a
prompt and watch it write one token at a time, then click any token to see:
- the next-token probabilities, before and after repetition penalty,
  temperature, top-k and top-p, with labels on the tokens each setting changed
- what each of the 64 attention heads (8 layers x 8 heads) looked at when it
  chose that token
- how your prompt was split into BPE tokens, live as you type
- which tokens have slid out of the 512-token context window on long runs

## What's inside

| File | What it does |
|---|---|
| `prepare_data.py` | Downloads 42 pinned, permissively licensed sources and builds `data/train.txt` / `data/val.txt`: ~36 MB, de-duplicated, half code and half prose |
| `bpe.py` | Byte-pair-encoding subword tokenizer, from scratch (4,096 merges, vocab 4,192) |
| `model.py` | GPT with RoPE, RMSNorm, SwiGLU, tied embeddings, 512-token context |
| `train.py` | AdamW, warmup + cosine LR, gradient clipping, val perplexity, early stopping, `--resume`; CUDA float16 mixed precision |
| `runtime.py` | Shared data/output paths (flags or environment variables) and device auto-detection |
| `generate.py` | Prompt the model from the command line, with temperature / top-k / top-p / repetition penalty |
| `export_web.py` | Quantises the checkpoint to int8 (`web/model.bin`; 6 MB for v2, 16 MB for v3) and checks the quality loss |
| `index.html`, `web/` | The in-browser demo; `web/gpt.js` is the model re-implemented in JavaScript |
| `tests/` | JavaScript vs PyTorch parity check, sliding-window test, preset-prompt benchmark |
| `colab_setup.md`, `requirements.txt` | Training on Google Colab with checkpoints saved to Google Drive |
| `legacy/rnn_numpy.py` | The original character-level NumPy RNN |

### Models

| | v2 | v3 (on the website, code default) |
|---|---|---|
| Parameters | 5.87M | 15.77M |
| Layers / heads / width | 6 / 6 / 288 | 8 / 8 / 384 |
| SwiGLU hidden size | 576 | 1,024 |
| Vocabulary | 3,096 (3,000 merges) | 4,192 (4,096 merges), 3.5 characters per token |
| Training data | 6 MB | 36 MB (10.2M tokens) |
| Browser weights (int8) | 6.0 MB | 15.9 MB |

Both use RoPE (so the browser can slide the context window without recomputing),
pre-norm RMSNorm, SwiGLU, tied input/output embeddings, no biases, and a 512-token
context. `web/gpt.js` reads the sizes from `web/model.json`, so either model runs
in the same page.

## Quick start

```bash
git clone https://github.com/KngGoldeneye/mini-gpt
cd mini-gpt
pip install torch numpy
python generate.py "def bubble_sort(arr):"                          # one-shot
python generate.py "The goal of this proposal is" -t 0.6 -p 0.9     # essay, cooler sampling
python generate.py -i                                               # interactive
```

## Rebuild from scratch

```bash
python prepare_data.py --download   # ~1 minute: fetch pinned sources, build data/ (~36 MB)
python train.py                     # saves checkpoints/model.pt + tokenizer.json (use a GPU for v3)
python export_web.py                # updates the web demo
```

The training data is built rather than stored in git. Every source is pinned to
an exact git commit or PyPI release with its SHA-256, and the build is
deterministic: it should print `sha256: train.txt eb017879e2c46860, val.txt
9cef0d5d47f34840`. Sources are cached in `.cache/sources`; `data/manifest.json`
records what went in.

If training is interrupted, `python train.py --resume` (with the same flags)
continues from the last saved checkpoint on the same schedule.

## Paths, devices and Google Colab

Every script reads its folders from a flag or an environment variable, and
defaults to the repository's own folders:

| | flag | environment variable | default |
|---|---|---|---|
| training data | `--data_dir` | `MINI_GPT_DATA_DIR` | `data/` |
| checkpoints, tokenizer, logs | `--out_dir` | `MINI_GPT_OUT_DIR` | `checkpoints/` |
| device | `--device` | `MINI_GPT_DEVICE` | auto: CUDA, then MPS, then CPU |

`train.py` writes `model.pt` (best), `last.pt` (every `--save_every` steps, with
optimizer state), `final.pt`, `tokenizer.json` and `losses.csv` to the output
folder as it goes, each saved atomically. On CUDA it trains in float16 mixed
precision.

To train on a free Colab T4 GPU with everything saved to Google Drive, follow
[`colab_setup.md`](colab_setup.md).

To check the browser engine still matches PyTorch after retraining, from the
checkpoint or straight from the published web export (no checkpoint needed):

```bash
python tests/make_ref.py tests/ref.json              # reference from checkpoints/model.pt
python tests/make_ref.py tests/ref.json --web web    # reference from web/model.json + model.bin
node tests/parity.mjs tests/ref.json
```

To run the web demo locally, serve the folder (opening `index.html` straight from
disk won't load the model files):

```bash
python -m http.server 8000
```

Then open http://localhost:8000.

## Results

### v3 (live)

Trained on a Colab T4 GPU: 6,000 steps at batch size 32 and a 512-token context
from the start (`--short_frac 0`), 300 warmup steps, 1,891 seconds (about 32
minutes), about 98M tokens or 9.6 passes over the 10.2M training tokens.

| | v2 (Colab T4) | v3 (Colab T4) |
|---|---|---|
| Parameters | 5.9M | 15.8M |
| Training text | 6 MB | 36 MB |
| Steps | 2,900 | 6,000 |
| Best validation loss (own tokenizer and validation set) | 3.186 | **2.530** |
| Validation perplexity (own tokenizer and validation set) | 24.2 | **12.6** |
| **Bits per character on the same text** (300K characters of v3 validation text) | 1.616 | **1.010** |
| Browser weights (int8) | 6.0 MB | 15.9 MB |
| Generation speed in Node (one CPU core) | ~65 tokens/s | ~23 tokens/s |

Bits per character is the fair comparison, because the two models use different
tokenizers and validation sets: v3 needs 37% fewer bits to predict the same
text. Part of that gap comes from the data, since v2 never saw the library code
and documentation v3 was trained on. Both numbers were measured on the exact
int8 weights the website serves.

The JavaScript engine matches PyTorch on the live v3 weights to within 1.4e-5
on the logits (`python tests/make_ref.py tests/ref.json --web web && node
tests/parity.mjs tests/ref.json web`).

What improved, from the preset prompts: classes hang together across methods
(`__init__` storing attributes, `super().__init__()`, `__len__`, `__repr__` with
`self.__class__.__name__`), docstrings come with plausible doctests, and prose
stays grammatical over whole paragraphs, refers to real APIs (for example
`django.db.models.Model.get_absolute_url()`) and produces PEP-style headings and
bullet lists. What has not: meaning. Functions still don't compute what their
names and doctests say, and essays drift between topics.

### v2 and v1 (first CPU runs)

v2 on a Colab T4 reached validation perplexity 24.2 (loss 3.186, step 2,900).
The CPU run below was the first v2 training.

Trained for 1,600 steps (13M tokens, about 8 passes over the data) on 4 CPU
cores in about an hour of compute. Validation loss was still falling at the end.

| | v1 | v2 |
|---|---|---|
| Parameters | 2.0M | 5.9M |
| Training text | 0.5 MB | 6.0 MB |
| Context | 256 | 512, sliding in the browser |
| Validation perplexity (own tokenizer) | 40.9 | 26.8 |
| **Bits per character on the v2 validation text** | 2.54 | **1.37** |
| Browser weights | 4.1 MB (float16) | 6.0 MB (int8) |

Bits per character is the fair comparison, because the two models use different
tokenizers. Part of v1's gap comes from it never having seen standard-library
code or the Python docs. Quantising to int8 changes validation perplexity from
27.12 to 27.13, and the top prediction is the same 99.4% of the time. The
JavaScript engine matches PyTorch to within 1e-5 on the logits.

What improved, from the preset prompts: well-formed docstrings with
`:param`/`:return:` and doctests (including correct `Traceback` blocks),
consistent indentation, decorators and `if`/`elif`/`else` and `try`/`except`
shapes; essays with section headings, bullet lists and grammatical multi-sentence
paragraphs. What has not: meaning. Functions don't compute what their names say,
and paragraphs drift off topic. That needs far more data and parameters than a
CPU can train in an hour.

## Data sources

- Code: the CPython 3.14 standard library (PSF), [TheAlgorithms/Python](https://github.com/TheAlgorithms/Python)
  (MIT), and 39 MIT/BSD libraries including Django, SQLAlchemy, SymPy, NetworkX,
  Flask, Click, Jinja2, Werkzeug, pytest, mypy, Sphinx, Pygments, IPython and Twisted
  (each capped at 0.9 MB so none dominates)
- Prose: the CPython documentation (PSF), every PEP (public domain / CC0), and the
  documentation shipped with those libraries

The full list with versions, and every licence text, is in `THIRD_PARTY_NOTICES.md`
(generated with `python prepare_data.py --notices`).
