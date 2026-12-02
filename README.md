# mini-gpt: a small GPT trained from scratch

A small transformer language model in PyTorch, with a hand-written BPE tokenizer,
trained from scratch on Python code and writing about Python, and runnable
entirely in the browser.

The website runs **v3_plus**: the 15.8M-parameter v3 model trained longer on 36 MB
of Python code and documentation on a free Colab T4 GPU, reaching validation loss
2.502 (perplexity 12.2). Training instructions are in [`colab_setup.md`](colab_setup.md).

> **This is the `v4` development branch.** The code defaults here are v4: a
> 35.6M-parameter model (10 layers x 8 heads, d_model 512, 8,192 BPE merges)
> trained on an 85 MB corpus. It has not been trained yet; `web/` on this branch
> still holds the live v3_plus weights. `main` is unchanged and serves the website.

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
| `prepare_data.py` | Downloads 86 pinned, permissively licensed sources and builds `data/train.txt` / `data/val.txt`: ~85 MB, de-duplicated, half code and half prose |
| `bpe.py` | Byte-pair-encoding subword tokenizer, from scratch (v4: 8,192 merges, vocab 8,288) |
| `model.py` | GPT with RoPE, RMSNorm, SwiGLU, tied embeddings, 512-token context |
| `train.py` | AdamW, warmup + cosine LR, gradient clipping, val perplexity, early stopping, `--resume`; bfloat16 mixed precision on Ampere+ GPUs and TPU, float16 on older GPUs such as the T4 |
| `runtime.py` | Shared data/output paths (flags or environment variables) and device auto-detection |
| `generate.py` | Prompt the model from the command line, with temperature / top-k / top-p / repetition penalty |
| `export_web.py` | Quantises the checkpoint to int8 (`web/model.bin`; 6 MB for v2, 16 MB for v3, 36 MB for v4) and checks the quality loss |
| `index.html`, `web/` | The in-browser demo; `web/gpt.js` is the model re-implemented in JavaScript |
| `tests/` | JavaScript vs PyTorch parity check, sliding-window test, preset-prompt benchmark |
| `colab_setup.md`, `requirements.txt` | Training on Google Colab with checkpoints saved to Google Drive |
| `legacy/rnn_numpy.py` | The original character-level NumPy RNN |

### Models

| | v2 | v3 / v3_plus (on the website) | v4 (this branch, code default) |
|---|---|---|---|
| Parameters | 5.87M | 15.77M | 35.63M (31.39M in the blocks) |
| Layers / heads / width | 6 / 6 / 288 | 8 / 8 / 384 | 10 / 8 / 512 |
| SwiGLU hidden size | 576 | 1,024 | 1,360 |
| Vocabulary | 3,096 (3,000 merges) | 4,192 (4,096 merges), 3.5 characters per token | 8,288 (8,192 merges), 3.8 characters per token |
| Training data | 6 MB | 36 MB (10.2M tokens) | 85 MB (22.1M tokens) |
| Browser weights (int8) | 6.0 MB | 15.9 MB | 35.9 MB |
| Speed in Node (one CPU core) | ~65 tokens/s | ~23 tokens/s | ~12 tokens/s |

Both use RoPE (so the browser can slide the context window without recomputing),
pre-norm RMSNorm, SwiGLU, tied input/output embeddings, no biases, and a 512-token
context. `web/gpt.js` reads the sizes from `web/model.json`, so any of them runs
in the same page. (v4's speed was measured with random weights of the right size;
a 768-token context was about 25% slower per token once the window filled, so v4
keeps 512.)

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
python prepare_data.py --download   # ~1-2 minutes: fetch pinned sources, build data/ (~85 MB)
python train.py                     # saves checkpoints/model.pt + tokenizer.json (use a GPU for v4)
python export_web.py                # updates the web demo
```

The training data is built rather than stored in git. Every source is pinned to
an exact git commit or PyPI release with its SHA-256, and the build is
deterministic: it should print `sha256: train.txt c7f35b0413679540, val.txt
6d4c77f0e765839a` followed by `sha256 check: matches the reference build`. Sources are cached in `.cache/sources`; `data/manifest.json`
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
| device | `--device` | `MINI_GPT_DEVICE` | auto: CUDA, then TPU (PyTorch/XLA or native `tpu`), then MPS, then CPU |

`train.py` writes `model.pt` (best), `last.pt` (every `--save_every` steps, with
optimizer state), `final.pt`, `tokenizer.json` and `losses.csv` to the output
folder as it goes, each saved atomically. On CUDA it trains in float16 mixed
precision, and on a TPU in bfloat16.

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

### v3_plus (live)

The v3 architecture and data, trained on a Colab T4 GPU with a lower peak
learning rate for longer: `--lr 6e-4 --iters 9000 --warmup 400`, batch size 32,
512-token context. The best checkpoint (step 8,700, validation loss 2.502,
perplexity 12.2) is the one on the website.

The earlier v3 run used the default `--lr 1e-3` for 6,000 steps (300 warmup steps,
1,891 seconds, about 32 minutes; about 98M tokens, or 9.6 passes over the 10.2M
training tokens).

| | v2 (Colab T4) | v3 (Colab T4) | v3_plus (Colab T4, live) |
|---|---|---|---|
| Parameters | 5.9M | 15.8M | 15.8M |
| Training text | 6 MB | 36 MB | 36 MB |
| Peak learning rate | not recorded | 1e-3 | 6e-4 |
| Planned steps | not recorded | 6,000 | 9,000 |
| Best step | 2,900 | 6,000 | 8,700 |
| Best validation loss (own tokenizer and validation set) | 3.186 | 2.530 | **2.502** |
| Validation perplexity (own tokenizer and validation set) | 24.2 | 12.6 | **12.2** |
| **Bits per character on the same text** (300K characters of v3 validation text) | 1.616 | 1.010 | **0.997** |
| Browser weights (int8) | 6.0 MB | 15.9 MB | 15.9 MB |
| Generation speed in Node (one CPU core) | ~65 tokens/s | ~23 tokens/s | ~23 tokens/s |

Bits per character is the fair comparison across versions, because v2 uses a
different tokenizer and validation set. v3_plus needs 1.3% fewer bits than v3
and 38% fewer than v2 to predict the same text. Most of the gap to v2 comes from
the bigger model and data (v2 never saw the library code and documentation v3
was trained on); the step from v3 to v3_plus comes from the longer,
lower-learning-rate schedule. All three numbers were measured on the exact int8
weights each version served on the website.

The JavaScript engine matches PyTorch on the live v3_plus weights to within
1.6e-5 on the logits (`python tests/make_ref.py tests/ref.json --web web && node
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

v4 (this branch), about 85 MB, 51% code and 49% prose:

- Code (43.7M characters): the CPython 3.14 standard library and a 3 MB sample of
  its test suite (PSF); algorithm collections with docstrings and doctests
  ([TheAlgorithms/Python](https://github.com/TheAlgorithms/Python) and
  [keon/algorithms](https://github.com/keon/algorithms), MIT); 4 MB of tutorial-style
  examples that interleave explanation and code (scikit-learn, Matplotlib and PyTorch
  tutorial galleries, statsmodels and Peter Norvig's pytudes notebooks); and 49
  MIT/BSD/PSF libraries including NumPy, SciPy, pandas, scikit-learn, statsmodels,
  Django, SQLAlchemy, SymPy, Flask, pytest, mypy, Sphinx, Twisted and Textual (each
  capped at 1.2 MB so none dominates)
- Prose (41.6M characters): the CPython documentation (PSF) and developer's guide
  (CC0), every PEP (public domain / CC0), and the user guides and references of
  those libraries plus FastAPI, Typer, SQLModel, pydantic, PyTorch, Astropy, spaCy,
  Django REST framework, Bokeh, Wagtail, Jupyter, conda, pip, setuptools and others
  (release notes and changelogs are left out)

v3 used 42 of the same sources (36 MB).

The full list with versions, and every licence text, is in `THIRD_PARTY_NOTICES.md`
(generated with `python prepare_data.py --notices`).
