# mini-gpt: a small GPT trained from scratch

A 5.9M-parameter transformer language model in PyTorch, with a hand-written BPE
tokenizer, trained from scratch on Python code and writing about Python, and
runnable entirely in the browser.

**Try it in your browser:** https://knggoldeneye.github.io/mini-gpt/

The web demo runs the trained model in plain JavaScript, with no server. Type a
prompt and watch it write one token at a time, then click any token to see:
- the next-token probabilities, before and after repetition penalty,
  temperature, top-k and top-p, with labels on the tokens each setting changed
- what each of the 36 attention heads (6 layers x 6 heads) looked at when it
  chose that token
- how your prompt was split into BPE tokens, live as you type
- which tokens have slid out of the 512-token context window on long runs

## What's inside

| File | What it does |
|---|---|
| `prepare_data.py` | Builds `data/train.txt` / `data/val.txt`: ~6 MB, de-duplicated, half code and half prose |
| `bpe.py` | Byte-pair-encoding subword tokenizer, from scratch (3,000 merges, vocab 3,096) |
| `model.py` | GPT with RoPE, RMSNorm, SwiGLU, tied embeddings, 512-token context |
| `train.py` | AdamW, warmup + cosine LR, gradient clipping, val perplexity, early stopping, `--resume`; CUDA float16 mixed precision |
| `runtime.py` | Shared data/output paths (flags or environment variables) and device auto-detection |
| `generate.py` | Prompt the model from the command line, with temperature / top-k / top-p / repetition penalty |
| `export_web.py` | Quantises the checkpoint to int8 (`web/model.bin`, 6 MB) and checks the quality loss |
| `index.html`, `web/` | The in-browser demo; `web/gpt.js` is the model re-implemented in JavaScript |
| `tests/` | JavaScript vs PyTorch parity check, sliding-window test, preset-prompt benchmark |
| `colab_setup.md`, `requirements.txt` | Training on Google Colab with checkpoints saved to Google Drive |
| `legacy/rnn_numpy.py` | The original character-level NumPy RNN |

### Model (v2)

| | |
|---|---|
| Parameters | 5.87M |
| Layers / heads / width | 6 / 6 / 288, SwiGLU hidden size 576 |
| Positions | RoPE (rotary), so the browser can slide the context window without recomputing |
| Normalisation | RMSNorm, pre-norm |
| Embeddings | tied input/output, no biases anywhere |
| Context | 512 tokens (trained at 256 for the first 70% of steps, then 512) |
| Vocabulary | 3,096 BPE tokens, about 3.4 characters per token |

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
git clone --depth 1 https://github.com/TheAlgorithms/Python algos   # MIT licensed
git clone --depth 1 https://github.com/python/peps peps             # public domain
git clone --depth 1 --filter=blob:none --sparse https://github.com/python/cpython
(cd cpython && git sparse-checkout set Doc/tutorial Doc/howto Doc/faq Doc/library Doc/reference)
python prepare_data.py algos peps/peps cpython/Doc    # stdlib code comes from your Python install
python train.py                                       # saves checkpoints/model.pt + tokenizer.json
python export_web.py                                  # updates the web demo
```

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

To check the browser engine still matches PyTorch after retraining:

```bash
python tests/make_ref.py tests/ref.json
node tests/parity.mjs tests/ref.json
```

To run the web demo locally, serve the folder (opening `index.html` straight from
disk won't load the model files):

```bash
python -m http.server 8000
```

Then open http://localhost:8000.

## Results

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
- Code: [TheAlgorithms/Python](https://github.com/TheAlgorithms/Python) (MIT License)
  and the Python standard library (PSF License)
- Prose: the official [Python documentation](https://docs.python.org/3/) (PSF License)
  and [Python Enhancement Proposals](https://github.com/python/peps) (public domain / CC0)

See `THIRD_PARTY_NOTICES.md` for the full license texts.
