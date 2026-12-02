# mini-gpt: a small GPT trained from scratch

A small transformer language model in PyTorch, with a hand-written BPE tokenizer,
trained from scratch and runnable entirely in the browser.

## v5 Chat (this branch)

**v5 Chat (35M Everyday Chatbot)** is a general-purpose conversational model.
Unlike v1-v4, which learned Python code, v5 is trained from scratch on everyday
English and multi-turn dialogue, then fine-tuned to chat:

| | v5 Chat |
|---|---|
| Parameters | 35.6M |
| Layers / heads / width | 10 / 8 / 512 |
| SwiGLU hidden size | 1,360 |
| Context | 1,024 tokens (RoPE, slides in the browser) |
| Vocabulary | 8,288 (8,192 BPE merges); `<\|user\|>`, `<\|assistant\|>`, `<\|endoftext\|>` are single tokens |
| Pre-training text | 110.9 MB, 29.5M tokens: Simple English Wikipedia, Cosmopedia stories and explanations, SODA everyday dialogues |
| Chat fine-tuning | 13,931 conversations (3M tokens), loss on assistant replies only |
| Browser weights (int8) | about 36 MB: `web/model_v5_chat.bin` + `web/model_v5_chat.json` |

Only v5 Chat is exported and published. The page opens in a chat-bubble view
with starter prompts ("Hi! What can we talk about?", "How do rainbows form?",
"Give me 3 fun weekend ideas") and a full-width banner with the model's facts;
the **Token inspector** tab keeps the step-by-step view of how each token is
chosen (next-token odds, attention heads, tokenization).

The whole recipe, with the exact commands, is in [`colab_setup.md`](colab_setup.md):

```bash
python prepare_data.py --download            # pre-training corpus -> data/ (~110 MB, SHA-256 verified)
python prepare_chat_sft.py --download        # chat SFT data -> data_chat/
python train.py --out_dir checkpoints --short_frac 0 --batch_size 16 --iters 10000 \
    --warmup 500 --lr 6e-4 --min_lr 6e-5 --eval_every 250                     # pre-train (GPU)
python train.py --finetune --init_from checkpoints/model.pt --data_dir data_chat \
    --out_dir checkpoints_chat --batch_size 16 --iters 1000 --warmup 50 \
    --lr 2e-4 --min_lr 2e-5 --dropout 0.1 --eval_every 50 --patience 6       # chat SFT
python export_web.py --prefix model_v5_chat --out_dir checkpoints_chat --data_dir data_chat
python tests/make_ref.py tests/ref.json --web web --prefix model_v5_chat
node tests/parity.mjs tests/ref.json web model_v5_chat
python generate.py --chat --out_dir checkpoints_chat          # chat in the terminal
```

Both datasets are deterministic: every source file is pinned to a Hugging Face
dataset commit and checked against its SHA-256, and the scripts verify their
outputs (`train.txt 1323c6fbae5a5e5a`, `val.txt cd12530c9baa0cdc` for
pre-training; `train.txt f219a19a017f50fd`, `val.txt 2fd0ab6b7e006093` for chat).
Licences: CC-BY-SA 3.0 / GFDL (Wikipedia), CC-BY-SA 3.0 (Dolly), CC-BY-4.0
(SODA), Apache-2.0 (Cosmopedia, OpenAssistant, everyday conversations), plus
36 hand-written conversations; attribution is in
[`THIRD_PARTY_NOTICES_V5.md`](THIRD_PARTY_NOTICES_V5.md).

Chat format, as fed to the model (one stream; the whole conversation stays in
the 1,024-token window until it slides):

```
<|user|>
How do rainbows form?
<|assistant|>
A rainbow forms when sunlight shines through raindrops. ...
<|user|>
Why is it curved?
<|assistant|>
...
<|endoftext|>
```

The JavaScript engine matches PyTorch on the full 35.6M v5 architecture to within
1.0e-5 on the logits (tested on a 900-token prompt), including the tokenizer's
Unicode folding (curly quotes, dashes and accents become ASCII) and the chat
markers. In Node it generates about 10 tokens per second on one CPU core.

---

The sections below describe the earlier Python-code models (v1-v3). On this
branch the v3 data builder lives in `legacy/prepare_data_v3.py`.

## What's inside

| File | What it does |
|---|---|
| `prepare_data.py` | v5: downloads 3 pinned, permissively licensed datasets and builds `data/train.txt` / `data/val.txt` (~110 MB of everyday English, no code) |
| `prepare_chat_sft.py` | v5: builds the multi-turn chat fine-tuning data `data_chat/train.txt` / `val.txt` |
| `legacy/prepare_data_v3.py` | v3: the 36 MB Python code + prose corpus |
| `bpe.py` | Byte-pair-encoding subword tokenizer, from scratch (v5: 8,192 merges, vocab 8,288, chat markers as single tokens) |
| `model.py` | GPT with RoPE, RMSNorm, SwiGLU, tied embeddings (v5: 1,024-token context) |
| `train.py` | AdamW, warmup + cosine LR, gradient clipping, val perplexity, early stopping, `--resume`, `--finetune` (chat SFT with the loss on replies only); float16 mixed precision on CUDA, bfloat16 on TPU |
| `runtime.py` | Shared data/output paths (flags or environment variables) and device auto-detection |
| `generate.py` | Prompt the model from the command line (`--chat` for multi-turn chat), with temperature / top-k / top-p / repetition penalty |
| `export_web.py` | Quantises the checkpoint to int8 and checks the quality loss; `--prefix model_v5_chat` writes `web/model_v5_chat.json` + `.bin` |
| `index.html`, `web/` | The in-browser demo (chat view + token inspector); `web/gpt.js` is the model re-implemented in JavaScript |
| `tests/` | JavaScript vs PyTorch parity check, sliding-window test, preset-prompt benchmark |
| `colab_setup.md`, `requirements.txt` | Training on Google Colab with checkpoints saved to Google Drive |
| `legacy/rnn_numpy.py` | The original character-level NumPy RNN |

### Models

| | v2 | v3 / v3_plus (on the website, code default) |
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

## Rebuild v3 from scratch

```bash
python legacy/prepare_data_v3.py --download   # ~1 minute: fetch pinned sources, build data/ (~36 MB)
python train.py --n_layer 8 --n_head 8 --n_embd 384 --mlp_hidden 1024 --merges 4096 --block_size 512
python export_web.py                          # web/model.json + model.bin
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

- Code: the CPython 3.14 standard library (PSF), [TheAlgorithms/Python](https://github.com/TheAlgorithms/Python)
  (MIT), and 39 MIT/BSD libraries including Django, SQLAlchemy, SymPy, NetworkX,
  Flask, Click, Jinja2, Werkzeug, pytest, mypy, Sphinx, Pygments, IPython and Twisted
  (each capped at 0.9 MB so none dominates)
- Prose: the CPython documentation (PSF), every PEP (public domain / CC0), and the
  documentation shipped with those libraries

The full list with versions, and every licence text, is in `THIRD_PARTY_NOTICES.md`
(generated with `python prepare_data.py --notices`).
