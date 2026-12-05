# mini-gpt: a small GPT trained from scratch

A small transformer language model in PyTorch, with a hand-written BPE tokenizer,
trained from scratch on Python code and writing about Python, and runnable
entirely in the browser.

The website runs **v3_plus**: the 15.8M-parameter v3 model trained longer on 36 MB
of Python code and documentation on a free Colab T4 GPU, reaching validation loss
2.502 (perplexity 12.2). Training instructions are in [`colab_setup.md`](colab_setup.md).

**Try it in your browser:** https://knggoldeneye.github.io/mini-gpt/

**v3 Pro** is live too: v3_plus after supervised fine-tuning (SFT) on about 5,500
Python question/answer pairs, so it answers "How do I...?" and "Write a Python
function to..." questions and stops when it's done. Its best checkpoint (step
1,500) reaches validation loss **1.432** (perplexity **4.19**) on held-out Q&A
pairs. `prepare_sft.py` builds the data and `train.py --finetune` trains it (see
[Fine-tuning: v3 Pro](#fine-tuning-v3-pro)).

The web demo runs the trained models in plain JavaScript, with no server. A
full-page model selector at the top switches models without reloading; v3 Plus is
the default:

| Selector entry | Files | Status |
|---|---|---|
| v3 Plus — 15.8M Base | `web/model.*` | live (default), val loss 2.502, perplexity 12.2 |
| v3 Pro — 15.8M Python Q&A | `web/model_v3_pro.*` | live, val loss 1.432, perplexity 4.19 |
| v3 Pro Max — 15.8M Enhanced Q&A | `web/model_v3_pro_max.*` | coming soon (v3 Pro + miniGPT Studio data via `prepare_sft.py --extra_dir`) |
| v3 Extra — 15.8M Base | `web/model_v3_extra.*` | added, trained by LemHand; step 3,800, validation loss 1.82 on the author's held-out text (not yet browser-tested) |
| v4 Pro — 41.7M Base | `web/model_v4_pro.*` | added, trained by LemHand; step 8,675, validation loss 1.44 on the author's held-out text (not yet browser-tested) |
| v4 — 35.6M Python Logic | `web/model_v4.*` | live, step 9,900 (best checkpoint), validation loss 2.532 (perplexity 12.58) on held-out pre-training text |
| v5 Chat — 35.6M Everyday Chatbot | `web/model_v5_chat.*` | live, step 1,000 (best checkpoint), chat validation loss 2.824 (perplexity 16.84) on assistant replies |
| v5 Chat Pro — 35.6M Search Chatbot | `web/model_v5_chat_pro.*`, `web/search_index.json` | live, v5 Chat fine-tuned on chat and search data, step 800, validation loss 2.152 (perplexity 8.60) on assistant replies; 23/40 on the test prompts vs 12/40 for v5 Chat |
| v3, v2, v1 | `web/model_v3.*`, `web/model_v2.*`, `web/model_v1.*` | earlier models |

A model is listed as "coming soon" until its `.json` and `.bin` are uploaded to
`web/`; then it becomes selectable with no code change. The description, model card
(architecture, parameters, vocabulary, training data and steps, validation loss,
download size), preset prompts, sampling defaults, prompt format and attention grid
all follow the selected model. Chat models (v5 Chat) open in a multi-turn chat-bubble
view with starter prompts, formatted as `<|user|>\n...\n<|assistant|>\n...` and
ending each reply at `<|endoftext|>` or the next `<|user|>`; the token inspector is
a second tab. Type a prompt and watch it write one token at a time, then click any token to see:
- the next-token probabilities, before and after repetition penalty,
  temperature, top-k and top-p, with labels on the tokens each setting changed
- what each attention head (8 layers x 8 heads for v3) looked at when it
  chose that token
- how your prompt was split into BPE tokens, live as you type
- which tokens have slid out of the 512-token context window on long runs

## What's inside

| File | What it does |
|---|---|
| `prepare_data.py` | Downloads 42 pinned, permissively licensed sources and builds `data/train.txt` / `data/val.txt`: ~36 MB, de-duplicated, half code and half prose |
| `prepare_sft.py` | Builds the v3 Pro fine-tuning data (`data_sft/`): ~5,500 `### Question:` / `### Answer:` pairs generated from the CPython docs, FAQ, docstrings and TheAlgorithms; `--extra_dir` converts and mixes in custom (e.g. miniGPT Studio) Q&A datasets |
| `bpe.py` | Byte-pair-encoding subword tokenizer, from scratch (4,096 merges, vocab 4,192) |
| `model.py` | GPT with RoPE, RMSNorm, SwiGLU, tied embeddings, 512-token context |
| `train.py` | AdamW, warmup + cosine LR, gradient clipping, val perplexity, early stopping, `--resume`, `--finetune` (SFT from a checkpoint); float16 mixed precision on CUDA, bfloat16 on TPU |
| `custom_data.py` | Loads custom `--data_dir` folders (e.g. [miniGPT Studio](https://github.com/KngGoldeneye/mini-trainer) exports): UTF-8 reading, val hold-out, `manifest.json` checks, tokenizer reuse |
| `runtime.py` | Shared data/output paths (flags or environment variables) and device auto-detection |
| `generate.py` | Prompt the model from the command line, with temperature / top-k / top-p / repetition penalty, Q&A format and `--stop` strings |
| `export_web.py` | Quantises the checkpoint to int8 (`web/<prefix>.bin`; 6 MB for v2, 16 MB for v3) and checks the quality loss |
| `index.html`, `web/` | The in-browser demo; `web/gpt.js` is the model re-implemented in JavaScript, `web/models.js` the model registry behind the selector |
| `prepare_tool_sft.py` | Builds tool-use training data: chat turns where the model writes `[[tool: ...]]`, the page works it out and writes `[[result: ...]]` back. `--chat_dir` mixes in plain chat so the model also learns when not to call a tool |
| `tests/` | JavaScript vs PyTorch parity check (`parity_all.sh` runs it on every `web/model*` export), sliding-window test, preset-prompt benchmark, tool tests (`node tests/tools_test.mjs`, `node tests/tool_data_check.mjs FILE...`), tool-use eval (`tests/tool_eval.json`) |
| `colab_setup.md`, `requirements.txt` | Training on Google Colab with checkpoints saved to Google Drive |
| `legacy/rnn_numpy.py` | The original character-level NumPy RNN |

### Models

| | v2 (`web/model_v2.*`) | v3 / v3_plus (`web/model.*`, code default) | v3 Pro (`web/model_v3_pro.*`) |
|---|---|---|---|
| Parameters | 5.87M | 15.77M | 15.77M |
| Layers / heads / width | 6 / 6 / 288 | 8 / 8 / 384 | 8 / 8 / 384 |
| SwiGLU hidden size | 576 | 1,024 | 1,024 |
| Vocabulary | 3,096 (3,000 merges) | 4,192 (4,096 merges), 3.5 characters per token | 4,193 (v3's + `<\|endoftext\|>`) |
| Training data | 6 MB | 36 MB (10.2M tokens) | v3_plus + 3.7 MB of Q&A pairs |
| Browser weights (int8) | 6.0 MB | 15.9 MB | 15.9 MB |

All use RoPE (so the browser can slide the context window without recomputing),
pre-norm RMSNorm, SwiGLU, tied input/output embeddings, no biases, and a 512-token
context. `web/gpt.js` reads the sizes from each model's JSON, so every model runs
in the same page; `web/models.js` adds names, training notes, presets and the
prompt format.

## Quick start

```bash
git clone https://github.com/KngGoldeneye/mini-gpt
cd mini-gpt
pip install torch numpy
python generate.py "def bubble_sort(arr):"                          # one-shot
python generate.py "The goal of this proposal is" -t 0.6 -p 0.9     # essay, cooler sampling
python generate.py -i                                               # interactive
```


### Tools

The chat page works out some questions itself, with no model involved: arithmetic
(`what is 12 * 7`), unit conversions (`3 miles in km`, `100 degrees Fahrenheit in
Celsius`), number bases (`ff hex to decimal`) and the time or date. The **Use tools**
option in the chat settings turns this on or off. The answers come from `web/tools.js`,
so they are exact.

We also tried having the model write its own tool calls (`[[tool: 12 + 7]]`, with the
page feeding back the result). A 35.6M-parameter chat model, fine-tuned on generated tool
examples, got 10 of 15 calls right and its ordinary replies were poor, so that approach
is not shipped. The code remains in `web/app.js` and `web/tools.js` but is off for every model.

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

## Fine-tuning: v3 Pro

```bash
python prepare_sft.py --download          # seconds: data_sft/train.txt + val.txt
python train.py --finetune /path/to/v3_plus/model.pt --data_dir data_sft --out_dir checkpoints_pro
python generate.py --out_dir checkpoints_pro "How do I reverse a list in Python?"
python export_web.py --out_dir checkpoints_pro --data_dir data_sft --prefix model_v3_pro
```

Every example is `### Question:\n...\n\n### Answer:\n...\n<|endoftext|>`. The
pairs are generated mechanically, with no language model involved, from the same
pinned sources as the pre-training data: the official Python FAQ (its "How do
I...?" headings are the questions), every documented function, method and class in
the library reference ("How do I get the greatest common divisor of the specified
integers in Python?" from `math.gcd`'s first sentence, or "What does `x()` do?"),
public stdlib docstrings the reference doesn't cover, tutorial and HOWTO sections, and
self-contained TheAlgorithms functions with doctests ("Write a Python function to
..." with the code as the answer). The build is deterministic and prints the files'
SHA-256 digests.

`--finetune` loads the weights and tokenizer, adds `<|endoftext|>` as one special
token (a new embedding row initialised to the mean embedding), keeps the
checkpoint's architecture, resets the step counter and optimizer, and defaults to a
gentle schedule: `--lr 1e-4 --min_lr 1e-5 --iters 1500 --warmup 100 --dropout 0.1`
at full context. `generate.py` switches to Q&A format when the tokenizer has
`<|endoftext|>`: it wraps the prompt, prints only the answer, and stops at
`<|endoftext|>` or `### Question:` (`--format raw` and `--stop TEXT` override). The
web page does the same, with a toggle for raw prompts. Colab steps:
[`colab_setup.md`, section 7](colab_setup.md#7-v3-pro-fine-tune-v3-plus-into-a-python-qa-assistant).

### Mixing in your own Q&A data (`--extra_dir`)

`--extra_dir` takes a folder (or one file) of your own examples, such as a dataset
exported from [miniGPT Studio](https://github.com/KngGoldeneye/mini-trainer), converts
it to the same `### Question:` / `### Answer:` / `<|endoftext|>` format and mixes it
with the built-in pairs:

```bash
python prepare_sft.py --extra_dir ~/Downloads/my_studio_dataset
python train.py --finetune /path/to/v3_plus/model.pt --data_dir data_sft --out_dir checkpoints_pro_max
python export_web.py --out_dir checkpoints_pro_max --data_dir data_sft --prefix model_v3_pro_max
```

It reads every `.txt` / `.md` file (Alpaca `### Instruction:` / optional `### Input:` /
`### Response:` blocks, `User:` / `Assistant:` turns, `<|user|>` / `<|assistant|>`
chat markers, or blocks already in `### Question:` / `### Answer:` form) and every
`.json` / `.jsonl` file (records with `instruction`/`input`/`output`,
`prompt`/`response`, `question`/`answer`, or `messages` / `conversations` lists).
Each user turn with its reply becomes one example. Pairs with no sign of Python
(greetings, trivia and other filler) are dropped unless you pass `--extra_all`, and
questions that duplicate a built-in one are skipped. The built-in pairs are the same
with or without it, and the extras come on top: the built-in set alone gives
5,529 train / 238 val examples from the pinned sources, so with `--extra_dir`
`train.py` reports `examples: train` above that. Feeding a Studio export to `train.py --finetune --data_dir` directly
counts 0 examples, because its text has no `<|endoftext|>` markers: convert it with
`--extra_dir` first.

## Custom datasets (miniGPT Studio)

Any folder with a `train.txt` works as `--data_dir`, including the dataset bundles
that [miniGPT Studio](https://github.com/KngGoldeneye/mini-trainer) (mini-trainer)
builds and zips for Colab:

```
python train.py --data_dir path/to/my_dataset --out_dir runs/my_run
python generate.py --out_dir runs/my_run
```

- `train.txt` is required and `val.txt` is recommended. Without `val.txt`, the last
  5% of the documents in `train.txt` are held out. Documents are separated by two
  blank lines. Files are read as UTF-8, and a BOM or Windows line endings are fine.
- **Tokenizer reuse.** `--tokenizer path/to/tokenizer.json` (or a folder that holds
  one) reuses that tokenizer instead of training a new one. So does a `tokenizer.json`
  placed in the dataset folder. `--new_tokenizer` trains a new one anyway.
- **Chat markers.** `<|user|>`, `<|assistant|>` and `<|endoftext|>` in the text each
  become a single token. They are added to a new or reused tokenizer, and to a
  `--finetune` base model, whose new embedding rows start at the mean embedding.
  A conversation looks like `<|user|>\nquestion\n<|assistant|>\nanswer\n<|endoftext|>`.
  `generate.py` uses chat format when the tokenizer has `<|user|>`, and so does the
  exported web model.
- `manifest.json`, if present, is summarised and its SHA-256 sums are checked.
- `--grad_accum N` accumulates N micro-batches per step. Creating `<out_dir>/.stop`
  pauses cleanly, the way Studio's Pause button does: it saves `last.pt` and
  `final.pt`, and `--resume` continues from there.
- Too-small datasets fail with a clear message instead of a crash.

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
python tests/make_ref.py /tmp/ref_v2.json --web web --prefix model_v2   # any other export
node tests/parity.mjs /tmp/ref_v2.json web model_v2
tests/parity_all.sh                                  # every web/model*.json export, v1 included
```

Current results: v3 Plus 1.6e-5, v3 Pro 1.2e-5, v3 1.4e-5, v2 1.1e-5 and v1
8.6e-6 worst |logit| difference (tolerance 1e-3). `web/gpt.js` also reads v5-style
exports (chat markers built from reserved merges, Unicode folded to ASCII): a small
model exported that way matched PyTorch to 2.4e-7, with identical token ids.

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

### v3 Pro (live)

v3_plus fine-tuned on the `prepare_sft.py` Q&A pairs with `train.py --finetune`
(learning rate 1e-4, 100 warmup steps, cosine decay, dropout 0.1, batch 16 x 512
tokens). The best checkpoint is **step 1,500, validation loss 1.432 (perplexity
4.19)** on held-out Q&A pairs, measured on the int8 weights the website serves
(`web/model_v3_pro.*`). That perplexity is on answers in a fixed template, so it is
not comparable with v3_plus's 12.2 on raw pre-training text. The model learned the
shape of an answer (restate the API, explain it, show code, stop at
`<|endoftext|>`), not new knowledge: it often names the right module but the wrong
function, so check its answers.

### v4 Python Logic (live)

The same 35.6M architecture as v5 Chat, pre-trained on 85 MB of Python code and
prose (22.1M tokens; 51% code, 49% prose, from the CPython library and tests,
TheAlgorithms, NumPy, SciPy, pandas, scikit-learn and others). It resumed from step
3,000 and trained on a Colab T4 with a 512-token context and peak learning rate
6e-4 with cosine decay. The best checkpoint is **step 9,900**, validation loss
**2.532 (perplexity 12.58)** on held-out pre-training text.

The int8 export check on 16K validation tokens gives loss 2.4839 in float32 and
2.4838 after quantising, with the same top prediction 99.4% of the time. The
JavaScript engine matches PyTorch to 6.7e-6 on the logits. The validation sets
differ between runs, so compare these numbers with v3 and v5 Chat only as a rough
guide.

It learns the shape of Python well and uses library APIs more convincingly than
v3, but it is still a pattern-matcher: code can look right and still compute the
wrong thing.

### v5 Chat Pro (live)

v5 Chat fine-tuned again, from its step-1,000 checkpoint, on 18,502 chat
conversations and 3,736 search examples. Each search example is a question with three
numbered passages (the answer's article and two random ones) and an answer that is the
article's first sentence. `prepare_chat_sft.py`, `prepare_search_index.py` and
`prepare_search_sft.py` build the data, and `train.py --loss_on assistant` learns only
the replies. Trained on a Colab T4: best checkpoint step 800, validation loss 2.152
(perplexity 8.60) on assistant replies. The validation set differs from v5 Chat's,
so the two losses aren't comparable.

On the 40 prompts in `tests/chat_eval.json`, scored by the presence of an expected word
(`tests/chat_eval.py`), v5 Chat Pro gets 23/40 and v5 Chat gets 12/40: facts from memory
4/15 vs 2/15, chat 10/10 vs 7/10, and search with the gold passage given 9/15 vs 3/15.
The browser engine matches PyTorch to 1.4e-5 on the logits.

The page searches `web/search_index.json.gz` with BM25 when Search is on. The index holds
120,333 Simple English Wikipedia articles, each with its opening sentences (about 380
characters): every article except stubs under 500 characters, "List of" pages and
disambiguation pages. The text is CC BY-SA 3.0, from `wikimedia/wikipedia`
20231101.simple. The first sentence and the title count double in the ranking. The page
also works out simple arithmetic itself.

### v5 Chat (live)

A 35.6M-parameter model (10 layers, 8 heads, d_model 512, 1,024-token context)
pre-trained from scratch on 110.9 MB of general English (Simple English Wikipedia,
Cosmopedia and SODA dialogues), then fine-tuned on 13,931 chat conversations
(OpenAssistant 2, Dolly, everyday conversations and hand-written examples) with the
loss counted on assistant replies only. The best checkpoint is **step 1,000**
(learning rate 1e-4, constant, early stopping after five evaluations without
improvement). Validation loss on assistant replies is **2.824 (perplexity 16.84)**.

The browser weights are int8. The export check on up to 32 windows of raw
validation text gives perplexity 21.13 in float32 and 21.11 after quantising,
with the same top prediction 99.2% of the time. That perplexity is on raw text
windows, so it is not comparable with the 16.84 above, which is on assistant
replies only. The JavaScript engine matches PyTorch to 1.3e-5 on the logits.

It is a small model: it sounds like a friendly chat reply but often gets facts
wrong (it has said the capital of Australia is Sydney), writes poor code and drifts
off topic in long answers. Double-check anything important. A larger, cleaner chat
dataset and a decaying learning rate are the next steps.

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

## License

The code in this repository is released under the MIT License (see [`LICENSE`](LICENSE)). The trained model weights and third-party data are covered by the notices in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
