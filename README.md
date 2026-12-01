# mini-gpt: a small GPT trained from scratch

A small causal transformer language model in PyTorch, with a hand-written BPE
tokenizer, trained on clean Python code and essay prose. Runs on CPU.

**Try it in your browser:** https://knggoldeneye.github.io/mini-gpt/

The web demo runs the trained model in plain JavaScript, with no server. Type a
prompt and watch it write one token at a time, then click any token to see:
- the next-token probabilities, before and after temperature and top-k
- what each of the 16 attention heads looked at when it chose that token
- how your prompt was split into BPE tokens, live as you type

| File | What it does |
|---|---|
| `prepare_data.py` | Builds `data/train.txt` / `data/val.txt` (~500 KB: half code, half prose) |
| `bpe.py` | Byte-pair-encoding subword tokenizer, from scratch (1,000 merges, vocab 1,096) |
| `model.py` | GPT: token + position embeddings, causal multi-head attention, GELU MLPs, pre-LayerNorm |
| `train.py` | AdamW + warmup/cosine LR, train/val loss tracking, early stopping, best-checkpoint saving |
| `generate.py` | Prompt the model: one-shot or interactive, with temperature / top-k controls |
| `export_web.py` | Exports the checkpoint to `web/model.json` + `web/model.bin` (float16) for the web demo |
| `index.html`, `web/` | The in-browser demo; `web/gpt.js` is the model re-implemented in JavaScript |
| `legacy/rnn_numpy.py` | The original character-level NumPy RNN |

## Quick start

```bash
git clone https://github.com/KngGoldeneye/mini-gpt
cd mini-gpt
pip install torch
python generate.py "def bubble_sort(arr):"                       # one-shot
python generate.py "The goal of this proposal is" -t 0.6 -k 20   # essay, cooler sampling
python generate.py -i                                            # interactive
```

## Rebuild from scratch

```bash
git clone --depth 1 https://github.com/TheAlgorithms/Python algos   # MIT licensed
git clone --depth 1 https://github.com/python/peps peps             # public domain
python prepare_data.py algos peps/peps
python train.py              # ~2M params; saves checkpoints/model.pt + tokenizer.json
```

`checkpoints/losses.csv` holds the train/validation loss curve. After retraining,
run `python export_web.py` to update the web demo.

To run the web demo locally, serve the folder (opening `index.html` straight from
disk won't load the model files):

```bash
python -m http.server 8000
```

Then open http://localhost:8000.

## Results

2.04M parameters, trained on 4 CPU cores for about 20 minutes. Validation loss
bottomed out at step 700 (3.71, perplexity 41, down from 7.0 for random
guessing). After that, training loss kept falling but validation loss rose, which
is overfitting, so early stopping kept the step-700 checkpoint.

The model has learned the *shape* of Python (indentation, `def`, docstrings,
doctests, `return`) and of English sentences and paragraphs, but not their
meaning. With about 170K training tokens, that is what to expect. More data is
the biggest lever for doing better.

## Data sources
- Code: [TheAlgorithms/Python](https://github.com/TheAlgorithms/Python) (MIT License)
- Prose: [Python Enhancement Proposals](https://github.com/python/peps) (public domain / CC0)

See `THIRD_PARTY_NOTICES.md` for the full license text.
