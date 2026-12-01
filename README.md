# mini-gpt: a small GPT trained from scratch

A small causal transformer language model in PyTorch, with a hand-written BPE
tokenizer, trained on clean Python code and essay prose. Runs on CPU.

| File | What it does |
|---|---|
| `prepare_data.py` | Builds `data/train.txt` / `data/val.txt` (~500 KB: half code, half prose) |
| `bpe.py` | Byte-pair-encoding subword tokenizer, from scratch (1,000 merges, vocab 1,096) |
| `model.py` | GPT: token + position embeddings, causal multi-head attention, GELU MLPs, pre-LayerNorm |
| `train.py` | AdamW + warmup/cosine LR, train/val loss tracking, early stopping, best-checkpoint saving |
| `generate.py` | Prompt the model: one-shot or interactive, with temperature / top-k controls |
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

`checkpoints/losses.csv` holds the train/validation loss curve.

## Data sources
- Code: [TheAlgorithms/Python](https://github.com/TheAlgorithms/Python) (MIT License)
- Prose: [Python Enhancement Proposals](https://github.com/python/peps) (public domain / CC0)

See `THIRD_PARTY_NOTICES.md` for the full license text.
