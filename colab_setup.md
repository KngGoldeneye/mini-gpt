# Training mini-gpt on Google Colab

This trains on a free T4 GPU, with code in `MyDrive/mini-gpt` and every
checkpoint written to `MyDrive/tiny_model` as training goes. If the Colab
session disconnects, nothing saved is lost: run the resume cell and training
continues where it stopped.

Before you start: **Runtime > Change runtime type > T4 GPU**.

Paste each block below into its own notebook cell.

## 1. Mount Google Drive

```python
from google.colab import drive
drive.mount("/content/drive")
```

## 2. Get the code into Drive (first time) or update it (later)

```python
import os
os.makedirs("/content/drive/MyDrive", exist_ok=True)
if not os.path.exists("/content/drive/MyDrive/mini-gpt"):
    !git clone https://github.com/KngGoldeneye/mini-gpt /content/drive/MyDrive/mini-gpt
%cd /content/drive/MyDrive/mini-gpt
!git pull
```

The training data (`data/train.txt`, `data/val.txt`, about 6 MB) is in the
repository, so there is nothing else to download.

## 3. Install requirements and point the scripts at Drive

```python
!pip install -q -r requirements.txt   # nothing extra: torch and numpy are pre-installed
import os
os.environ["MINI_GPT_OUT_DIR"] = "/content/drive/MyDrive/tiny_model"
!nvidia-smi --query-gpu=name,memory.total --format=csv
```

`MINI_GPT_OUT_DIR` is read by `train.py`, `generate.py` and `export_web.py`.
You can pass `--out_dir /content/drive/MyDrive/tiny_model` to any of them
instead.

## 4. Train

```python
!python train.py --short_frac 0
```

The first lines of output should say `device: cuda (Tesla T4) + float16 mixed precision`.
The device is picked automatically (CUDA, then Apple MPS, then CPU), and float16
mixed precision turns on for CUDA.

`--short_frac 0` trains at the full 512-token context from the start. The default
spends the first 70% of steps at 256 tokens, which only exists to save time on CPU.

Written to `MyDrive/tiny_model` while it trains:

| File | When | Use |
|---|---|---|
| `model.pt` | whenever validation loss improves | the best model: generation and export use this |
| `last.pt` | every 100 steps (`--save_every`) | weights + optimizer state, for resuming |
| `final.pt` | when training ends | weights at the last step |
| `tokenizer.json` | at the start | the BPE tokenizer |
| `losses.csv` | every evaluation | train/val loss and validation perplexity |

All of them are written to a temporary file first and then renamed, so a
disconnect in the middle of a save can't leave a corrupted checkpoint.

### Going bigger on the GPU

The T4 has far more headroom than the CPU the default settings were tuned for.
For example, double the batch and train longer:

```python
!python train.py --short_frac 0 --batch_size 32 --iters 3000
```

Early stopping (`--patience 5`, measured on validation loss) still guards
against overfitting the 6 MB of data, and `model.pt` always holds the best
checkpoint. To retrain from scratch into the same folder, delete it first, or
use a new `--out_dir`.

## 5. If the session disconnects

Re-run cells 1 and 3, then:

```python
%cd /content/drive/MyDrive/mini-gpt
!python train.py --short_frac 0 --resume
```

Use the same flags as the original run (especially `--iters` and
`--batch_size`), so the learning-rate schedule picks up where it left off. The
resume loads `last.pt`, which includes the optimizer state, so it continues
exactly. At most `--save_every` steps are repeated.

## 6. Try it and update the web demo

```python
!python generate.py "def binary_search(arr, target):" -n 200
!python generate.py "The main argument for this change is" -t 0.7 -p 0.9 -n 200
!python export_web.py        # writes web/model.json + web/model.bin from the best checkpoint
```

`export_web.py` writes into the repository copy in Drive. To put the new model
on the website, download `web/model.json` and `web/model.bin` (or commit and push
them from Colab). If Node.js is available (`!node --version`), check the browser
engine still matches PyTorch:

```python
!python tests/make_ref.py tests/ref.json && node tests/parity.mjs tests/ref.json
```

## Running locally

Nothing changes: with no flags or environment variables, everything reads
`data/` and writes `checkpoints/` next to the code, on CUDA, MPS or CPU,
whichever is available.
