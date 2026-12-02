# Training mini-gpt on Google Colab

This trains mini-gpt v4 on a free T4 GPU. (For training on your own RTX 5060 Ti,
see "Training locally on an RTX 5060 Ti" below.) The code lives in `MyDrive/mini-gpt`, the
training data is built on Colab's fast local disk, and every checkpoint is
written to Google Drive as training goes. If the session disconnects, nothing
saved is lost: rebuild the data (about a minute) and resume.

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
!pip install -q -r requirements.txt   # nothing extra: torch and numpy are pre-installed
!nvidia-smi --query-gpu=name,memory.total --format=csv
```

If `git pull` stops because of local changes to `web/model.json` or
`web/model.bin` (left over from an earlier export you already uploaded), discard
them with `!git checkout -- web/` and pull again.

## 3. Build the training data (about 1-2 minutes, every new session)

```python
import os
os.environ["MINI_GPT_DATA_DIR"] = "/content/mini_gpt_data"   # fast local disk, not Drive
!python prepare_data.py --download --sources /content/mini_gpt_sources
```

This downloads 86 pinned sources: the CPython 3.14 standard library, tests and
docs, the PEPs and the CPython developer's guide, two algorithm collections
(TheAlgorithms, keon/algorithms), tutorial notebooks and example galleries
(scikit-learn, Matplotlib, statsmodels, PyTorch tutorials, Norvig's pytudes),
and the code and documentation of MIT/BSD/PSF-licensed libraries such as NumPy,
SciPy, pandas, Django, SQLAlchemy, FastAPI and pytest. PyPI packages are checked
against their SHA-256 and git sources are pinned to exact commits. The build
cleans and de-duplicates everything and writes about 85 MB of text, half code
and half prose:

```
train: 10369 docs, 83,703,074 chars | val: 211 docs, 1,586,879 chars | code 51%, prose 49%
sha256: train.txt c7f35b0413679540, val.txt 6d4c77f0e765839a
sha256 check: matches the reference build
```

The build is deterministic, so you should see the same two hashes, and the last
line confirms it. If they match, the data is exactly what v4 was designed and
tested on, and a later session's rebuild produces identical files (which matters
when resuming). The data is too large to keep in git, which is why it is built
here instead.

`MINI_GPT_DATA_DIR` tells `train.py`, `export_web.py` and the tests where the
data is; `--data_dir /content/mini_gpt_data` does the same per command.

## 4. Train v4

```python
!python train.py --out_dir /content/drive/MyDrive/mini_gpt_v4 \
    --short_frac 0 --batch_size 32 --iters 10000 --warmup 500 --compile
```

v4 is the default architecture: 10 layers, 8 heads (head size 64), d_model 512,
SwiGLU 1360, 8,192 BPE merges (vocabulary 8,288) and a 512-token context, with
RoPE and RMSNorm. That is 35.6M parameters: 31.4M in the transformer blocks plus
the 4.2M-parameter embedding, which is shared with the output layer. The default
peak learning rate is 6e-4, the setting that worked best for v3_plus. The output
folder is separate from `mini_gpt_v3`, so your v3 checkpoints stay as they are.

The first lines of output should say:

```
device: cuda (Tesla T4) + float16 mixed precision
tokenizer: 8192 merges in ...
vocab 8288 | train 22,060,910 tokens (3.80 chars/token) | val 413,198 tokens
model: 35.63M parameters | 10 layers, 8 heads, d_model 512, SwiGLU 1360, context 512, RoPE + RMSNorm
```

Before the first step, the 8,192-merge tokenizer trains on the CPU (3.5 minutes
in testing; Colab's CPU may be slower) and the text is encoded. The tokenizer is
saved to the output folder right away, so `--resume` never trains it again.

What the flags do:
- `--short_frac 0` trains at the full 512-token context from the start. The
  default 256-token warm-up phase only exists to save time on CPU.
- `--batch_size 32 --iters 10000` processes about 164M tokens, roughly
  7.4 passes over the 22.1M training tokens. Early stopping (`--patience 5`, on
  validation loss) ends the run if the model starts to overfit, and `model.pt`
  always holds the best checkpoint.
- `--warmup 500` ramps the learning rate up over the first 500 steps.
- `--compile` uses `torch.compile` for faster GPU steps. Compiling takes a minute
  or two at the start. If it errors on your runtime, drop the flag; training is
  otherwise identical.

Expected time on a T4 is roughly 2-3 hours. That is an estimate scaled from the
v3 run (98M tokens through 15.8M parameters in 32 minutes on a T4), not a
measurement. The step timings in the log tell you the real pace within the
first few hundred steps. A free Colab session can end before that, so expect to
resume at least once (step 5).

GPU memory at batch size 32 should be about 5-6 GB, well within the T4's 15 GB.

Written to `MyDrive/mini_gpt_v4` while it trains:

| File | When | Use |
|---|---|---|
| `model.pt` | whenever validation loss improves | the best model: generation and export use this |
| `last.pt` | every 100 steps (`--save_every`) | weights + optimizer state, for resuming |
| `final.pt` | when training ends | weights at the last step |
| `tokenizer.json` | at the start | the BPE tokenizer |
| `losses.csv` | every evaluation | train/val loss and validation perplexity |

All of them are written to a temporary file first and then renamed, so a
disconnect in the middle of a save can't leave a corrupted checkpoint.

## 5. If the session disconnects

Re-run cells 1, 2 and 3 (cell 3 rebuilds identical data), then resume with the
same flags plus `--resume`:

```python
!python train.py --out_dir /content/drive/MyDrive/mini_gpt_v4 \
    --short_frac 0 --batch_size 32 --iters 10000 --warmup 500 --compile --resume
```

The resume loads `last.pt`, which includes the optimizer state, and the
tokenizer saved in the same folder, so it continues exactly. At most
`--save_every` steps are repeated. Keep `--iters` and `--batch_size` the same so
the learning-rate schedule picks up where it left off.

## 6. Try it and update the web demo

```python
V4 = "/content/drive/MyDrive/mini_gpt_v4"
!python generate.py --out_dir {V4} "def binary_search(arr, target):" -n 200
!python generate.py --out_dir {V4} "def bubble_sort(items):" -t 0.5 -n 200
!python generate.py --out_dir {V4} "The main argument for this change is" -t 0.7 -p 0.9 -n 300
!python export_web.py --out_dir {V4} --web_dir /content/web_v4   # int8 weights, ~36 MB
```

`export_web.py` also reports how much int8 quantisation changes validation
perplexity. `--web_dir` writes the export outside the repository, so the live
v3_plus files in `web/` aren't touched until you decide to publish v4. To
publish, copy `model.json` and `model.bin` into `web/` on the `v4` branch and
merge it into `main`. The browser engine reads the model's size from
`model.json`, so no code changes are needed.

If Node.js is available (`!node --version`), check the browser engine matches
PyTorch for the new weights:

```python
!python tests/make_ref.py /content/ref_v4.json --web /content/web_v4 && node tests/parity.mjs /content/ref_v4.json /content/web_v4
```

## Training locally on an RTX 5060 Ti

The RTX 5060 Ti is a Blackwell GPU (compute capability 12.0, `sm_120`). PyTorch
only supports it in builds made with CUDA 12.8 or newer, so:

1. Install a recent NVIDIA driver (R570 or newer; `nvidia-smi` should report
   CUDA 12.8 or higher).
2. Install a PyTorch build for CUDA 12.8 or newer (PyTorch 2.7 or later). The
   current command for your platform is on https://pytorch.org/get-started/locally/;
   for CUDA 12.8 it is:

   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu128
   ```

   Check that PyTorch sees the card and can run on it:

   ```bash
   python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)); print(torch.ones(1, device='cuda') * 2)"
   ```

   It should print CUDA `12.8` (or newer) and capability `(12, 0)`. An older build
   fails with "no kernel image is available for execution on the device" or
   warns that `sm_120` is not compatible.
3. Build the data and train (the same commands as on Colab, with local folders):

   ```bash
   python prepare_data.py --download
   ```

   ```bash
   python train.py --out_dir checkpoints/v4 --short_frac 0 --batch_size 32 --iters 10000 --warmup 500 --compile
   ```

Notes:
- On Ampere and newer GPUs `train.py` uses **bfloat16** mixed precision
  (`device: cuda (NVIDIA GeForce RTX 5060 Ti) + bfloat16 mixed precision`), which
  needs no gradient scaler. A T4 has no native bfloat16 and uses float16 with
  scaling. `--amp_dtype float16` or `--amp_dtype bfloat16` overrides the choice.
- TF32 matrix multiplies are switched on for CUDA, which also speeds up the parts
  that stay in float32.
- `--compile` works on Blackwell with PyTorch 2.7 or later. On Windows,
  `torch.compile` needs Triton (`pip install triton-windows`); without it, leave
  out `--compile`.
- The 16 GB card runs `--batch_size 32` comfortably. The 8 GB card should fit it
  too (about 5-6 GB), but if you see "CUDA out of memory", use `--batch_size 16
  --iters 20000 --warmup 1000`, which processes the same number of tokens.
- Checkpoints are portable both ways: a run started on Colab can `--resume` on the
  5060 Ti and vice versa. Copy the whole output folder (`last.pt` and
  `tokenizer.json` matter) and rebuild the data with `prepare_data.py`, which
  produces identical files. Moving from a T4's float16 to bfloat16 just drops
  the T4's loss scale.
- The data build and the tokenizer run on the CPU and take about as long as on
  Colab; training itself should be several times faster than on a T4. That is
  an estimate from the GPU's specifications, not a measurement.

## Training on a TPU (v5e-1)

Select **Runtime > Change runtime type > v5e-1 TPU**, then run cells 1-3 as
above (mount Drive, get the code, build the data). The data build is the same on
any runtime.

### TPU 1. Check how this runtime exposes the TPU

```python
import torch
print("torch", torch.__version__)
print("native torch 'tpu' device:", hasattr(torch, "tpu") and torch.tpu.is_available())
try:
    import torch_xla
    print("torch_xla", torch_xla.__version__)
except ImportError:
    print("torch_xla: not installed")
```

`train.py` works with either:
- **Native `tpu` device** (current Colab v5e-1 runtimes): `torch.tpu.is_available()`
  is `True` and nothing needs installing. Training uses
  `torch.autocast("tpu", dtype=torch.bfloat16)` and a standard `optimizer.step()`.
- **PyTorch/XLA**: if `torch_xla` is installed, it is used instead (device `xla`,
  `xm.optimizer_step`, an XLA sync per step).

Only if neither is available, install a matching PyTorch/XLA pair (the `torch` and
`torch_xla` versions must be the same), then **Runtime > Restart session** and
re-run cells 1 and 3:

```python
!pip install -q "torch==2.9.0" "torch_xla[tpu]==2.9.0"
```

### TPU 2. Train or resume v4 on the TPU

```python
import os
os.environ["PJRT_DEVICE"] = "TPU"    # read by PyTorch/XLA; harmless on the native device
os.environ["MINI_GPT_DATA_DIR"] = "/content/mini_gpt_data"
%cd /content/drive/MyDrive/mini-gpt
!python train.py --out_dir /content/drive/MyDrive/mini_gpt_v4 \
    --short_frac 0 --batch_size 32 --iters 10000 --warmup 500 --resume
```

The first line should say `device: tpu (...) + bfloat16 mixed precision` on the
native device, or `device: xla (TPU, via PyTorch/XLA) + bfloat16 mixed precision`
with PyTorch/XLA. With no CUDA GPU present, `--device auto` (the default) picks the
TPU; add `--device tpu` to insist on it (`--device xla` forces PyTorch/XLA). If the
native backend can't run bfloat16 autocast, the log says so and training continues
in float32. For a fresh TPU run, use the same command without
`--resume` (and a new `--out_dir` if you want to keep the old run).

What changes on a TPU:
- Mixed precision is bfloat16, which has float32's range, so there's no gradient
  scaler. On the native device the optimizer step is a plain `optimizer.step()`;
  with PyTorch/XLA it goes through `xm.optimizer_step` and each step's graph is run
  with an XLA sync.
- Resuming the CUDA run is safe: `last.pt` is loaded onto the CPU first, then the
  weights and optimizer state are copied to the TPU. The CUDA run's float16 loss
  scale is ignored. Use the same `--iters` and `--batch_size` as the original run,
  and rebuild the data in cell 3 first (it comes out identical).
- Checkpoints are written from CPU copies, so they load anywhere: you can go back
  to a GPU runtime and `--resume` again.
- `--compile` is ignored on either kind of TPU.
- With PyTorch/XLA, the first few steps and the first evaluation are slow while
  XLA compiles them (a few minutes in total). Either way, watch the timings in the
  log from step 200 or so for the real pace.

## Training v3 or v2 again

The defaults are now v4. For v3 (and v3_plus), pass its sizes and learning rate
explicitly. v3 was trained on the 36 MB v3 corpus, which is the `prepare_data.py`
on the `main` branch before v4 (`git show e98f553:prepare_data.py`).

```python
!python train.py --out_dir /content/drive/MyDrive/mini_gpt_v3 --short_frac 0 \
    --n_layer 8 --n_head 8 --n_embd 384 --mlp_hidden 1024 --merges 4096 \
    --batch_size 32 --iters 9000 --warmup 400 --lr 6e-4
```

For v2:

```python
!python train.py --out_dir /content/drive/MyDrive/tiny_model --short_frac 0 \
    --n_layer 6 --n_head 6 --n_embd 288 --mlp_hidden 576 --merges 3000 --lr 1e-3
```

v2 was trained on a 6 MB subset; that data is still in the repository's history
(commit `a58e57e`, `data/train.txt` and `data/val.txt`).

## Running locally

With no flags or environment variables, everything reads `data/` and writes
`checkpoints/` next to the code, on CUDA, MPS or CPU, whichever is available.
Build the data once with `python prepare_data.py --download` (sources are cached
in `.cache/sources`).
