# Training mini-gpt on Google Colab

This trains on a free T4 GPU. The code lives in `MyDrive/mini-gpt`, the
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

## 3. Build the training data (about 1 minute, every new session)

```python
import os
os.environ["MINI_GPT_DATA_DIR"] = "/content/mini_gpt_data"   # fast local disk, not Drive
!python prepare_data.py --download --sources /content/mini_gpt_sources
```

This downloads 42 pinned sources (the CPython 3.14 standard library and docs, the
PEPs, TheAlgorithms, and 39 MIT/BSD libraries such as Django, SQLAlchemy, SymPy,
Flask and pytest), checks every package's SHA-256, cleans and de-duplicates them,
and writes about 36 MB of text, half code and half prose:

```
train: 3969 docs, 35,884,261 chars | val: 80 docs, 808,094 chars | code 50%, prose 50%
sha256: train.txt eb017879e2c46860, val.txt 9cef0d5d47f34840
```

The build is deterministic, so you should see the same two hashes. If you do,
the data is exactly what the model was designed and tested on, and a later
session's rebuild produces identical files (which matters when resuming). The
data is too large to keep in git, which is why it is built here instead.

`MINI_GPT_DATA_DIR` tells `train.py`, `export_web.py` and the tests where the
data is; `--data_dir /content/mini_gpt_data` does the same per command.

## 4. Train v3

```python
!python train.py --out_dir /content/drive/MyDrive/mini_gpt_v3 \
    --short_frac 0 --batch_size 32 --iters 6000 --warmup 300 --compile
```

v3 is the default architecture: 8 layers, 8 heads, d_model 384, SwiGLU 1024,
4,096 BPE merges (vocabulary 4,192) and a 512-token context, about 15.8M
parameters. The output folder is separate from v2's `MyDrive/tiny_model`, so your
v2 checkpoints stay as they are.

The first lines of output should say:

```
device: cuda (Tesla T4) + float16 mixed precision
tokenizer: 4096 merges in ...
vocab 4192 | train 10,216,531 tokens (3.51 chars/token) | val 234,255 tokens
model: 15.77M parameters | 8 layers, 8 heads, d_model 384, SwiGLU 1024, context 512, RoPE + RMSNorm
```

What the flags do:
- `--short_frac 0` trains at the full 512-token context from the start. The
  default 256-token warm-up phase only exists to save time on CPU.
- `--batch_size 32 --iters 6000` processes about 98M tokens, roughly 9.6 passes
  over the 10.2M training tokens. Early stopping (`--patience 5`, on validation
  loss) ends the run if the model starts to overfit, and `model.pt` always holds
  the best checkpoint.
- `--warmup 300` ramps the learning rate up over the first 300 steps.
- `--compile` uses `torch.compile` for faster GPU steps. Compiling takes a minute
  or two at the start. If it errors on your runtime, drop the flag; training is
  otherwise identical.

Expected time on a T4 is roughly 20-35 minutes. That is an estimate from the
model's size, not a measurement: the run was only tested on CPU here. The step
timings in the log tell you the real pace within the first few hundred steps.

Written to `MyDrive/mini_gpt_v3` while it trains:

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
!python train.py --out_dir /content/drive/MyDrive/mini_gpt_v3 \
    --short_frac 0 --batch_size 32 --iters 6000 --warmup 300 --compile --resume
```

The resume loads `last.pt`, which includes the optimizer state, and the
tokenizer saved in the same folder, so it continues exactly. At most
`--save_every` steps are repeated. Keep `--iters` and `--batch_size` the same so
the learning-rate schedule picks up where it left off.

## 6. Try it and update the web demo

```python
V3 = "/content/drive/MyDrive/mini_gpt_v3"
!python generate.py --out_dir {V3} "def binary_search(arr, target):" -n 200
!python generate.py --out_dir {V3} "The main argument for this change is" -t 0.7 -p 0.9 -n 200
!python export_web.py --out_dir {V3}      # int8 weights -> web/model.json + web/model.bin (~16 MB)
```

`export_web.py` also reports how much int8 quantisation changes validation
perplexity. It writes into the repository copy in Drive. To put the new model on
the website, upload `web/model.json` and `web/model.bin` to GitHub (or commit and
push them from Colab). The browser engine reads the model's size from
`model.json`, so no code changes are needed.

If Node.js is available (`!node --version`), check the browser engine matches
PyTorch for the new weights:

```python
!MINI_GPT_OUT_DIR={V3} python tests/make_ref.py tests/ref.json && node tests/parity.mjs tests/ref.json
```

## 7. v3 Pro: fine-tune v3 Plus into a Python Q&A assistant

v3 Pro is supervised fine-tuning (SFT) of the v3 Plus checkpoint on Python
question/answer pairs. Run cells 1 and 2 first (cell 3 isn't needed for SFT).

### 7a. Build the Q&A data (a few seconds)

```python
!python prepare_sft.py --download --sources /content/mini_gpt_sources --data_dir /content/mini_gpt_sft
```

This fetches the pinned CPython 3.14.0 and TheAlgorithms sources (the same cache
as cell 3; already there if you ran it) and turns them into Q&A pairs, all in the format

```
### Question:
How do I add an item to the end of the list?

### Answer:
Use the `list.append()` method: `list.append(x)`.

Add an item to the end of the list. Similar to `a[len(a):] = [x]`.
<|endoftext|>
```

The pairs come from the official FAQ (its "How do I...?" headings), every documented
function/method/class in the library reference (an everyday-modules subset gets both a
"How do I ...?" and a "What does `x()` do?" question), stdlib docstrings, tutorial and
HOWTO sections, and self-contained TheAlgorithms functions with doctests ("Write a
Python function to ..."). The build is deterministic; you should see

```
train: 5,536 examples, 3,733,154 chars | val: 228 examples, 157,466 chars
sha256: train.txt c2b86b1ae7e8244b, val.txt b6751ea2536599df
```

### 7b. Fine-tune

Point `V3_PLUS` at the folder your v3 Plus run wrote to (the one holding its
`model.pt` and `tokenizer.json`):

```python
V3_PLUS = "/content/drive/MyDrive/mini_gpt_v3_plus"     # change if your v3 Plus run used another folder
V3_PRO = "/content/drive/MyDrive/mini_gpt_v3_pro"
!python train.py --finetune {V3_PLUS}/model.pt --data_dir /content/mini_gpt_sft --out_dir {V3_PRO} \
    --lr 1e-4 --iters 1500 --warmup 100 --dropout 0.1 --compile
```

The first lines should say:

```
fine-tuning from .../mini_gpt_v3_plus/model.pt (step 8700, val loss 2.502)
tokenizer: 4096 merges from .../mini_gpt_v3_plus/tokenizer.json + <|endoftext|> (id 4192)
examples: train 5,536 | val 228
vocab 4193 | train ... tokens | val ... tokens
embedding: 4192 -> 4193 rows (new rows = mean embedding)
model: 15.77M parameters | 8 layers, 8 heads, d_model 384, SwiGLU 1024, context 512, RoPE + RMSNorm
```

What `--finetune` does:
- Loads the v3 Plus weights and its tokenizer (the 4,096 merges are unchanged) and
  adds one special token, `<|endoftext|>`, so the model can end an answer. Its new
  embedding row starts at the mean of the others. The architecture comes from the
  checkpoint, so `--n_layer` and the other size flags are ignored.
- Starts at step 0 with a fresh optimizer and a gentle schedule. The flags above are
  also `--finetune`'s defaults (plus `--min_lr 1e-5` and full 512-token context), so
  they can be left out.
- Writes `model.pt` (best on the Q&A validation set), `last.pt`, `final.pt`,
  `tokenizer.json` (with `<|endoftext|>`) and `losses.csv` to `V3_PRO`. Early
  stopping (`--patience 5`) ends the run if the model starts memorising the Q&A
  pairs. If the session disconnects, re-run 7a and the same command plus `--resume`.

It should take about 5 minutes on a T4: the 6,000-step v3 run at batch 32 took
32 minutes, and 1,500 steps at batch 16 is an eighth of that work. That is an
estimate, not a measurement; the step timings in the log give the real pace.

### 7c. Try it and put it on the website

```python
!python generate.py --out_dir {V3_PRO} "How do I reverse a list in Python?"
!python generate.py --out_dir {V3_PRO} "Write a Python function to check whether a string is a palindrome." -n 300
!python generate.py --out_dir {V3_PRO} --format raw "### Question:\nWhat is a tuple?\n\n### Answer:\n" --stop "### Question:"
!python export_web.py --out_dir {V3_PRO} --data_dir /content/mini_gpt_sft --prefix model_v3_pro
```

`generate.py` sees `<|endoftext|>` in the tokenizer and switches to Q&A format on its
own: it wraps the prompt as `### Question:\n<prompt>\n\n### Answer:\n`, prints only
the answer, and stops at `<|endoftext|>` or `### Question:` (`--format raw` sends the
prompt as is; `--stop` adds stop strings).

`export_web.py --prefix model_v3_pro` writes `web/model_v3_pro.json` and
`web/model_v3_pro.bin` (about 16 MB) and leaves `web/model.json` / `web/model.bin`
(v3 Plus) alone. Upload those two files to GitHub's `web/` folder and the website's
model selector enables **v3 Pro &mdash; 15.8M Python Q&A** (until then it is listed as
coming soon). To check the browser engine against PyTorch on the new files:

```python
!python tests/make_ref.py /content/ref_pro.json --web web --prefix model_v3_pro && node tests/parity.mjs /content/ref_pro.json web model_v3_pro
```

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

### TPU 2. Resume the v3 run on the TPU

```python
import os
os.environ["PJRT_DEVICE"] = "TPU"    # read by PyTorch/XLA; harmless on the native device
os.environ["MINI_GPT_DATA_DIR"] = "/content/mini_gpt_data"
%cd /content/drive/MyDrive/mini-gpt
!python train.py --out_dir /content/drive/MyDrive/mini_gpt_v3 \
    --short_frac 0 --batch_size 32 --iters 6000 --warmup 300 --resume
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

## Training v2 again

The defaults are now v3. For the v2 architecture, pass its sizes explicitly:

```python
!python train.py --out_dir /content/drive/MyDrive/tiny_model --short_frac 0 \
    --n_layer 6 --n_head 6 --n_embd 288 --mlp_hidden 576 --merges 3000
```

v2 was trained on a 6 MB subset; that data is still in the repository's history
(commit `a58e57e`, `data/train.txt` and `data/val.txt`).

## Running locally

With no flags or environment variables, everything reads `data/` and writes
`checkpoints/` next to the code, on CUDA, MPS or CPU, whichever is available.
Build the data once with `python prepare_data.py --download` (sources are cached
in `.cache/sources`).
