# Training mini-gpt v5 Chat on Google Colab

v5 Chat is a general-purpose everyday chatbot trained from scratch in two stages:

1. **Pre-training** (`prepare_data.py` + `train.py`): a 35.6M-parameter model learns
   general English from ~110 MB of Simple English Wikipedia, stories and
   explanations, and everyday two-person dialogues.
2. **Chat fine-tuning** (`prepare_chat_sft.py` + `train.py --finetune`): the
   pre-trained model learns to answer in multi-turn conversations written with
   `<|user|>` / `<|assistant|>` / `<|endoftext|>` markers, with the loss on the
   assistant's replies only.

Only the fine-tuned model is exported and published:
`python export_web.py --prefix model_v5_chat ...` writes `web/model_v5_chat.json`
and `web/model_v5_chat.bin`, which the web page loads.

The code lives in `MyDrive/mini-gpt` (on the `v5` branch), the training data is
built on Colab's fast local disk, and every checkpoint is written to Google Drive
as training goes. If the session disconnects, nothing saved is lost: rebuild the
data (about 2 minutes) and resume.

Before you start: **Runtime > Change runtime type > T4 GPU** (or a TPU, see the
end of this page). Paste each block below into its own notebook cell.

## 1. Mount Google Drive

```python
from google.colab import drive
drive.mount("/content/drive")
```

## 2. Get the v5 code into Drive (first time) or update it (later)

```python
import os
os.makedirs("/content/drive/MyDrive", exist_ok=True)
if not os.path.exists("/content/drive/MyDrive/mini-gpt"):
    !git clone -b v5 https://github.com/KngGoldeneye/mini-gpt /content/drive/MyDrive/mini-gpt
%cd /content/drive/MyDrive/mini-gpt
!git fetch origin v5 && git checkout v5 && git pull origin v5
!pip install -q -r requirements.txt   # nothing extra: torch, numpy and pyarrow are pre-installed
!nvidia-smi --query-gpu=name,memory.total --format=csv
```

If `git checkout v5` or `git pull` stops because of local changes to files in
`web/` (left over from an earlier export), discard them with
`!git checkout -- web/` and run the cell again.

## 3. Build both datasets (about 2 minutes, every new session)

```python
import os
os.environ["MINI_GPT_DATA_DIR"] = "/content/mini_gpt_data"   # fast local disk, not Drive
!python prepare_data.py --download --sources /content/mini_gpt_sources
!python prepare_chat_sft.py --download --sources /content/mini_gpt_sources --out /content/mini_gpt_data_chat
```

This downloads six files pinned to exact Hugging Face dataset commits (about
470 MB in total), checks each one's SHA-256, cleans and de-duplicates them, and
writes the two datasets. The builds are deterministic; you should see exactly:

```
simplewiki   57,189 usable docs -> train 20,650 docs  52.0 MB | val   378 docs 1.04 MB  (CC-BY-SA-3.0 and GFDL)
cosmopedia   28,790 usable docs -> train  7,721 docs  28.0 MB | val   157 docs 0.56 MB  (Apache-2.0)
soda        148,129 usable docs -> train 33,695 docs  30.0 MB | val   668 docs 0.60 MB  (CC-BY-4.0)
train: 62,066 docs, 110,943,183 chars | val: 1,203 docs, 2,222,784 chars
sha256: train.txt 1323c6fbae5a5e5a, val.txt cd12530c9baa0cdc
verified: identical to the reference build
...
seed          36 conversations -> train     36 (x3) | val    0
everyday   2,260 conversations -> train  2,140 (x1) | val   92
oasst2     5,047 conversations -> train  3,777 (x1) | val  153
dolly      8,408 conversations -> train  7,906 (x1) | val  329
train.txt: 13,931 conversations, 21,440 user turns (1.54 per conversation), 11.7 MB
val.txt: 574 conversations, 901 user turns (1.57 per conversation), 0.5 MB
sha256: train.txt f219a19a017f50fd, val.txt 2fd0ab6b7e006093
verified: identical to the reference build
```

`verified` means the data is byte-for-byte what the model was designed and tested
on, and a later session's rebuild produces identical files (which matters when
resuming). Each script exits with an error if a downloaded file's SHA-256 doesn't
match, and warns if the output hashes differ.

What is in them:

| | Source | Licence | Size |
|---|---|---|---|
| Pre-training | Simple English Wikipedia (2023-11-01) | CC-BY-SA 3.0 / GFDL | 52 MB |
| | Cosmopedia-100k stories, how-to guides, explanations (no code, no maths) | Apache-2.0 | 28 MB |
| | SODA everyday dialogues (scene, then "Name: line" turns) | CC-BY-4.0 | 30 MB |
| Chat SFT | Everyday multi-turn conversations | Apache-2.0 | 2,140 conversations |
| | OpenAssistant 2, best English thread per tree | Apache-2.0 | 3,777 conversations |
| | databricks-dolly-15k: open Q&A, brainstorming, creative writing | CC-BY-SA 3.0 | 7,906 conversations |
| | Hand-written: greetings, identity, the page's starter prompts | this repository | 36 conversations, x3 |

Attribution for every source is in `THIRD_PARTY_NOTICES_V5.md`.

## 4. Pre-train v5 (35.6M parameters)

```python
V5 = "/content/drive/MyDrive/mini_gpt_v5"
!python train.py --out_dir {V5} --short_frac 0 --batch_size 16 --block_size 1024 \
    --iters 10000 --warmup 500 --lr 6e-4 --min_lr 6e-5 --eval_every 250 --compile
```

The defaults are the v5 architecture: 10 layers, 8 heads, d_model 512, SwiGLU
1,360, 8,192 BPE merges (vocabulary 8,288) and a 1,024-token context with RoPE and
RMSNorm. The first lines of output should say:

```
device: cuda (Tesla T4) + float16 mixed precision
tokenizer: 8192 merges in ...s
vocab 8288 | train 29,546,267 tokens (3.75 chars/token) | val 593,763 tokens | encoded in ...s
model: 35.63M parameters | 10 layers, 8 heads, d_model 512, SwiGLU 1360, context 1024, RoPE + RMSNorm
```

The tokenizer (about a minute) keeps `<|user|>`, `<|assistant|>` and
`<|endoftext|>` as single tokens. Encoding the 110 MB corpus takes a few minutes
the first time; the token ids are cached in the output folder (`ids-*.npy`), so a
resume skips it.

What the flags do:
- `--short_frac 0` trains at the full 1,024-token context from the start.
- `--batch_size 16 --block_size 1024 --iters 10000` processes about 164M tokens,
  roughly 5.5 passes over the 29.5M training tokens. Early stopping (`--patience 5`
  evaluations without improvement) ends the run if it starts to overfit, and
  `model.pt` always holds the best checkpoint.
- `--lr 6e-4 --min_lr 6e-5 --warmup 500`: the v3_plus recipe (a lower peak than the
  1e-3 default worked better), with cosine decay to a tenth of the peak.
- `--eval_every 250` evaluates (and saves `last.pt`) every 250 steps.
- `--compile` uses `torch.compile`. If it errors on your runtime, drop the flag.
- If the T4 runs out of memory, use `--batch_size 8 --iters 20000` (same tokens).

Expected time on a T4 is roughly 2-3 hours. That is an estimate from the model's
size, not a measurement: the step timings in the log tell you the real pace within
the first few hundred steps.

Written to `MyDrive/mini_gpt_v5` while it trains:

| File | When | Use |
|---|---|---|
| `model.pt` | whenever validation loss improves | the best model: the chat fine-tune starts from this |
| `last.pt` | every 250 steps | weights + optimizer state, for resuming |
| `final.pt` | when training ends | weights at the last step |
| `tokenizer.json` | at the start | the BPE tokenizer (the fine-tune reuses it) |
| `losses.csv` | every evaluation | train/val loss and validation perplexity |
| `ids-*.npy` | at the start | cached token ids of the training data |

All of them are written to a temporary file first and then renamed, so a
disconnect in the middle of a save can't leave a corrupted checkpoint.

Check the pre-trained model writes sensible English before fine-tuning:

```python
!python generate.py --out_dir {V5} "The Moon is" -n 120
!python generate.py --out_dir {V5} "Once upon a time, in a small village by the sea," -n 150
```

## 5. Fine-tune v5 Chat

```python
V5_CHAT = "/content/drive/MyDrive/mini_gpt_v5_chat"
!python train.py --finetune --init_from {V5}/model.pt --data_dir /content/mini_gpt_data_chat \
    --out_dir {V5_CHAT} --batch_size 16 --iters 1000 --warmup 50 --lr 2e-4 --min_lr 2e-5 \
    --dropout 0.1 --eval_every 50 --patience 6 --compile
```

`--finetune` loads the pre-trained weights from `--init_from`, copies the
tokenizer that sits next to it into the new folder, takes the architecture from
the checkpoint, and trains on the chat data with the loss on the assistant's
replies only (plus the marker that ends each reply). The log should say:

```
tokenizer: 8192 merges from /content/drive/MyDrive/mini_gpt_v5/tokenizer.json
vocab 8288 | train 2,962,782 tokens (3.93 chars/token) | val 120,352 tokens | encoded in ...s
chat SFT: training on assistant replies only (84% of train tokens)
fine-tuning from /content/drive/MyDrive/mini_gpt_v5/model.pt (step ..., val loss ...)
```

1,000 steps of 16 x 1,024 tokens is about 5.5 passes over the 3M chat tokens;
early stopping keeps the best checkpoint by validation loss on the held-out
conversations' replies. Expect roughly 15-20 minutes on a T4 (an estimate).
Validation loss here is not comparable with pre-training: it is measured on
assistant replies only.

Try it:

```python
!python generate.py --chat --out_dir {V5_CHAT} "Hi! What can we talk about?"
!python generate.py --chat --out_dir {V5_CHAT} "How do rainbows form?"
!python generate.py --chat --out_dir {V5_CHAT} "Give me 3 fun weekend ideas"
```

(`python generate.py --chat --out_dir {V5_CHAT}` with no message starts an
interactive multi-turn chat in a terminal; Colab cells can't take input that way.)

## 6. If the session disconnects

Re-run cells 1, 2 and 3 (cell 3 rebuilds identical data), then repeat the same
training command with `--resume` added:

```python
!python train.py --out_dir {V5} --short_frac 0 --batch_size 16 --block_size 1024 \
    --iters 10000 --warmup 500 --lr 6e-4 --min_lr 6e-5 --eval_every 250 --compile --resume
```

```python
!python train.py --finetune --init_from {V5}/model.pt --data_dir /content/mini_gpt_data_chat \
    --out_dir {V5_CHAT} --batch_size 16 --iters 1000 --warmup 50 --lr 2e-4 --min_lr 2e-5 \
    --dropout 0.1 --eval_every 50 --patience 6 --compile --resume
```

The resume loads `last.pt` (with the optimizer state) and the tokenizer from the
same folder, so it continues exactly; at most one evaluation interval is
repeated. Keep `--iters` and `--batch_size` the same so the learning-rate schedule
picks up where it left off. (Remember to define `V5` and `V5_CHAT` again in a new
session.)

## 7. Export v5 Chat for the web page

```python
!python export_web.py --prefix model_v5_chat --out_dir {V5_CHAT} --data_dir /content/mini_gpt_data_chat
```

This quantises the fine-tuned `model.pt` to int8 with one scale per row (about
36 MB) and writes **`web/model_v5_chat.json`** and **`web/model_v5_chat.bin`** in
the repository copy in Drive. It also reports how much int8 changes the
validation loss and how often the top prediction stays the same. The JSON
carries the title `v5 Chat (35M Everyday Chatbot)` and the chat markers, which
switch the page into chat mode. v5 publishes only this model: there is no need
to export the pre-trained checkpoint.

Check the browser engine matches PyTorch on the exported weights (Colab has
Node.js; `!node --version` to check):

```python
!python tests/make_ref.py tests/ref.json --web web --prefix model_v5_chat
!node tests/parity.mjs tests/ref.json web model_v5_chat
```

It should print `PASS` for the tokenizer cases and every prompt (worst logit
difference around 1e-5), then the sliding-window test (it generates past the
1,024-token window) and three chat replies to the starter prompts. Add `SLIDE=0`
in front of `node` to skip the slow sliding-window part.

To publish, commit `web/model_v5_chat.json` and `web/model_v5_chat.bin` to the
`v5` branch (from Colab with git, or upload them on GitHub), then serve the site
from that branch. Locally: `python -m http.server 8000` in the repository and open
http://localhost:8000.

## Training on a TPU (v5e-1)

Select **Runtime > Change runtime type > v5e-1 TPU** and run cells 1-3 as above.
Then use the same training commands without `--compile` (it is ignored on a TPU)
and with `--device tpu`:

```python
import os
os.environ["PJRT_DEVICE"] = "TPU"    # read by PyTorch/XLA; harmless on the native device
V5, V5_CHAT = "/content/drive/MyDrive/mini_gpt_v5", "/content/drive/MyDrive/mini_gpt_v5_chat"
!python train.py --device tpu --out_dir {V5} --short_frac 0 --batch_size 16 --block_size 1024 \
    --iters 10000 --warmup 500 --lr 6e-4 --min_lr 6e-5 --eval_every 250
```

The first line should say `device: tpu (...) + bfloat16 mixed precision` (native
PyTorch TPU device) or `device: xla (TPU, via PyTorch/XLA) + bfloat16 mixed
precision`. If neither is available, install a matching pair, restart the session
and re-run cells 1 and 3:

```python
!pip install -q "torch==2.9.0" "torch_xla[tpu]==2.9.0"
```

Checkpoints are written from CPU copies, so a run can move between GPU and TPU
runtimes with `--resume` (rebuild the data in cell 3 first).

## Earlier versions

The v3 Python-code corpus builder is kept as `legacy/prepare_data_v3.py`. To
train the v3 architecture again, build its data with
`python legacy/prepare_data_v3.py --download` and pass its sizes explicitly:
`--n_layer 8 --n_head 8 --n_embd 384 --mlp_hidden 1024 --merges 4096 --block_size 512`.

## Running locally

With no flags or environment variables, everything reads `data/` (and
`data_chat/` for `--finetune`) and writes `checkpoints/` next to the code, on
CUDA, MPS or CPU, whichever is available. Build the data once with
`python prepare_data.py --download` and `python prepare_chat_sft.py --download`
(sources are cached in `.cache/v5_sources`).
