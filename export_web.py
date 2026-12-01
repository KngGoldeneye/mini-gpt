"""
Export the trained checkpoint + tokenizer for the in-browser demo (index.html).

  python export_web.py            # reads checkpoints/, writes web/model.json + web/model.bin
  python export_web.py --out_dir /content/drive/MyDrive/tiny_model   # e.g. after training on Colab

Weight matrices are quantised to int8 with one float32 scale per output row
("per-channel"): w ~= q * scale, where scale = max|row| / 127. That is 4x smaller
than float32. The tiny RMSNorm gain vectors stay float32. web/model.json holds
the config, the tokenizer merges and where each tensor sits in model.bin.

It also reports how much quantisation changes the model (validation loss and
how often the top next-token prediction stays the same).
"""
import argparse, json, math, os
import numpy as np
import torch
import runtime
from model import GPT, GPTConfig

WEB = os.path.join(runtime.REPO, "web")


def quantize_rows(w):
    """int8 per-row quantisation. Returns (q int8, scale float32)."""
    scale = np.abs(w).max(axis=1) / 127.0
    scale[scale == 0] = 1.0
    q = np.clip(np.round(w / scale[:, None]), -127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


def export(ck):
    sd = ck["model"]
    tensors, chunks, offset = {}, [], 0

    def add(name, arr, dtype, extra=None):
        nonlocal offset
        b = arr.tobytes()
        pad = (-offset) % 4                       # keep float32 data 4-byte aligned
        if pad:
            chunks.append(b"\0" * pad); offset += pad
        tensors[name] = {"dtype": dtype, "shape": list(arr.shape), "offset": offset, **(extra or {})}
        chunks.append(b); offset += len(b)

    deq = {}
    for name, t in sd.items():
        if name == "head.weight":                 # tied to tok_emb.weight
            continue
        w = t.detach().float().numpy()
        if w.ndim == 2:
            q, s = quantize_rows(w)
            add(name, q, "int8")
            add(name + ".scale", s, "float32")
            tensors[name]["scale"] = name + ".scale"
            deq[name] = torch.from_numpy(q.astype(np.float32) * s[:, None])
        else:
            add(name, w.astype("<f4"), "float32")
            deq[name] = torch.from_numpy(w)
    return tensors, b"".join(chunks), deq


@torch.no_grad()
def compare(ck, deq, tok_path, val_path):
    """Validation loss and top-1 agreement: float32 model vs int8-dequantised model."""
    from bpe import BPETokenizer
    cfg = GPTConfig(**ck["config"])
    ref = GPT(cfg); ref.load_state_dict(ck["model"]); ref.eval()
    qm = GPT(cfg); sd = dict(ck["model"]); sd.update(deq); sd["head.weight"] = deq["tok_emb.weight"]
    qm.load_state_dict(sd); qm.eval()
    tok = BPETokenizer.load(tok_path)
    ids = torch.tensor(tok.encode(open(val_path).read())[: cfg.block_size * 32 + 1])
    x = ids[:-1].view(-1, cfg.block_size)[:32]; y = ids[1:].view(-1, cfg.block_size)[:32]
    lr, l_ref = ref(x, y); lq, l_q = qm(x, y)
    agree = (lr.argmax(-1) == lq.argmax(-1)).float().mean().item()
    return l_ref.item(), l_q.item(), agree


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Export a checkpoint for the web demo.")
    ap.add_argument("ckpt", nargs="?", help="checkpoint (default: <out_dir>/model.pt)")
    ap.add_argument("tokenizer", nargs="?", help="tokenizer (default: <out_dir>/tokenizer.json)")
    ap.add_argument("--out_dir", default=None, help="training output folder (default: checkpoints)")
    ap.add_argument("--data_dir", default=None, help="folder with val.txt for the quality check (default: data)")
    ap.add_argument("--web_dir", default=None, help="where to write model.json + model.bin (default: web/)")
    a = ap.parse_args()
    d = runtime.out_dir(a.out_dir, create=False)
    ckpt = a.ckpt or os.path.join(d, "model.pt")
    tok_path = a.tokenizer or os.path.join(d, "tokenizer.json")
    val_path = os.path.join(runtime.data_dir(a.data_dir), "val.txt")
    WEB = os.path.abspath(a.web_dir) if a.web_dir else WEB
    os.makedirs(WEB, exist_ok=True)
    ck = torch.load(ckpt, map_location="cpu")
    tensors, blob, deq = export(ck)
    tok = json.load(open(tok_path))
    meta = {"format": 2, "config": ck["config"], "step": ck["step"], "val_loss": ck["val_loss"],
            "tensors": tensors,
            "tokenizer": {"base_chars": tok["base_chars"], "merges": tok["merges"]}}
    json.dump(meta, open(os.path.join(WEB, "model.json"), "w"))
    open(os.path.join(WEB, "model.bin"), "wb").write(blob)
    n = sum(v.numel() for k, v in ck["model"].items() if k != "head.weight")
    print(f"exported {n:,} weights from step {ck['step']} -> {os.path.join(WEB, 'model.bin')} {len(blob) / 1e6:.2f} MB "
          f"(float32 would be {n * 4 / 1e6:.1f} MB)")
    if os.path.exists(val_path):
        a, b, agree = compare(ck, deq, tok_path, val_path)
        print(f"quantisation check on 16K validation tokens: loss float32 {a:.4f} (ppl {math.exp(a):.2f}) "
              f"-> int8 {b:.4f} (ppl {math.exp(b):.2f}); same top-1 prediction {agree * 100:.1f}% of the time")
