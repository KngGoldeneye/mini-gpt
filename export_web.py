"""
Export the trained checkpoint + tokenizer for the in-browser demo (index.html).

  python export_web.py                       # reads checkpoints/, writes web/model.json + web/model.bin

Weights are stored as float16 (half the size of float32); the browser converts
them back to float32 when it loads them. web/model.json holds the config, the
tokenizer merges and where each tensor sits in model.bin.
"""
import json, os, sys
import numpy as np
import torch

ckpt = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/model.pt"
tok_path = sys.argv[2] if len(sys.argv) > 2 else "checkpoints/tokenizer.json"
os.makedirs("web", exist_ok=True)

ck = torch.load(ckpt, map_location="cpu")
sd = ck["model"]
tensors, offset, blob = {}, 0, []
for name, t in sd.items():
    if name == "head.weight":          # tied to tok_emb.weight, no need to store twice
        continue
    a = t.detach().float().numpy().astype("<f2")
    tensors[name] = {"shape": list(a.shape), "offset": offset, "size": int(a.size)}
    blob.append(a.tobytes())
    offset += a.size

tok = json.load(open(tok_path))
meta = {"config": ck["config"], "step": ck["step"], "val_loss": ck["val_loss"],
        "dtype": "float16", "tensors": tensors,
        "tokenizer": {"base_chars": tok["base_chars"], "merges": tok["merges"]}}
json.dump(meta, open("web/model.json", "w"))
open("web/model.bin", "wb").write(b"".join(blob))
print(f"exported {offset:,} weights ({offset * 2 / 1e6:.1f} MB) from step {ck['step']}, "
      f"val loss {ck['val_loss']:.3f}")
