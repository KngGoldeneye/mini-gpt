"""
Reference logits from PyTorch for tests/parity.mjs.

Uses the same int8-dequantised weights the browser loads, so the JavaScript
engine should match to float32 rounding error.

  python tests/make_ref.py tests/ref.json
  MINI_GPT_OUT_DIR=/path/to/run python tests/make_ref.py /tmp/ref.json   # another checkpoint
"""
import json, os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model import GPT, GPTConfig
from bpe import BPETokenizer
import export_web, runtime
OUT, DATA = runtime.out_dir(create=False), runtime.data_dir()
ck = torch.load(os.path.join(OUT, "model.pt"), map_location="cpu")
_, _, deq = export_web.export(ck)
sd = dict(ck["model"]); sd.update(deq); sd["head.weight"] = deq["tok_emb.weight"]
m = GPT(GPTConfig(**ck["config"])); m.load_state_dict(sd); m.eval()
tok = BPETokenizer.load(os.path.join(OUT, "tokenizer.json"))
val = open(os.path.join(DATA, "val.txt")).read()
prompts = ["def binary_search(arr, target):\n    \"\"\"", "class Stack:\n    def __init__(self):\n",
           "The main argument for this change is", "Rationale\n\nPython has always",
           tok.decode(tok.encode(val)[:500])]
out = []
for p in prompts:
    ids = tok.encode(p)
    with torch.no_grad():
        logits, _ = m(torch.tensor([ids]))
    out.append({"prompt": p, "ids": ids, "first": logits[0, 0].tolist(), "last": logits[0, -1].tolist()})
json.dump({"step": ck["step"], "cases": out}, open(sys.argv[1] if len(sys.argv) > 1 else "tests/ref.json", "w"))
