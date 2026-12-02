"""
Reference logits from PyTorch for tests/parity.mjs.

Uses the same int8-dequantised weights the browser loads, so the JavaScript
engine should match to float32 rounding error. The reference model comes from
either a training checkpoint or a published web export:

  python tests/make_ref.py tests/ref.json                     # checkpoints/model.pt
  MINI_GPT_OUT_DIR=/path/to/run python tests/make_ref.py /tmp/ref.json
  python tests/make_ref.py tests/ref.json --web web           # the live web/ export itself
  node tests/parity.mjs tests/ref.json web
  python tests/make_ref.py /tmp/ref_pro.json --web web --prefix model_v3_pro   # web/model_v3_pro.*
  node tests/parity.mjs /tmp/ref_pro.json web model_v3_pro

--web rebuilds the PyTorch model straight from model.json + model.bin (int8
weights x per-row scales, decoded here with numpy, independently of web/gpt.js)
and takes the tokenizer from model.json, so it needs no checkpoint.
"""
import argparse, json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model import GPT, GPTConfig
from bpe import BPETokenizer
import runtime


def from_checkpoint():
    import export_web
    out = runtime.out_dir(create=False)
    ck = torch.load(os.path.join(out, "model.pt"), map_location="cpu")
    _, _, deq = export_web.export(ck)
    sd = dict(ck["model"]); sd.update(deq); sd["head.weight"] = deq["tok_emb.weight"]
    tok = BPETokenizer.load(os.path.join(out, "tokenizer.json"))
    return ck["config"], sd, tok, ck["step"]


def from_web(web_dir, prefix="model"):
    meta = json.load(open(os.path.join(web_dir, prefix + ".json")))
    blob = open(os.path.join(web_dir, prefix + ".bin"), "rb").read()
    sd = {}
    for name, t in meta["tensors"].items():
        if name.endswith(".scale"):
            continue
        n = int(np.prod(t["shape"]))
        if t["dtype"] == "float32":
            w = np.frombuffer(blob, dtype="<f4", count=n, offset=t["offset"]).reshape(t["shape"])
        elif t["dtype"] == "int8":
            q = np.frombuffer(blob, dtype=np.int8, count=n, offset=t["offset"]).reshape(t["shape"])
            st = meta["tensors"][t["scale"]]
            scale = np.frombuffer(blob, dtype="<f4", count=t["shape"][0], offset=st["offset"])
            w = q.astype(np.float32) * scale[:, None]
        else:
            raise SystemExit(f"{name}: unknown dtype {t['dtype']}")
        sd[name] = torch.from_numpy(np.array(w, dtype=np.float32))
    sd["head.weight"] = sd["tok_emb.weight"]
    tok = BPETokenizer(meta["tokenizer"]["merges"], meta["tokenizer"].get("specials"))
    return meta["config"], sd, tok, meta["step"]


def long_prompt(tok):
    """~500 tokens of held-out text (falls back to the README when data/ isn't built)."""
    path = os.path.join(runtime.data_dir(), "val.txt")
    if not os.path.exists(path):
        path = os.path.join(runtime.REPO, "README.md")
    return tok.decode(tok.encode(open(path).read())[:500])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Write reference logits for tests/parity.mjs.")
    ap.add_argument("out", nargs="?", default=os.path.join(runtime.REPO, "tests", "ref.json"))
    ap.add_argument("--web", default=None, help="folder with model.json + model.bin to use instead of a checkpoint")
    ap.add_argument("--prefix", default="model", help="with --web: read <prefix>.json + <prefix>.bin")
    a = ap.parse_args()
    cfg, sd, tok, step = from_web(a.web, a.prefix) if a.web else from_checkpoint()
    m = GPT(GPTConfig(**cfg))
    m.load_state_dict(sd)
    m.eval()
    prompts = ["def binary_search(arr, target):\n    \"\"\"", "class Stack:\n    def __init__(self):\n",
               "The main argument for this change is", "Rationale\n\nPython has always",
               # Q&A format; <|endoftext|> is one special token for fine-tuned models, plain text otherwise
               "x = 1\n<|endoftext|>\n### Question:\nHow do I reverse a list in Python?\n\n### Answer:\n",
               long_prompt(tok)]
    out = []
    for p in prompts:
        ids = tok.encode(p)
        with torch.no_grad():
            logits, _ = m(torch.tensor([ids]))
        out.append({"prompt": p, "ids": ids, "first": logits[0, 0].tolist(), "last": logits[0, -1].tolist()})
    json.dump({"step": step, "cases": out}, open(a.out, "w"))
    src = f"web export {a.prefix}.* in {a.web}" if a.web else "checkpoint"
    print(f"wrote {a.out}: {len(out)} prompts, step {step}, {m.num_params() / 1e6:.2f}M params, from the {src}")
