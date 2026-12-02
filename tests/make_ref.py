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
and takes the tokenizer from model.json, so it needs no checkpoint. The v1
export (float16 weights, GPT-2 style: learned positions, LayerNorm, GELU,
biases) runs on the small reference model V1 below:

  python tests/make_ref.py /tmp/ref_v1.json --web web --prefix model_v1
  node tests/parity.mjs /tmp/ref_v1.json web model_v1
"""
import argparse, json, math, os, sys
import numpy as np
import torch
import torch.nn.functional as F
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


class V1(torch.nn.Module):
    """The v1 forward pass (GPT-2 style), for the float16 web/model_v1 export."""

    def __init__(self, cfg, sd):
        super().__init__()
        self.cfg, self.w = cfg, sd

    def num_params(self):
        return sum(v.numel() for v in self.w.values())

    def forward(self, idx):
        w, c = self.w, self.cfg
        C, H, T = c["n_embd"], c["n_head"], idx.shape[1]
        x = w["tok_emb.weight"][idx] + w["pos_emb.weight"][:T]
        mask = torch.ones(T, T, dtype=torch.bool).tril()
        for l in range(c["n_layer"]):
            p = f"blocks.{l}."
            h = F.layer_norm(x, (C,), w[p + "ln1.weight"], w[p + "ln1.bias"])
            q, k, v = F.linear(h, w[p + "attn.qkv.weight"], w[p + "attn.qkv.bias"]).split(C, dim=-1)
            q, k, v = (t.view(1, T, H, C // H).transpose(1, 2) for t in (q, k, v))
            att = (q @ k.transpose(-2, -1) / math.sqrt(C // H)).masked_fill(~mask, float("-inf")).softmax(-1)
            y = (att @ v).transpose(1, 2).reshape(1, T, C)
            x = x + F.linear(y, w[p + "attn.proj.weight"], w[p + "attn.proj.bias"])
            h = F.layer_norm(x, (C,), w[p + "ln2.weight"], w[p + "ln2.bias"])
            h = F.gelu(F.linear(h, w[p + "mlp.net.0.weight"], w[p + "mlp.net.0.bias"]))
            x = x + F.linear(h, w[p + "mlp.net.2.weight"], w[p + "mlp.net.2.bias"])
        x = F.layer_norm(x, (C,), w["ln_f.weight"], w["ln_f.bias"])
        return x @ w["tok_emb.weight"].T, None


def v1_from_web(meta, blob):
    half = np.frombuffer(blob, dtype="<f2")
    sd = {name: torch.from_numpy(half[t["offset"]:t["offset"] + t["size"]].astype(np.float32).reshape(t["shape"]))
          for name, t in meta["tensors"].items()}
    tok = BPETokenizer(meta["tokenizer"]["merges"], meta["tokenizer"].get("specials"))
    return V1(meta["config"], sd), tok, meta["step"]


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
    v1_meta = None
    if a.web:
        v1_meta = json.load(open(os.path.join(a.web, a.prefix + ".json")))
        if v1_meta.get("dtype") != "float16":
            v1_meta = None
    if v1_meta:
        m, tok, step = v1_from_web(v1_meta, open(os.path.join(a.web, a.prefix + ".bin"), "rb").read())
    else:
        cfg, sd, tok, step = from_web(a.web, a.prefix) if a.web else from_checkpoint()
        m = GPT(GPTConfig(**cfg))
        m.load_state_dict(sd)
        m.eval()
    W = (v1_meta or {}).get("config", {}).get("block_size")
    prompts = ["def binary_search(arr, target):\n    \"\"\"", "class Stack:\n    def __init__(self):\n",
               "The main argument for this change is", "Rationale\n\nPython has always",
               # Q&A format; <|endoftext|> is one special token for fine-tuned models, plain text otherwise
               "x = 1\n<|endoftext|>\n### Question:\nHow do I reverse a list in Python?\n\n### Answer:\n",
               long_prompt(tok)]
    out = []
    for p in prompts:
        ids = tok.encode(p)[: W - 1] if W else tok.encode(p)     # v1 can't see past its window
        with torch.no_grad():
            logits, _ = m(torch.tensor([ids]))
        out.append({"prompt": p, "ids": ids, "first": logits[0, 0].tolist(), "last": logits[0, -1].tolist()})
    json.dump({"step": step, "cases": out}, open(a.out, "w"))
    src = f"web export {a.prefix}.* in {a.web}" if a.web else "checkpoint"
    print(f"wrote {a.out}: {len(out)} prompts, step {step}, {m.num_params() / 1e6:.2f}M params, from the {src}")
