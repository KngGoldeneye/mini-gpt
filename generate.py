"""
Generate code or essay continuations with the trained Mini-GPT.

One-shot:
  python generate.py "def binary_search(arr, target):"
  python generate.py "The main argument for this change is" --temperature 0.7 --top_k 20
  python generate.py "class Stack:" --max_tokens 300 --samples 3 --seed 1
  python generate.py "Rationale" --top_p 0.9 --repetition_penalty 1.2

Interactive (omit the prompt, or pass -i):
  python generate.py -i
  Type a prompt. Use \\n for newlines (4 spaces = one indent level).
  Commands:  /temp 0.6   /topk 30   /topp 0.9   /rep 1.2   /len 400   /seed 7   /settings   /quit

Tips: temperature 0.5-0.8 gives cleaner output; 1.0+ is more random.
Lower top_k (10-20) or top_p (0.8-0.9) keeps it on safer, more common tokens.
A repetition penalty of 1.1-1.3 stops it looping. Past 512 tokens the context slides.
"""
import argparse, os, sys
import torch
import runtime
from bpe import BPETokenizer
from model import GPT, GPTConfig

DOC_SEP = "\n\n\n"   # documents are separated by two blank lines in the corpus


def load(ckpt=None, tok_path=None, out_dir=None):
    """Load weights + tokenizer from the output directory (see runtime.py)."""
    d = runtime.out_dir(out_dir, create=False)
    ckpt = ckpt or os.path.join(d, "model.pt")
    tok_path = tok_path or os.path.join(d, "tokenizer.json")
    ck = torch.load(ckpt, map_location="cpu")
    model = GPT(GPTConfig(**ck["config"]))
    model.load_state_dict(ck["model"])
    model.eval()
    return model, BPETokenizer.load(tok_path), ck


def complete(model, tok, prompt, max_tokens=250, temperature=0.7, top_k=40, top_p=0.95,
             repetition_penalty=1.1, stop_at_doc_end=True):
    ids = tok.encode(prompt) or tok.encode("\n")
    out = model.generate(torch.tensor([ids]), max_tokens, temperature=temperature, top_k=top_k,
                         top_p=top_p, repetition_penalty=repetition_penalty)
    text = tok.decode(out[0].tolist())
    if stop_at_doc_end:
        cut = text.find(DOC_SEP, len(prompt))
        if cut != -1:
            text = text[:cut]
    return text


def interactive(model, tok, s):
    print("Mini-GPT interactive. Type a prompt (\\n = newline). /settings for options, /quit to exit.")
    while True:
        try:
            line = input("\nprompt> ")
        except (EOFError, KeyboardInterrupt):
            print(); break
        cmd, _, val = line.strip().partition(" ")
        try:
            if cmd == "/quit":
                break
            elif cmd == "/temp":
                s["temperature"] = float(val)
            elif cmd == "/topk":
                s["top_k"] = int(val)
            elif cmd == "/topp":
                s["top_p"] = float(val)
            elif cmd == "/rep":
                s["repetition_penalty"] = float(val)
            elif cmd == "/len":
                s["max_tokens"] = int(val)
            elif cmd == "/seed":
                torch.manual_seed(int(val))
            elif cmd == "/settings":
                pass
            else:
                print("-" * 60)
                print(complete(model, tok, line.replace("\\n", "\n"), **s))
                print("-" * 60)
                continue
            print(f"settings: {s}")
        except ValueError:
            print(f"bad value for {cmd}: {val!r}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="?", help="text to continue (use \\n for newlines)")
    ap.add_argument("-i", "--interactive", action="store_true")
    ap.add_argument("--temperature", "-t", type=float, default=0.7, help="0 = greedy")
    ap.add_argument("--top_k", "-k", type=int, default=40, help="0 = no top-k filtering")
    ap.add_argument("--top_p", "-p", type=float, default=0.95, help="1 = no nucleus filtering")
    ap.add_argument("--repetition_penalty", "-r", type=float, default=1.1, help="1 = off")
    ap.add_argument("--max_tokens", "-n", type=int, default=250)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no_stop", action="store_true", help="don't stop at end of document")
    ap.add_argument("--out_dir", default=None, help="folder with model.pt + tokenizer.json (default: checkpoints)")
    ap.add_argument("--ckpt", default=None, help="a specific checkpoint, e.g. final.pt (default: <out_dir>/model.pt)")
    a = ap.parse_args()

    if a.seed is not None:
        torch.manual_seed(a.seed)
    model, tok, ck = load(a.ckpt, out_dir=a.out_dir)
    print(f"[loaded {model.num_params() / 1e6:.2f}M-param model from step {ck['step']}, "
          f"val loss {ck['val_loss']:.3f}]", file=sys.stderr)
    settings = dict(max_tokens=a.max_tokens, temperature=a.temperature, top_k=a.top_k, top_p=a.top_p,
                    repetition_penalty=a.repetition_penalty, stop_at_doc_end=not a.no_stop)
    if a.interactive or a.prompt is None:
        interactive(model, tok, settings)
    else:
        for k in range(a.samples):
            if a.samples > 1:
                print(f"===== sample {k + 1} =====")
            print(complete(model, tok, a.prompt.replace("\\n", "\n"), **settings))
