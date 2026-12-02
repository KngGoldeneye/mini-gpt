"""
Chat with, or generate text from, the trained Mini-GPT.

v5 Chat (multi-turn, uses the <|user|> / <|assistant|> markers):
  python generate.py --chat --out_dir checkpoints_chat                 # interactive chat
  python generate.py --chat --out_dir checkpoints_chat "How do rainbows form?"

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
A repetition penalty of 1.1-1.3 stops it looping. Past the context window (1,024
tokens for v5) the oldest text slides out of view.
"""
import argparse, os, sys
import torch
import runtime
from bpe import BPETokenizer
from model import GPT, GPTConfig

DOC_SEP = "\n\n\n"   # v1-v3: documents are separated by two blank lines in the corpus
USER, ASSISTANT, END = "<|user|>", "<|assistant|>", "<|endoftext|>"   # v5 chat markers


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


def stop_ids(tok):
    return tuple(tok.special_id(s) for s in (USER, ASSISTANT, END) if s in tok.specials)


def complete(model, tok, prompt, max_tokens=250, temperature=0.7, top_k=40, top_p=0.95,
             repetition_penalty=1.1, stop_at_doc_end=True):
    ids = tok.encode(prompt) or tok.encode("\n")
    out = model.generate(torch.tensor([ids]), max_tokens, temperature=temperature, top_k=top_k,
                         top_p=top_p, repetition_penalty=repetition_penalty,
                         stop_ids=stop_ids(tok) if stop_at_doc_end else ())
    text = tok.decode(out[0].tolist())
    if stop_at_doc_end and not tok.specials:
        cut = text.find(DOC_SEP, len(prompt))
        if cut != -1:
            text = text[:cut]
    return text


def chat_reply(model, tok, history, message, max_tokens=300, **sampling):
    """history: the conversation so far as text. Returns (reply, new history)."""
    message = message.strip().replace("<|", "< |")
    prompt = history + f"{USER}\n{message}\n{ASSISTANT}\n"
    ids = tok.encode(prompt)
    out = model.generate(torch.tensor([ids]), max_tokens, stop_ids=stop_ids(tok), **sampling)
    reply = tok.decode(out[0, len(ids):].tolist()).strip()
    return reply, prompt + reply + "\n"


def chat(model, tok, s, first=None):
    s = {k: v for k, v in s.items() if k != "stop_at_doc_end"}
    if not tok.specials:
        raise SystemExit("--chat needs a v5 Chat checkpoint (its tokenizer has the <|user|> markers)")
    history = ""
    if first:
        print(chat_reply(model, tok, history, first, **s)[0])
        return
    print("v5 Chat. Type a message; /new starts a new conversation, /quit exits.")
    while True:
        try:
            line = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if line == "/quit":
            break
        if line == "/new":
            history = ""; print("(new conversation)"); continue
        if line:
            reply, history = chat_reply(model, tok, history, line, **s)
            print(f"bot> {reply}")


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
    ap.add_argument("--chat", action="store_true", help="v5 Chat: multi-turn chat (interactive without a prompt)")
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
    if a.chat:
        chat(model, tok, settings, a.prompt)
    elif a.interactive or a.prompt is None:
        interactive(model, tok, settings)
    else:
        for k in range(a.samples):
            if a.samples > 1:
                print(f"===== sample {k + 1} =====")
            print(complete(model, tok, a.prompt.replace("\\n", "\n"), **settings))
