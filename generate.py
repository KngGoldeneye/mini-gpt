"""
Generate code or essay continuations with the trained Mini-GPT, or answers from
the fine-tuned Q&A model (v3 Pro).

One-shot:
  python generate.py "def binary_search(arr, target):"
  python generate.py "The main argument for this change is" --temperature 0.7 --top_k 20
  python generate.py "class Stack:" --max_tokens 300 --samples 3 --seed 1
  python generate.py "Rationale" --top_p 0.9 --repetition_penalty 1.2

Q&A (a checkpoint fine-tuned by `train.py --finetune`):
  python generate.py --out_dir checkpoints_pro "How do I reverse a list in Python?"
  python generate.py --out_dir checkpoints_pro --format raw "### Question:\\nWhat is a tuple?\\n\\n### Answer:\\n"
  python generate.py --out_dir checkpoints_pro "Write a Python function to merge two sorted lists." --stop "### Question:"

Chat (a model trained on <|user|> / <|assistant|> data, e.g. a miniGPT Studio dataset):
  python generate.py --out_dir runs/my_chat_run                  # interactive multi-turn chat
  python generate.py --out_dir runs/my_chat_run "How do rainbows form?"
The prompt is sent as "<|user|>\n<message>\n<|assistant|>\n" and the reply stops at the
next marker. --format chat is the default when the tokenizer has <|user|>.

With --format qa (the default when the tokenizer has <|endoftext|>), the prompt is
wrapped as "### Question:\\n<prompt>\\n\\n### Answer:\\n", only the answer is printed,
and generation stops at <|endoftext|> or at "### Question:". --stop adds more stop
strings (repeatable) in any format; the text is cut where the first one starts.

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
from bpe import BPETokenizer, EOS
from custom_data import USER, ASSISTANT
from model import GPT, GPTConfig

DOC_SEP = "\n\n\n"   # documents are separated by two blank lines in the pre-training corpus
QA_TEMPLATE = "### Question:\n{q}\n\n### Answer:\n"
QA_STOPS = ["### Question:"]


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


def cut_at_stops(text, stops, start=0):
    """Cut text at the earliest stop string found at or after `start`. Returns (text, hit)."""
    best = -1
    for s in stops:
        k = text.find(s, start)
        if k != -1 and (best == -1 or k < best):
            best = k
    return (text[:best], True) if best != -1 else (text, False)


def complete(model, tok, prompt, max_tokens=250, temperature=0.7, top_k=40, top_p=0.95,
             repetition_penalty=1.1, stop_at_doc_end=True, stops=(), qa=False):
    """Continue `prompt`. With qa=True the prompt is a question: it is wrapped in the
    Q&A template and only the answer comes back. Stops at EOS (if the tokenizer has
    it), at any of `stops`, and (unless stop_at_doc_end is False) at a document break."""
    stops = list(stops) + (QA_STOPS if qa else []) + ([DOC_SEP] if stop_at_doc_end else [])
    text_in = QA_TEMPLATE.format(q=prompt.strip()) if qa else prompt
    ids = tok.encode(text_in) or tok.encode("\n")
    n_in = len(ids)
    eos = tok.eos_id

    def should_stop(idx):                        # decode only the new tokens
        return stops and cut_at_stops(tok.decode(idx[0, n_in:].tolist()), stops)[1]

    out = model.generate(torch.tensor([ids]), max_tokens, temperature=temperature, top_k=top_k,
                         top_p=top_p, repetition_penalty=repetition_penalty, eos_id=eos,
                         should_stop=should_stop)
    new = out[0, n_in:].tolist()
    if eos is not None and eos in new:
        new = new[:new.index(eos)]
    answer, _ = cut_at_stops(tok.decode(new), stops)
    return answer.strip() if qa else tok.decode(ids) + answer


def chat_reply(model, tok, history, message, max_tokens=300, temperature=0.7, top_k=40, top_p=0.95,
               repetition_penalty=1.1, stops=(), **_):
    """One chat turn. history: the conversation so far as text. Returns (reply, new history)."""
    message = message.strip().replace("<|", "< |")
    prompt = history + f"{USER}\n{message}\n{ASSISTANT}\n"
    ids = tok.encode(prompt)
    n_in = len(ids)
    stops = [USER, ASSISTANT] + list(stops)

    def should_stop(idx):
        return cut_at_stops(tok.decode(idx[0, n_in:].tolist()), stops)[1]

    out = model.generate(torch.tensor([ids]), max_tokens, temperature=temperature, top_k=top_k,
                         top_p=top_p, repetition_penalty=repetition_penalty, eos_id=tok.eos_id,
                         should_stop=should_stop)
    new = out[0, n_in:].tolist()
    if tok.eos_id is not None and tok.eos_id in new:
        new = new[:new.index(tok.eos_id)]
    reply = cut_at_stops(tok.decode(new), stops)[0].strip()
    return reply, prompt + reply + "\n"


def chat(model, tok, s, first=None):
    if USER not in tok.specials:
        print("note: this tokenizer has no <|user|> token; chat format may not work well", file=sys.stderr)
    if first:
        print(chat_reply(model, tok, "", first, **s)[0])
        return
    print("Chat. Type a message; /new starts a new conversation, /quit exits.")
    history = ""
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
    if s.get("qa"):
        print("Q&A mode: type a question; the answer stops at <|endoftext|> or '### Question:'.")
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
    ap.add_argument("prompt", nargs="?", help="text to continue, or a question in qa format (use \\n for newlines)")
    ap.add_argument("-i", "--interactive", action="store_true")
    ap.add_argument("--temperature", "-t", type=float, default=0.7, help="0 = greedy")
    ap.add_argument("--top_k", "-k", type=int, default=40, help="0 = no top-k filtering")
    ap.add_argument("--top_p", "-p", type=float, default=0.95, help="1 = no nucleus filtering")
    ap.add_argument("--repetition_penalty", "-r", type=float, default=1.1, help="1 = off")
    ap.add_argument("--max_tokens", "-n", type=int, default=250)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no_stop", action="store_true", help="don't stop at end of document (two blank lines)")
    ap.add_argument("--stop", action="append", default=[], metavar="TEXT",
                    help='stop when the output contains TEXT, e.g. --stop "### Question:" (repeatable; \\n allowed)')
    ap.add_argument("--format", choices=["auto", "chat", "qa", "raw"], default="auto",
                    help="chat: <|user|>/<|assistant|> turns; qa: wrap the prompt as a question; raw: continue "
                         "it as is; auto (default): chat if the tokenizer has <|user|>, else qa if it has "
                         "<|endoftext|> (a fine-tuned model), else raw")
    ap.add_argument("--chat", action="store_true", help="same as --format chat")
    ap.add_argument("--out_dir", default=None, help="folder with model.pt + tokenizer.json (default: checkpoints)")
    ap.add_argument("--ckpt", default=None, help="a specific checkpoint, e.g. final.pt (default: <out_dir>/model.pt)")
    a = ap.parse_args()

    if a.seed is not None:
        torch.manual_seed(a.seed)
    model, tok, ck = load(a.ckpt, out_dir=a.out_dir)
    fmt = "chat" if a.chat else a.format
    if fmt == "auto":
        fmt = "chat" if USER in tok.specials else "qa" if tok.eos_id is not None else "raw"
    qa = fmt == "qa"
    print(f"[loaded {model.num_params() / 1e6:.2f}M-param model from step {ck['step']}, "
          f"val loss {ck['val_loss']:.3f}; {dict(chat='chat', qa='Q&A', raw='raw completion')[fmt]} format"
          f"{'; stops at ' + EOS if tok.eos_id is not None else ''}]", file=sys.stderr)
    settings = dict(max_tokens=a.max_tokens, temperature=a.temperature, top_k=a.top_k, top_p=a.top_p,
                    repetition_penalty=a.repetition_penalty, stop_at_doc_end=not a.no_stop,
                    stops=[s.replace("\\n", "\n") for s in a.stop], qa=qa)
    if fmt == "chat":
        if a.interactive or a.prompt is None:
            chat(model, tok, settings)
        else:
            for k in range(a.samples):
                if a.samples > 1:
                    print(f"===== sample {k + 1} =====")
                chat(model, tok, settings, a.prompt.replace("\\n", "\n"))
    elif a.interactive or a.prompt is None:
        interactive(model, tok, settings)
    else:
        for k in range(a.samples):
            if a.samples > 1:
                print(f"===== sample {k + 1} =====")
            print(complete(model, tok, a.prompt.replace("\\n", "\n"), **settings))
