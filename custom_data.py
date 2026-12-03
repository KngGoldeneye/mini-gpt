"""
Custom dataset folders for --data_dir, such as the bundles miniGPT Studio
(https://github.com/KngGoldeneye/mini-trainer) exports.

A dataset folder holds:

  train.txt       required. Plain text; documents separated by two blank lines.
  val.txt         recommended. If it is missing or empty, the last ~5% of the
                  documents in train.txt are held out for validation instead.
  tokenizer.json  optional. A tokenizer to reuse instead of training a new one
                  (any mini-gpt tokenizer.json, e.g. one from an earlier run).
  manifest.json   optional. miniGPT Studio's build report; its name, mode and
                  document counts are printed, and its SHA-256 sums are checked.

Files are read as UTF-8 (a BOM and Windows line endings are fine), so folders
built on Windows load the same everywhere. Text may use the chat markers
<|user|>, <|assistant|> and <|endoftext|>; train.py keeps each one as a single
token. This module is the same file on the main, v4 and v5 branches.
"""
import hashlib, json, os

USER, ASSISTANT, END = "<|user|>", "<|assistant|>", "<|endoftext|>"
CHAT_MARKERS = (USER, ASSISTANT, END)
DOC_SEP = "\n\n\n"
STOP_FILE = ".stop"        # miniGPT Studio's "pause": train.py saves last.pt and exits


def read_text(path):
    """A text file as str: UTF-8 (undecodable bytes become U+FFFD), BOM dropped, newlines = \\n."""
    with open(path, encoding="utf-8", errors="replace", newline=None) as f:
        return f.read().lstrip("﻿")


def _holdout(text, frac):
    """Split text into (train, val) at a document boundary, or at a line if it is one document."""
    docs = [d for d in text.split(DOC_SEP) if d.strip()]
    if len(docs) >= 2:
        n_val = max(1, round(len(docs) * frac))
        return DOC_SEP.join(docs[:-n_val]) + "\n", DOC_SEP.join(docs[-n_val:]) + "\n"
    cut = text.rfind("\n", 0, int(len(text) * (1 - frac)))
    cut = cut if cut > 0 else int(len(text) * (1 - frac))
    return text[:cut], text[cut:]


def load_splits(data_dir, val_frac=0.05):
    """(train_text, val_text) from a dataset folder, with a readable error if it can't be used."""
    tr, va = os.path.join(data_dir, "train.txt"), os.path.join(data_dir, "val.txt")
    if not os.path.isfile(tr):
        raise SystemExit(f"no train.txt in {data_dir}\n  --data_dir must be a folder with train.txt and "
                         f"val.txt (e.g. a dataset exported by miniGPT Studio, unzipped), "
                         f"or run prepare_data.py to build the default one")
    train = read_text(tr)
    if not train.strip():
        raise SystemExit(f"{tr} is empty")
    val = read_text(va) if os.path.isfile(va) else ""
    if not val.strip():
        train, val = _holdout(train, val_frac)
        why = "is empty" if os.path.isfile(va) else "is missing"
        print(f"note: {va} {why}; holding out the last {val_frac:.0%} of train.txt for validation")
    return train, val


def describe(data_dir):
    """Print what manifest.json says about the folder and check its SHA-256 sums. Never fails."""
    mf = os.path.join(data_dir, "manifest.json")
    try:
        with open(mf, encoding="utf-8") as f:
            m = json.load(f)
    except (OSError, ValueError):
        return
    if not isinstance(m, dict):
        return
    bits = [f"{m[k]} {k.replace('_', ' ')}" for k in ("train_docs", "val_docs") if m.get(k)]
    print(f"dataset: {m.get('name', os.path.basename(data_dir.rstrip(os.sep)))!r}"
          f"{' (' + str(m['mode']) + ')' if m.get('mode') else ''}{' | ' + ', '.join(bits) if bits else ''}"
          f"{' | built ' + str(m['created_at']) if m.get('created_at') else ''}")
    for fn, want in (m.get("sha256") or {}).items():
        p = os.path.join(data_dir, fn)
        if isinstance(want, str) and os.path.isfile(p):
            with open(p, "rb") as f:
                if hashlib.sha256(f.read()).hexdigest() != want.lower():
                    print(f"warning: {fn} does not match the SHA-256 in manifest.json "
                          f"(edited, or not fully copied/unzipped?)")


def markers_in(*texts):
    """The chat markers that occur in any of the texts, in CHAT_MARKERS order."""
    return [m for m in CHAT_MARKERS if any(m in t for t in texts)]


def assistant_mask(ids, asst_id, end_id):
    """Bool list, one per token: True for tokens inside an assistant reply, counting the
    <|endoftext|> that ends it. The <|assistant|> marker itself is False. Used with
    train.py --loss_on assistant, so only the replies are learned."""
    mask, inside = [False] * len(ids), False
    for j, t in enumerate(ids):
        if t == asst_id:
            inside = True
        elif t == end_id:
            mask[j] = inside
            inside = False
        else:
            mask[j] = inside
    return mask


def strip_markers(text, markers):
    """Text with the markers replaced by newlines, for learning BPE merges around them."""
    for m in markers:
        text = text.replace(m, "\n")
    return text


def find_tokenizer(data_dir, explicit=None):
    """Path of a tokenizer.json to reuse: --tokenizer (a file or a folder holding one), else
    <data_dir>/tokenizer.json if it exists, else None."""
    if explicit:
        p = os.path.expanduser(explicit)
        p = os.path.join(p, "tokenizer.json") if os.path.isdir(p) else p
        if not os.path.isfile(p):
            raise SystemExit(f"--tokenizer: {p} not found")
        return p
    p = os.path.join(data_dir, "tokenizer.json")
    return p if os.path.isfile(p) else None


def check_lengths(n_train, n_val, block_size):
    """Exit with advice if either split is too short for one block_size window."""
    for name, n in (("train.txt", n_train), ("val.txt", n_val)):
        if n <= block_size + 1:
            raise SystemExit(f"{name} is only {n:,} tokens; it needs more than {block_size + 1:,} for "
                             f"--block_size {block_size}. Add more text or lower --block_size.")


def eval_starts(n_val, block_size, want):
    """Evenly spaced start positions of up to `want` validation windows of block_size + 1 tokens."""
    last = n_val - block_size - 1                  # last valid start
    n = max(1, min(want, last + 1))
    if n == 1:
        return [0]
    return [round(k * last / (n - 1)) for k in range(n)]


def stop_requested(out_dir):
    """True (and the request is cleared) if <out_dir>/.stop exists."""
    p = os.path.join(out_dir, STOP_FILE)
    if not os.path.exists(p):
        return False
    try:
        os.remove(p)
    except OSError:
        pass
    return True


def clear_stop(out_dir):
    """Remove a stale .stop left from an earlier pause, so a new run doesn't stop at once."""
    stop_requested(out_dir)
