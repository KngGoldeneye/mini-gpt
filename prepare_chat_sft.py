"""
Build the chat fine-tuning data for v5 Chat (and v5 Chat Pro):

  python prepare_chat_sft.py --download --out_dir data_chat

Writes data_chat/train.txt and data_chat/val.txt, one conversation per document (documents
are separated by two blank lines). Each reply is written as

    <|user|>
    question
    <|assistant|>
    answer
    <|endoftext|>

and multi-turn conversations repeat that pattern. train.py --loss_on assistant then learns
only the replies.

Sources (pinned Hugging Face revisions, the same ones the v5 Chat run used):
  * OpenAssistant oasst2 (English): message trees; each tree gives one conversation,
    following the top-ranked reply at each step
  * Databricks Dolly 15k: one instruction (with its context, if any) and its response
  * HuggingFaceTB everyday-conversations (llama3.1-2k train_sft): multi-turn messages

The hand-written examples from the v5 run are not included, so this data is not
byte-identical to the v5 Chat data; the sha256 printed at the end identifies this build.
Deterministic: the same downloads give the same files.
"""
import argparse, hashlib, json, os, random, urllib.request
from pathlib import Path

import pandas as pd

SOURCES = {
    "oasst2": "https://huggingface.co/datasets/OpenAssistant/oasst2/resolve/"
              "179dd21fc55192153d94adb0e0ce8f69e222bf75/data/train-00000-of-00001-88ba0162028a73fc.parquet",
    "dolly": "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/"
             "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl",
    "everyday": "https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k/resolve/"
                "14f543216b9ba42b6b951dc5bd199460d193b162/data/train_sft-00000-of-00001.parquet",
}
USER, ASSISTANT, END = "<|user|>", "<|assistant|>", "<|endoftext|>"
MAX_TURN_CHARS = 1500          # longer turns are dropped rather than cut mid-sentence
VAL_FRAC = 0.05


def fetch(name, url, cache):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (name + os.path.splitext(url)[1])
    if not path.exists():
        print(f"downloading {name} ...", flush=True)
        urllib.request.urlretrieve(url, path)
    return path


def convo_text(turns):
    """turns: list of (role, text) with role 'user' or 'assistant', alternating, starting with user."""
    parts = []
    for role, text in turns:
        if role == "user":
            parts.append(f"{USER}\n{text.strip()}\n")
        else:
            parts.append(f"{ASSISTANT}\n{text.strip()}\n{END}\n")
    return "".join(parts).rstrip("\n")


def ok(text):
    return bool(text and text.strip()) and len(text) <= MAX_TURN_CHARS and not any(
        m in text for m in (USER, ASSISTANT, END))


def from_oasst(path):
    df = pd.read_parquet(path)
    df = df[(df["lang"] == "en") & (~df["deleted"].astype(bool))]
    nodes = {r.message_id: r for r in df.itertuples(index=False)}
    children = {}
    for r in nodes.values():
        if r.parent_id in nodes:
            children.setdefault(r.parent_id, []).append(r)
    roots = [r for r in nodes.values() if r.parent_id is None or r.parent_id not in nodes]
    convos = []
    for root in roots:
        turns, node = [], root
        while node is not None:
            role = "user" if node.role == "prompter" else "assistant"
            if not ok(node.text):
                break
            turns.append((role, node.text))
            kids = sorted(children.get(node.message_id, []),
                          key=lambda k: (k.rank if pd.notna(k.rank) else 99))
            node = kids[0] if kids else None
        # keep complete user/assistant pairs, starting with the user
        while turns and turns[-1][0] == "user":
            turns.pop()
        if turns and turns[0][0] == "user" and len(turns) >= 2:
            convos.append(turns)
    return convos


def from_dolly(path):
    convos = []
    for line in open(path, encoding="utf-8"):
        rec = json.loads(line)
        q = rec["instruction"] + (("\n\n" + rec["context"]) if rec.get("context") else "")
        if ok(q) and ok(rec["response"]):
            convos.append([("user", q), ("assistant", rec["response"])])
    return convos


def from_everyday(path):
    convos = []
    for msgs in pd.read_parquet(path)["messages"]:
        turns = []
        for m in msgs:
            role = m["role"]
            if role not in ("user", "assistant") or not ok(m["content"]):
                turns = []
                break
            turns.append((role, m["content"]))
        while turns and turns[-1][0] == "user":
            turns.pop()
        if turns and turns[0][0] == "user" and len(turns) >= 2:
            convos.append(turns)
    return convos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="fetch the sources into --cache")
    ap.add_argument("--cache", default=".cache/chat_sources")
    ap.add_argument("--out_dir", default="data_chat")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cache = Path(a.cache)
    paths = {k: fetch(k, u, cache) for k, u in SOURCES.items()} if a.download else None
    if paths is None:
        paths = {k: cache / (k + (".jsonl" if k == "dolly" else ".parquet")) for k in SOURCES}

    convos, counts = [], {}
    for name, fn in (("oasst2", from_oasst), ("dolly", from_dolly), ("everyday", from_everyday)):
        got = fn(paths[name])
        counts[name] = len(got)
        convos += got

    seen, unique = set(), []
    for turns in convos:                       # drop exact duplicates
        key = convo_text(turns)
        if key not in seen:
            seen.add(key)
            unique.append(key)
    random.Random(a.seed).shuffle(unique)
    n_val = max(1, int(len(unique) * VAL_FRAC))
    val, train = unique[:n_val], unique[n_val:]

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.txt").write_text("\n\n\n".join(train) + "\n", encoding="utf-8")
    (out / "val.txt").write_text("\n\n\n".join(val) + "\n", encoding="utf-8")
    for f in ("train.txt", "val.txt"):
        digest = hashlib.sha256((out / f).read_bytes()).hexdigest()[:16]
        print(f"{f}: sha256 {digest}")
    print(f"conversations per source: {counts}")
    print(f"unique: {len(unique):,} | train {len(train):,} | val {len(val):,}")
    print(f"{(out / 'train.txt').stat().st_size / 1e6:.1f} MB train")


if __name__ == "__main__":
    main()
