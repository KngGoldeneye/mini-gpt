"""
Build v5 Chat Pro's training data: the chat conversations from prepare_chat_sft.py, plus
search-grounded examples built from web/search_index.json.

  python prepare_search_sft.py --chat_dir data_chat --index web/search_index.json --out_dir data_pro

Each search example is one chat turn in exactly the format the page sends when search is on
(web/tools.js, searchPrompt): the question, three numbered passages (the right article and two
random ones) and an answer that is the first sentence of the right article:

    <|user|>
    Use these sources to answer.
    [1] Canberra: Canberra is the capital city of Australia. ...
    [2] ...
    [3] ...

    Question: What is Canberra?
    <|assistant|>
    Canberra is the capital city of Australia.
    <|endoftext|>

The model learns to answer from the passage it is given. Writes data_pro/train.txt and
val.txt; train.py --loss_on assistant learns only the replies.
"""
import argparse, json, random
from pathlib import Path

from prepare_search_index import SENT

SEARCH_PREFIX = "Use these sources to answer."
QUESTIONS = ["What is {t}?", "Tell me about {t}.", "Who or what is {t}?"]


def first_sentence(x):
    return SENT.split(x.strip())[0].strip()


def example(rng, docs, i):
    d = docs[i]
    answer = first_sentence(d["x"])
    if len(answer) < 20:
        return None
    others = rng.sample([j for j in range(len(docs)) if j != i], 2)
    hits = [d] + [docs[j] for j in others]
    rng.shuffle(hits)
    sources = "\n".join(f"[{k + 1}] {h['t']}: {h['x']}" for k, h in enumerate(hits))
    question = rng.choice(QUESTIONS).format(t=d["t"])
    user = f"{SEARCH_PREFIX}\n{sources}\n\nQuestion: {question}"
    return f"<|user|>\n{user}\n<|assistant|>\n{answer}\n<|endoftext|>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chat_dir", default="data_chat")
    ap.add_argument("--index", default="web/search_index.json.gz")
    ap.add_argument("--out_dir", default="data_pro")
    ap.add_argument("--n", type=int, default=4000, help="search examples")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import gzip
    raw = Path(a.index).read_bytes()
    if a.index.endswith(".gz"):
        raw = gzip.decompress(raw)
    docs = json.loads(raw.decode("utf-8"))["docs"]
    rng = random.Random(a.seed)
    picks = rng.sample(range(len(docs)), min(a.n, len(docs)))
    search = [e for e in (example(rng, docs, i) for i in picks) if e]
    rng.shuffle(search)
    n_val = max(1, len(search) // 20)
    s_val, s_train = search[:n_val], search[n_val:]

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    chat = {f: (Path(a.chat_dir) / f).read_text(encoding="utf-8").split("\n\n\n") for f in ("train.txt", "val.txt")}
    train = chat["train.txt"] + s_train
    val = chat["val.txt"] + s_val
    rng.shuffle(train)
    (out / "train.txt").write_text("\n\n\n".join(x.strip("\n") for x in train) + "\n", encoding="utf-8")
    (out / "val.txt").write_text("\n\n\n".join(x.strip("\n") for x in val) + "\n", encoding="utf-8")
    print(f"search examples: train {len(s_train):,} | val {len(s_val):,}")
    print(f"chat conversations: train {len(chat['train.txt']):,} | val {len(chat['val.txt']):,}")
    print(f"wrote {out}/train.txt and val.txt")


if __name__ == "__main__":
    main()
