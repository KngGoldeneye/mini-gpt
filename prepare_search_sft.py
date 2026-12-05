"""
Build v5 Chat Pro's training data: the chat conversations from prepare_chat_sft.py, plus
search-grounded examples built from web/search_index.json.gz.

  python prepare_search_sft.py --chat_dir data_chat --index web/search_index.json.gz --out_dir data_pro --hard

Each search example is one chat turn in exactly the format the page sends when search is on
(web/tools.js, searchPrompt): the question, three numbered passages (the right article and two
others) and an answer that is the first sentence of the right article:

    <|user|>
    Use these sources to answer.
    [1] Canberra: Canberra is the capital city of Australia. ...
    [2] ...
    [3] ...

    Question: What is Canberra?
    <|assistant|>
    Canberra is the capital city of Australia.
    <|endoftext|>

--hard picks the two other passages from the articles that rank highest for the article's
title (the same BM25 ranking the page uses), so the model has to choose the right passage
among similar ones. Without it the two others are random articles, which is easier.

The model learns to answer from the passage it is given. Writes data_pro/train.txt and
val.txt; train.py --loss_on assistant learns only the replies.
"""
import argparse, gzip, json, math, random, re
from pathlib import Path

from prepare_search_index import SENT

SEARCH_PREFIX = "Use these sources to answer."
QUESTIONS = ["What is {t}?", "Tell me about {t}.", "Who or what is {t}?"]
# the same stopwords and tokenizer as web/tools.js
STOP = set(("a an and are as at be by can do does for from how i in is it me of on or tell that the this "
            "to was what when where which who why with you your about").split(" "))


def tokenize(s):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]


def first_sentence(x):
    return SENT.split(x.strip())[0].strip()


class BM25:
    """The page's ranking (web/tools.js): title and first sentence count twice."""

    def __init__(self, docs):
        self.N = len(docs)
        self.len = [0] * self.N
        self.post = {}
        for i, d in enumerate(docs):
            first = first_sentence(d["x"])
            toks = tokenize(f"{d['t']} {d['t']} {first} {first} {d['x']}")
            self.len[i] = len(toks)
            tf = {}
            for w in toks:
                tf[w] = tf.get(w, 0) + 1
            for w, c in tf.items():
                self.post.setdefault(w, []).append((i, c))
        self.avg = sum(self.len) / max(1, self.N)

    def top(self, query, k):
        scores = {}
        for w in set(tokenize(query)):
            plist = self.post.get(w)
            if not plist:
                continue
            idf = math.log(1 + (self.N - len(plist) + 0.5) / (len(plist) + 0.5))
            for i, c in plist:
                s = idf * c * 2.2 / (c + 1.2 * (1 - 0.75 + 0.75 * self.len[i] / self.avg))
                scores[i] = scores.get(i, 0) + s
        return sorted(scores, key=lambda i: -scores[i])[:k]


def example(rng, docs, i, bm25=None, question_hard=False):
    d = docs[i]
    answer = first_sentence(d["x"])
    if len(answer) < 20:
        return None
    question = rng.choice(QUESTIONS).format(t=d["t"])
    if question_hard:                       # the others are what the page would retrieve for this very question
        near = [j for j in bm25.top(question, 12) if j != i and docs[j]["t"] != d["t"]]
        others = rng.sample(near[:6], 2) if len(near) >= 6 else rng.sample(near, min(2, len(near)))
        while len(others) < 2:
            j = rng.randrange(len(docs))
            if j != i and j not in others:
                others.append(j)
    elif bm25 is not None:                  # hard: the others rank high for the title, too
        near = [j for j in bm25.top(d["t"], 12) if j != i and docs[j]["t"] != d["t"]]
        others = rng.sample(near[:6], 2) if len(near) >= 6 else rng.sample(near, min(2, len(near)))
        while len(others) < 2:
            j = rng.randrange(len(docs))
            if j != i and j not in others:
                others.append(j)
    else:
        others = rng.sample([j for j in range(len(docs)) if j != i], 2)
    hits = [d] + [docs[j] for j in others]
    rng.shuffle(hits)
    sources = "\n".join(f"[{k + 1}] {h['t']}: {h['x']}" for k, h in enumerate(hits))
    user = f"{SEARCH_PREFIX}\n{sources}\n\nQuestion: {question}"
    return f"<|user|>\n{user}\n<|assistant|>\n{answer}\n<|endoftext|>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chat_dir", default="data_chat")
    ap.add_argument("--index", default="web/search_index.json.gz")
    ap.add_argument("--out_dir", default="data_pro")
    ap.add_argument("--n", type=int, default=12000, help="search examples")
    ap.add_argument("--hard", action="store_true", help="pick the other passages from close matches")
    ap.add_argument("--question_hard", action="store_true",
                    help="pick the other passages the page would retrieve for the question (use this, not --hard)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    raw = Path(a.index).read_bytes()
    if a.index.endswith(".gz"):
        raw = gzip.decompress(raw)
    docs = json.loads(raw.decode("utf-8"))["docs"]
    rng = random.Random(a.seed)
    bm25 = BM25(docs) if (a.hard or a.question_hard) else None
    kind = "question-retrieved negatives" if a.question_hard else ("hard negatives" if a.hard else "random negatives")
    print(f"index: {len(docs):,} articles | {kind}", flush=True)
    picks = rng.sample(range(len(docs)), min(a.n, len(docs)))
    search = [e for e in (example(rng, docs, i, bm25, a.question_hard) for i in picks) if e]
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
