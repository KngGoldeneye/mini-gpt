"""
Build the search index the chat page searches (web/search_index.json):

  python prepare_search_index.py --out web/search_index.json

Source: Simple English Wikipedia (wikimedia/wikipedia, 20231101.simple), the same encyclopedia
text the v5 Chat models were pre-trained on. Each article contributes its opening sentences
(about 380 characters), so the index stays a few MB and loads quickly in the browser.

Needs the `datasets` package (pip install datasets) and access to huggingface.co.
Deterministic: the same --seed and --n give the same file.
"""
import argparse, json, random, re
from pathlib import Path

SENT = re.compile(r"(?<=[.!?])\s+")
CAP = 380                                  # characters of opening text kept per article


def lead(text):
    """The article's opening sentences, whole, up to about CAP characters."""
    out = ""
    for sent in SENT.split(text.strip()):
        if out and len(out) + 1 + len(sent) > CAP:
            break
        out = (out + " " + sent).strip()
        if len(out) >= CAP // 2:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="web/search_index.json")
    ap.add_argument("--n", type=int, default=12000, help="articles to keep")
    ap.add_argument("--min_chars", type=int, default=700, help="skip stubs shorter than this")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset("wikimedia/wikipedia", "20231101.simple", split="train")
    pool = []
    for row in ds:
        title, text = row["title"], row["text"]
        if ":" in title or len(text) < a.min_chars:         # skip namespaces and stubs
            continue
        x = lead(text)
        if len(x) >= 80:
            pool.append({"t": title, "x": x})
    print(f"articles with usable openings: {len(pool):,}")
    random.Random(a.seed).shuffle(pool)
    docs = pool[:a.n]
    docs.sort(key=lambda d: d["t"])

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"source": "wikimedia/wikipedia 20231101.simple (CC BY-SA 3.0)",
                               "docs": docs}, ensure_ascii=False, separators=(",", ":")),
                   encoding="utf-8")
    print(f"wrote {out}: {len(docs):,} articles, {out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
