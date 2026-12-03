"""
Build the search index the chat page searches:

  python prepare_search_index.py --out web/search_index.json.gz

Source: Simple English Wikipedia (wikimedia/wikipedia, 20231101.simple), the same encyclopedia
text the v5 Chat models were pre-trained on. Each article contributes its opening sentences
(about 380 characters).

Every usable article is kept except the very unimportant ones: stubs shorter than --min_chars,
"List of ..." pages, and disambiguation pages. Pass --n to keep a random sample instead.
A .gz output is gzip-compressed; the page reads it directly (web/tools.js).

Needs the `datasets` package (pip install datasets) and access to huggingface.co.
Deterministic: the same arguments give the same file.
"""
import argparse, gzip, json, random, re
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


def unimportant(title, text):
    """Namespaces, list pages and disambiguation pages carry no answers worth searching."""
    if ":" in title or title.startswith("List of"):
        return True
    if "(disambiguation)" in title.lower() or "may refer to" in text[:300]:
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="web/search_index.json.gz")
    ap.add_argument("--n", type=int, default=0, help="articles to keep at random (0 = all usable)")
    ap.add_argument("--min_chars", type=int, default=500, help="skip stubs shorter than this")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset("wikimedia/wikipedia", "20231101.simple", split="train")
    pool = []
    for row in ds:
        title, text = row["title"], row["text"]
        if len(text) < a.min_chars or unimportant(title, text):
            continue
        x = lead(text)
        if len(x) >= 80:
            pool.append({"t": title, "x": x})
    print(f"usable articles: {len(pool):,}")
    if a.n:
        random.Random(a.seed).shuffle(pool)
        pool = pool[:a.n]
    docs = sorted(pool, key=lambda d: d["t"])

    payload = json.dumps({"source": "wikimedia/wikipedia 20231101.simple (CC BY-SA 3.0)",
                          "docs": docs}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".gz":
        with gzip.open(out, "wb", compresslevel=9) as f:
            f.write(payload)
    else:
        out.write_bytes(payload)
    print(f"wrote {out}: {len(docs):,} articles, {out.stat().st_size / 1e6:.2f} MB "
          f"({len(payload) / 1e6:.1f} MB before compression)")


if __name__ == "__main__":
    main()
