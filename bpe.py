"""
A small Byte-Pair Encoding (BPE) subword tokenizer, written from scratch.

How it works:
  1. Normalise the text: fold common Unicode (curly quotes, dashes, accents,
     non-breaking spaces) to plain ASCII, so "café — it’s" reads "cafe - it's".
  2. Pre-split text into chunks (words, numbers, punctuation runs, whitespace),
     GPT-2 style, so merges never cross a word boundary. Whitespace before a
     word stays attached to it (" because"). The chat markers <|user|>,
     <|assistant|> and <|endoftext|> are always chunks of their own.
  3. Start from single characters (printable ASCII plus newline).
  4. Reserve the first merges for the chat markers, so each marker is exactly
     one token, then repeatedly merge the most frequent adjacent pair of tokens
     into a new token until the target number of merges is reached.
Encoding replays the merges in the order they were learned. Decoding just
concatenates token strings.

v5 Chat: 8,192 merges, vocabulary 8,288 (96 characters + 8,192 merged tokens).
web/gpt.js mirrors this file exactly (normalisation, pre-split pattern, merges).
"""
import heapq, json, re, unicodedata
from collections import Counter, defaultdict

SPECIALS = ["<|user|>", "<|assistant|>", "<|endoftext|>"]
WORD_PATTERN = r"""'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z_]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9_]+|\s+(?!\S)|\s+"""
BASE_CHARS = ["\n"] + [chr(i) for i in range(32, 127)]
UNK = "?"


def make_pattern(specials):
    alts = [re.escape(s) for s in specials]
    return re.compile("|".join(alts + [WORD_PATTERN]))


PATTERN = make_pattern([])                 # tokenizers saved without chat markers (v1-v3)

# Unicode -> ASCII after NFKD decomposition (accents are dropped separately).
# Keep in sync with FOLD in web/gpt.js.
FOLD = {
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'", "´": "'", "ʼ": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"', "«": '"', "»": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-", "−": "-",
    "…": "...", "•": "*", "·": "*", "×": "x", "÷": "/", "⁄": "/",
    "ß": "ss", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE", "ø": "o", "Ø": "O",
    "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "ð": "d", "þ": "th", "ı": "i",
    " ": " ", " ": " ", " ": " ", " ": " ", "　": " ",
    "​": "", "‌": "", "‍": "", "﻿": "", "­": "",
}
_FOLD_TABLE = str.maketrans(FOLD)
_COMBINING = re.compile("[̀-ͯ]")
_NON_ASCII = re.compile("[^\n\x20-\x7e]")


def fold(text):
    """Unicode -> ASCII where there is an obvious equivalent; other characters are kept."""
    if text.isascii():
        return text
    return _COMBINING.sub("", unicodedata.normalize("NFKD", text)).translate(_FOLD_TABLE)


def normalize(text):
    text = fold(text).replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ")
    return _NON_ASCII.sub(UNK, text)


def _special_merges(specials):
    """Left-to-right merges that build each special marker from its characters."""
    merges, have = [], set(BASE_CHARS)
    for s in specials:
        cur = s[0]
        for ch in s[1:]:
            if cur + ch not in have:
                merges.append((cur, ch))
                have.add(cur + ch)
            cur += ch
    return merges


class BPETokenizer:
    def __init__(self, merges=None, specials=None):
        self.merges = [tuple(m) for m in (merges or [])]
        self.specials = list(specials or [])
        self.vocab = BASE_CHARS + ["".join(m) for m in self.merges]
        self.stoi = {t: i for i, t in enumerate(self.vocab)}
        self.ranks = {m: r for r, m in enumerate(self.merges)}
        self.pattern = make_pattern(self.specials)
        self.cache = {}
        for s in self.specials:
            assert s in self.stoi, f"special marker {s!r} is not a single token"

    def __len__(self):
        return len(self.vocab)

    def special_id(self, s):
        return self.stoi[s]

    # ---------- training ----------
    @classmethod
    def train(cls, text, num_merges=8192, specials=SPECIALS, verbose=True):
        pattern = make_pattern(specials)
        chunks = Counter()
        text = normalize(text)
        step = 1 << 22                          # count chunks in slices to bound memory
        start = 0
        while start < len(text):
            end = text.find("\n", min(start + step, len(text)))
            end = len(text) if end == -1 else end + 1
            chunks.update(pattern.findall(text, start, end))
            start = end
        for s in specials:                      # markers are built by the reserved merges
            chunks.pop(s, None)
        merges = _special_merges(specials)
        words = [list(w) for w in chunks]
        freqs = list(chunks.values())
        # apply the reserved merges first (they rarely occur in ordinary text)
        reserved = {m: r for r, m in enumerate(merges)}
        for i, w in enumerate(words):
            if len(w) > 1 and any(p in reserved for p in zip(w, w[1:])):
                words[i] = cls._merge_word(w, reserved)

        pair_counts = Counter()
        where = defaultdict(set)                # pair -> indices of words containing it
        for i, (w, f) in enumerate(zip(words, freqs)):
            for p in zip(w, w[1:]):
                pair_counts[p] += f
                where[p].add(i)
        # max-heap of (-count, pair); stale entries are skipped when popped.
        # Ties go to the lexicographically smallest pair, so training is deterministic.
        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        while len(merges) < num_merges and heap:
            negc, best = heapq.heappop(heap)
            if pair_counts.get(best, 0) != -negc:
                continue                        # stale
            if -negc < 2:
                break
            merges.append(best)
            new_tok = best[0] + best[1]
            changed = set()
            for i in where.pop(best, ()):
                w, f = words[i], freqs[i]
                for p in zip(w, w[1:]):
                    pair_counts[p] -= f
                    changed.add(p)
                out, j = [], 0
                while j < len(w):
                    if j < len(w) - 1 and w[j] == best[0] and w[j + 1] == best[1]:
                        out.append(new_tok); j += 2
                    else:
                        out.append(w[j]); j += 1
                words[i] = out
                for p in zip(out, out[1:]):
                    pair_counts[p] += f
                    where[p].add(i)
                    changed.add(p)
            for p in changed:
                c = pair_counts.get(p, 0)
                if c <= 0:
                    pair_counts.pop(p, None)
                elif p != best:
                    heapq.heappush(heap, (-c, p))
            pair_counts.pop(best, None)
            if verbose and len(merges) % 500 == 0:
                print(f"  merge {len(merges)}: {new_tok!r} (freq {-negc})", flush=True)
        return cls(merges, specials)

    @staticmethod
    def _merge_word(toks, ranks):
        toks = list(toks)
        while len(toks) > 1:
            rank, k = min((ranks.get(p, 1 << 30), k) for k, p in enumerate(zip(toks, toks[1:])))
            if rank == 1 << 30:
                break
            toks[k:k + 2] = [toks[k] + toks[k + 1]]
        return toks

    # ---------- encode / decode ----------
    def _encode_chunk(self, chunk):
        ids = self.cache.get(chunk)
        if ids is None:
            ids = [self.stoi[t] for t in self._merge_word(chunk, self.ranks)]
            self.cache[chunk] = ids
        return ids

    def encode(self, text):
        ids = []
        for chunk in self.pattern.findall(normalize(text)):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def encode_array(self, text):
        """Encode a large text into a compact array('H' or 'I') without a giant Python list."""
        from array import array
        out = array("H" if len(self.vocab) < 65536 else "I")
        enc = self._encode_chunk
        for chunk in self.pattern.finditer(normalize(text)):
            out.extend(enc(chunk.group()))
        return out

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids)

    # ---------- persistence ----------
    def to_dict(self):
        d = {"type": "bpe", "base_chars": BASE_CHARS, "merges": self.merges}
        if self.specials:
            d["specials"] = self.specials
        return d

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f)

    @classmethod
    def from_dict(cls, d):
        return cls(d["merges"], d.get("specials"))

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))


if __name__ == "__main__":
    import sys, time
    text = open(sys.argv[1] if len(sys.argv) > 1 else "data/train.txt").read()
    t0 = time.time()
    tok = BPETokenizer.train(text, num_merges=int(sys.argv[2]) if len(sys.argv) > 2 else 8192)
    print(f"trained in {time.time() - t0:.1f}s, vocab size {len(tok)}")
    ids = tok.encode(text)
    assert tok.decode(ids) == normalize(text), "round-trip failed"
    print(f"{len(text):,} chars -> {len(ids):,} tokens ({len(text) / len(ids):.2f} chars/token)")
    tok.save("checkpoints/tokenizer.json")
