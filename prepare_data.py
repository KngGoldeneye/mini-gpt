"""
Build the v5 general English pre-training corpus (~110 MB, de-duplicated, no
code) from pinned, permissively licensed sources, in one command:

  python prepare_data.py --download

That fetches anything missing into a source cache (default .cache/v5_sources,
or --sources DIR / MINI_GPT_SOURCES), verifies every file's SHA-256, then writes
train.txt, val.txt and manifest.json to data/ (or --data_dir / MINI_GPT_DATA_DIR).
Every source is a file pinned to an exact Hugging Face dataset commit, so the
build is byte-for-byte reproducible; the script checks the output hashes too.

  Encyclopedic  Simple English Wikipedia, 2023-11-01 dump     CC-BY-SA 3.0 / GFDL   ~52 MB
  Explanations  Cosmopedia-100k: stories, how-to guides and    Apache-2.0            ~28 MB
  & stories     everyday explanations (code and maths removed)
  Conversation  SODA: natural two-person everyday dialogues    CC-BY-4.0             ~30 MB
                (the narrative that sets the scene, then the
                lines, "Name: what they said")

Text is folded to plain ASCII (curly quotes, dashes, accents), tables, reference
lists and markup are dropped, and documents are de-duplicated. Documents are
separated by "\\n<|endoftext|>\\n", the same end marker the chat fine-tune uses.
Validation is whole held-out documents (2% from every source), so validation
loss measures generalisation, not memorisation.

The chat fine-tuning data is built separately by prepare_chat_sft.py.

  python prepare_data.py --notices    # regenerate THIRD_PARTY_NOTICES_V5.md
"""
import argparse, ast, hashlib, json, os, random, re, sys, time, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import fold                                      # noqa: E402

END = "<|endoftext|>"
SEP = "\n" + END + "\n"          # written after every document
VAL_FRACTION = 0.02
HF = "https://huggingface.co/datasets"

# ---------------------------------------------------------------- pinned sources
# name: (dataset repo, commit, file in the repo, sha256, size in bytes, licence, role)
SOURCES = {
    "simplewiki": ("wikimedia/wikipedia", "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
                   "20231101.simple/train-00000-of-00001.parquet",
                   "31bded16768a47c286becd292079122f5d7d4397a17b87d4250a00ccd581e6f0", 156885218,
                   "CC-BY-SA-3.0 and GFDL", "pretrain"),
    "cosmopedia": ("HuggingFaceTB/cosmopedia-100k", "8fdb6dada238c1d46dd8cf61da2fb4f9c36f654d",
                   "data/train-00000-of-00002.parquet",
                   "fe285ca4164b581ccd268962027c7d100c2d2df35dab41784c8f92d08c51dce7", 153421593,
                   "Apache-2.0", "pretrain"),
    "soda": ("allenai/soda", "fdc848ab0183208ea7808206c91c724414d0a071", "test.parquet",
             "edd0a57b460fa7faa3782b332327f3a4bc9681dcaaec88e77727c47fd5870180", 84204550,
             "CC-BY-4.0", "pretrain"),
    # chat fine-tuning sources (used by prepare_chat_sft.py)
    "everyday": ("HuggingFaceTB/everyday-conversations-llama3.1-2k", "14f543216b9ba42b6b951dc5bd199460d193b162",
                 "data/train_sft-00000-of-00001.parquet",
                 "4750214d12b4b92d07fca953e0b5cc59e313c575282d08b605c639aa87531daa", 2050609,
                 "Apache-2.0", "sft"),
    "oasst2": ("OpenAssistant/oasst2", "179dd21fc55192153d94adb0e0ce8f69e222bf75",
               "data/train-00000-of-00001-88ba0162028a73fc.parquet",
               "9638227b41b0a4fb69afa5d5c4b52e3fb6abfd56c9870d81bae32c9981e769b1", 63494018,
               "Apache-2.0", "sft"),
    "dolly": ("databricks/databricks-dolly-15k", "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a",
              "databricks-dolly-15k.jsonl",
              "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec", 13085339,
              "CC-BY-SA-3.0", "sft"),
}
DESCRIPTIONS = {
    "simplewiki": "Simple English Wikipedia articles (2023-11-01 dump), via the wikimedia/wikipedia dataset",
    "cosmopedia": "Cosmopedia-100k synthetic stories, how-to guides and explanations (Hugging Face)",
    "soda": "SODA: million-scale dialogue distillation with social commonsense contextualization (Allen AI)",
    "everyday": "Everyday multi-turn conversations (Hugging Face SmolLM team)",
    "oasst2": "OpenAssistant Conversations 2 (LAION / OpenAssistant contributors)",
    "dolly": "databricks-dolly-15k instruction/response pairs (Databricks employees)",
}

# characters of training text per source (validation is VAL_FRACTION on top)
TARGETS = {"simplewiki": 52_000_000, "cosmopedia": 28_000_000, "soda": 30_000_000}

# sha256 (first 16 hex digits) of the outputs of a correct build
EXPECTED = {"train.txt": "1323c6fbae5a5e5a", "val.txt": "cd12530c9baa0cdc"}


def log(*a):
    print(*a, flush=True)


def source_url(name):
    repo, rev, path = SOURCES[name][:3]
    return f"{HF}/{repo}/resolve/{rev}/{path}"


def source_path(cache, name):
    return os.path.join(cache, name + os.path.splitext(SOURCES[name][2])[1])


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(cache, name, download=True):
    """Return the verified local path of a source, downloading it if allowed."""
    path, want = source_path(cache, name), SOURCES[name][3]
    if os.path.exists(path):
        if sha256_file(path) == want:
            return path
        log(f"{name}: cached file has the wrong SHA-256, fetching again")
        os.remove(path)
    if not download:
        raise SystemExit(f"{name}: missing from {cache}; run with --download")
    os.makedirs(cache, exist_ok=True)
    url, tmp = source_url(name), path + ".part"
    log(f"{name}: downloading {SOURCES[name][4] / 1e6:.0f} MB from {url}")
    h = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        for block in iter(lambda: r.read(1 << 20), b""):
            h.update(block)
            f.write(block)
    if h.hexdigest() != want:
        os.remove(tmp)
        raise SystemExit(f"{name}: SHA-256 mismatch (got {h.hexdigest()}, expected {want})")
    os.replace(tmp, path)
    return path


def read_parquet(path, columns):
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise SystemExit("reading the sources needs pyarrow: pip install pyarrow (pre-installed on Colab)")
    return pq.read_table(path, columns=columns).to_pylist()


# ---------------------------------------------------------------- cleaning
_UNFOLDABLE = re.compile(r"[^\n\x20-\x7e]")
_SPACES = re.compile(r"[ \t]+")
_BLANKS = re.compile(r"\n{3,}")
CODE_HINTS = re.compile(r"```|\bdef \w+\(|#include|\bimport \w|public static|console\.log|</?\w+>|\{\s*$|;\s*$"
                        r"|\$\$|\\\(|\\\[|\\frac|\\begin", re.M)


def ascii_text(text, max_dropped=0.01):
    """Fold to ASCII and drop what can't be folded. None if too much was dropped."""
    text = fold(text).replace("\r\n", "\n").replace("\r", "\n")
    n = len(text)
    text = _UNFOLDABLE.sub("", text)
    if n and (n - len(text)) / n > max_dropped:
        return None
    text = text.replace("<|", "< |")              # never let source text fake a chat marker
    text = "\n".join(_SPACES.sub(" ", l).strip() for l in text.split("\n"))
    return _BLANKS.sub("\n\n", text).strip()


WIKI_END = {"references", "other websites", "related pages", "notes", "sources", "further reading",
            "gallery", "footnotes", "external links", "bibliography", "see also", "notes and references"}
WIKI_SKIP_SECTIONS = {"discography", "filmography", "track listing", "cast", "statistics", "election results",
                      "club career statistics", "career statistics", "awards", "honours", "awards and nominations",
                      "selected filmography", "works", "publications", "squad", "results", "medal table"}


def clean_wiki(text):
    out, skipping = [], False
    for line in text.split("\n"):
        s = line.strip()
        key = s.lower().rstrip(":")
        if key in WIKI_END:
            break
        if key in WIKI_SKIP_SECTIONS:
            skipping = True
            continue
        if skipping:
            if s and len(s) < 40 and not s.endswith(".") and not s[0].isdigit():
                skipping = False           # next section heading
            else:
                continue
        if s.startswith(("|", "{|", "!", "*", "#")) or "|" in s:
            continue                      # table rows, wiki lists
        s = re.sub(r"\(\s*[;,]\s*", "(", s)
        s = re.sub(r"\(\s*\)", "", s).replace(" ,", ",").replace(" .", ".")
        out.append(s)
    # drop trailing short lines (headings with nothing after them)
    while out and len(out[-1]) < 40:
        out.pop()
    return "\n".join(out)


def simplewiki_docs(path):
    for row in read_parquet(path, ["title", "text"]):
        text = row["text"]
        if "may refer to" in text[:300] or row["title"].startswith(("List of", "Lists of")):
            continue
        text = ascii_text(clean_wiki(text))
        if not text or len(text) < 800:
            continue                      # stubs
        yield row["title"], text


COSMO_FORMATS = {"story_children", "story_life_lessons", "story_morality", "story_reddit", "story_forums",
                 "wikihow", "textbook_narrative_tone", "textbook_narrative", "blogpost", "educational_piece"}
COSMO_SKIP_SEEDS = {"auto_math_text", "openhermes2.5"}


def clean_markdown(text):
    lines = []
    for line in text.split("\n"):
        line = re.sub(r"^\s{0,3}#{1,6}\s*", "", line)          # headings -> plain lines
        line = re.sub(r"\*\*(.+?)\*\*|__(.+?)__", lambda m: m.group(1) or m.group(2), line)
        line = re.sub(r"(?<!\w)\*(\S.*?\S|\S)\*(?!\w)", r"\1", line)
        lines.append(line)
    return "\n".join(lines)


def cosmopedia_docs(path):
    for i, row in enumerate(read_parquet(path, ["text", "format", "audience", "seed_data"])):
        if row["format"] not in COSMO_FORMATS or row["seed_data"] in COSMO_SKIP_SEEDS:
            continue
        if row["format"] == "educational_piece" and row["audience"] != "general":
            continue
        text = row["text"]
        if CODE_HINTS.search(text):
            continue
        text = ascii_text(clean_markdown(text))
        if not text or len(text) < 600:
            continue
        yield f"cosmopedia-{i}", text


def soda_docs(path):
    for row in read_parquet(path, ["narrative", "dialogue", "speakers", "original_index"]):
        lines, speakers = row["dialogue"], row["speakers"]
        if isinstance(lines, str):
            lines, speakers = ast.literal_eval(lines), ast.literal_eval(speakers)
        if len(lines) < 4 or len(lines) != len(speakers) or len(set(speakers)) != 2:
            continue
        turns = [f"{s.strip()}: {l.strip()}" for s, l in zip(speakers, lines)]
        text = ascii_text(row["narrative"].strip() + "\n\n" + "\n".join(turns))
        if not text or CODE_HINTS.search(text):
            continue
        yield f"soda-{row['original_index']}", text


COLLECT = {"simplewiki": simplewiki_docs, "cosmopedia": cosmopedia_docs, "soda": soda_docs}


def fingerprint(text):
    return hashlib.sha1(re.sub(r"\W+", "", text.lower()).encode()).digest()


def build(cache, out_dir, download):
    seen, train, val, manifest = set(), [], [], {"sources": {}}
    for name, target in TARGETS.items():
        path = fetch(cache, name, download)
        docs = []
        for key, text in COLLECT[name](path):
            fp = fingerprint(text)
            if fp not in seen:
                seen.add(fp)
                docs.append((key, text))
        docs.sort(key=lambda kv: kv[0])                  # independent of file row order
        random.Random(f"v5-{name}").shuffle(docs)
        v_target, used_v, used_t, n_v, n_t = target * VAL_FRACTION, 0, 0, 0, 0
        for key, text in docs:
            if used_v < v_target:
                val.append(text); used_v += len(text); n_v += 1
            elif used_t < target:
                train.append(text); used_t += len(text); n_t += 1
            else:
                break
        repo, rev, file, sha, _, licence, _ = SOURCES[name]
        manifest["sources"][name] = {"repo": repo, "revision": rev, "file": file, "sha256": sha,
                                     "licence": licence, "available_docs": len(docs),
                                     "train_docs": n_t, "train_chars": used_t, "val_docs": n_v, "val_chars": used_v}
        log(f"{name:11s} {len(docs):7,} usable docs -> train {n_t:6,} docs {used_t / 1e6:5.1f} MB | "
            f"val {n_v:5,} docs {used_v / 1e6:4.2f} MB  ({licence})")
    rng = random.Random(1234)
    rng.shuffle(train)
    rng.shuffle(val)
    os.makedirs(out_dir, exist_ok=True)
    hashes = {}
    for fname, docs in (("train.txt", train), ("val.txt", val)):
        text = "".join(d + SEP for d in docs)
        assert text.isascii()
        with open(os.path.join(out_dir, fname), "w", newline="\n") as f:
            f.write(text)
        hashes[fname] = hashlib.sha256(text.encode()).hexdigest()
        manifest[fname] = {"docs": len(docs), "chars": len(text), "sha256": hashes[fname]}
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    log(f"train: {len(train):,} docs, {manifest['train.txt']['chars']:,} chars | "
        f"val: {len(val):,} docs, {manifest['val.txt']['chars']:,} chars")
    log(f"sha256: train.txt {hashes['train.txt'][:16]}, val.txt {hashes['val.txt'][:16]}")
    ok = all(EXPECTED[f] in (None, hashes[f][:16]) for f in EXPECTED)
    if all(EXPECTED.values()):
        log("verified: identical to the reference build" if ok else
            f"WARNING: output differs from the reference build (expected train.txt {EXPECTED['train.txt']}, "
            f"val.txt {EXPECTED['val.txt']})")
    return ok


def write_notices(path):
    out = ["# Third-party data used by mini-gpt v5 Chat", "",
           "The v5 training text is built from the datasets below by `prepare_data.py` (pre-training)",
           "and `prepare_chat_sft.py` (chat fine-tuning). Each file is pinned to a Hugging Face dataset",
           "commit and checked against its SHA-256. The text was cleaned (folded to ASCII, markup and",
           "tables removed, filtered, de-duplicated) and, for the chat data, reformatted with",
           "`<|user|>` / `<|assistant|>` / `<|endoftext|>` markers. Model weights trained on this text",
           "are distributed with this attribution.", ""]
    for name, (repo, rev, file, sha, size, licence, role) in SOURCES.items():
        out += [f"## {DESCRIPTIONS[name]}", "",
                f"- Used for: {'pre-training corpus' if role == 'pretrain' else 'chat fine-tuning (SFT)'}",
                f"- Source: https://huggingface.co/datasets/{repo} (commit `{rev}`)",
                f"- File: `{file}` ({size / 1e6:.1f} MB, SHA-256 `{sha}`)",
                f"- Licence: {licence}", ""]
    out += ["## Hand-written conversations", "",
            "- `prepare_chat_sft.py` also contains a small set of conversations written for this",
            "  project (greetings, identity, small talk, the web demo's starter prompts). They are",
            "  part of this repository and share its licence.", ""]
    with open(path, "w") as f:
        f.write("\n".join(out))
    log(f"wrote {path}")


def default_cache(arg=None):
    import runtime
    return os.path.abspath(arg or os.environ.get("MINI_GPT_SOURCES")
                           or os.path.join(runtime.REPO, ".cache", "v5_sources"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="fetch missing sources before building")
    ap.add_argument("--sources", default=None, help="source cache (default .cache/v5_sources or MINI_GPT_SOURCES)")
    ap.add_argument("--data_dir", default=None, help="output folder (default data/ or MINI_GPT_DATA_DIR)")
    ap.add_argument("--notices", action="store_true", help="write THIRD_PARTY_NOTICES_V5.md and exit")
    a = ap.parse_args()
    import runtime
    if a.notices:
        write_notices(os.path.join(runtime.REPO, "THIRD_PARTY_NOTICES_V5.md"))
        sys.exit(0)
    t0 = time.time()
    ok = build(default_cache(a.sources), runtime.data_dir(a.data_dir), a.download)
    log(f"done in {time.time() - t0:.0f}s")
    sys.exit(0 if ok else 1)
