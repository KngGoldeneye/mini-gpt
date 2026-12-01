"""
Build the training corpus (~6 MB, de-duplicated): clean Python code plus
explanatory and essay prose.

  Code : TheAlgorithms/Python (MIT): algorithms and data structures with
         docstrings and doctests, from every topic folder.
         Python's standard library source (PSF licence): real-world, production
         Python, read from the local Python installation.
  Prose: Python's official documentation (PSF licence): the tutorial, how-to
         guides, FAQ, language reference and library reference, all clear
         explanatory writing.
         Python Enhancement Proposals (public domain / CC0): long-form design
         essays that argue for a change and explain the reasoning.
  reStructuredText markup is stripped so only clean paragraphs, headings and
  lists remain.

Usage:
  git clone --depth 1 https://github.com/TheAlgorithms/Python algos
  git clone --depth 1 https://github.com/python/peps peps
  git clone --depth 1 --filter=blob:none --sparse https://github.com/python/cpython
  (cd cpython && git sparse-checkout set Doc/tutorial Doc/howto Doc/faq Doc/library Doc/reference)
  python prepare_data.py algos peps/peps cpython/Doc [path/to/python/Lib]
  (the standard library path defaults to the running Python's own)

Writes train.txt and val.txt to data/ (or MINI_GPT_DATA_DIR). Validation uses whole held-out
documents, so val loss measures generalisation, not memorisation.
"""
import glob, os, random, re, sys, textwrap

random.seed(42)
SEP = "\n\n\n"  # document separator: two blank lines
SKIP_CODE_DIRS = {"web_programming", "scripts", ".github", "docs", "file_transfer"}
SKIP_STDLIB = {"test", "tests", "idlelib", "lib2to3", "site-packages", "dist-packages", "encodings",
               "pydoc_data", "ensurepip", "__pycache__", "tkinter", "turtledemo", "_pyrepl"}
# Target size per source, in characters (~6 MB in total), applied after de-duplication.
TARGETS = {"stdlib": 2_000_000, "algos": 1_100_000, "docs": 1_550_000, "peps": 1_350_000}
LICENSE_WORDS = re.compile(r"copyright|licen[cs]e|all rights reserved|author|"
                           r"(contributed|written|modified|maintained) by|@\w+\.\w+", re.I)


# ---------------------------------------------------------------- code
def strip_license_header(src):
    """Drop copyright / licence / credit comment blocks from the module header
    (everything before the first top-level def or class)."""
    lines = src.splitlines()
    if lines and lines[0].startswith("#!"):
        lines = lines[1:]
    header_end = next((k for k, l in enumerate(lines) if re.match(r"(def|class|async def) ", l)), len(lines))
    out, k = [], 0
    while k < len(lines):
        if k < header_end and lines[k].startswith("#"):
            j = k
            while j < len(lines) and lines[j].startswith("#"):
                j += 1
            if not LICENSE_WORDS.search("\n".join(lines[k:j])):
                out.extend(lines[k:j])
            k = j
        else:
            out.append(lines[k]); k += 1
    return "\n".join(out)


def clean_code(src):
    src = strip_license_header(src.replace("\t", "    "))
    src = re.sub(r"^__(author|copyright|credits|license|email|maintainer)__\s*=.*\n", "", src, flags=re.M)
    out = "\n".join(l.rstrip() for l in src.splitlines())
    out = re.sub(r'\nif __name__ == "__main__":\n(    .*\n?|\n)*', "\n", out)  # doctest runner boilerplate
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out


def code_docs(root):
    docs = []
    for f in sorted(glob.glob(os.path.join(root, "**", "*.py"), recursive=True)):
        rel = os.path.relpath(f, root).split(os.sep)
        if rel[0] in SKIP_CODE_DIRS or os.path.basename(f).startswith(("__", "test_")):
            continue
        t = open(f, encoding="utf-8", errors="ignore").read()
        if not t.isascii() or not (400 < len(t) < 25_000) or '"""' not in t:
            continue
        docs.append(clean_code(t))
    return docs


def stdlib_docs(root):
    docs = []
    for f in sorted(glob.glob(os.path.join(root, "**", "*.py"), recursive=True)):
        parts = os.path.relpath(f, root).split(os.sep)
        if any(p in SKIP_STDLIB or p.startswith("config-") for p in parts):
            continue
        if parts[-1].startswith("test_"):
            continue
        t = open(f, encoding="utf-8", errors="ignore").read()
        if not t.isascii() or not (1_000 < len(t) < 60_000) or '"""' not in t:
            continue
        docs.append(clean_code(t))
    return docs


def fingerprint(text):
    return hash(re.sub(r"\s+", " ", text).strip().lower())


def dedup_docs(docs):
    """Drop documents whose whitespace-normalised text was already seen."""
    seen, out = set(), []
    for d in docs:
        h = fingerprint(d)
        if h not in seen:
            seen.add(h); out.append(d)
    return out


SEEN_PARAS = set()


def dedup_paragraphs(doc):
    """Drop prose paragraphs that already appeared in an earlier document (boilerplate)."""
    keep = []
    for p in doc.split("\n\n"):
        if len(p) > 60:
            h = fingerprint(p)
            if h in SEEN_PARAS:
                continue
            SEEN_PARAS.add(h)
        keep.append(p)
    while keep and len(keep[-1]) < 80:
        keep.pop()
    return "\n\n".join(keep)


def sample(docs, target):
    """Random subset of whole documents adding up to about `target` characters."""
    docs = docs[:]
    random.shuffle(docs)
    out, n = [], 0
    for d in docs:
        if n >= target:
            break
        out.append(d); n += len(d)
    return out


# ---------------------------------------------------------------- reStructuredText -> plain prose
CODE_DIRECTIVES = {"code-block", "code", "sourcecode", "doctest", "testcode", "testoutput",
                   "testsetup", "testcleanup", "productionlist", "literalinclude", "highlight",
                   "csv-table", "list-table", "table", "toctree", "image", "figure", "raw",
                   "include", "index", "only", "math", "graphviz", "rubric", "contents",
                   "sectionauthor", "moduleauthor", "module", "currentmodule", "seealso",
                   "audit-event", "impl-detail", "availability", "tabularcolumns", "data",
                   "opcode", "envvar", "option", "cmdoption", "pdbcommand", "2to3fixer",
                   "c:function", "c:type", "c:macro", "c:member", "c:var", "c:struct"}
SIGNATURE_DIRECTIVES = {"function", "method", "class", "exception", "classmethod",
                        "staticmethod", "decorator", "coroutinefunction", "coroutinemethod",
                        "abstractmethod", "attribute", "property"}


def inline(text):
    text = re.sub(r"`([^`<]+?)\s*<[^>]+>`_+", r"\1", text)          # `text <url>`_
    text = re.sub(r":[\w:.-]+:`!?~?([^`<]+?)(?:\s*<[^>]+>)?`", r"\1", text)  # :role:`x` / :role:`text <target>`
    text = re.sub(r"`+([^`]+)`+_*", r"\1", text)                     # ``x`` / `x`_
    text = re.sub(r"\[\d+\]_|\[#\w*\]_|\|\w+\|", "", text)           # citations, substitutions
    text = re.sub(r"\*\*([^*]+)\*\*|\*([^*\s][^*]*)\*", lambda m: m.group(1) or m.group(2), text)
    return re.sub(r"\s+", " ", text).strip()


def indent_of(lines):
    return min(len(l) - len(l.lstrip()) for l in lines if l.strip())


def clean_rst(src, is_pep=False):
    if is_pep:
        src = src.split("\n\n", 1)[-1]          # skip the RFC-822 style header block
    out = []
    skip_deeper = None                           # skip paragraphs indented deeper than this
    for p in re.split(r"\n\s*\n", src):
        lines = [l.rstrip() for l in p.splitlines() if l.strip()]
        if not lines:
            continue
        ind = indent_of(lines)
        if skip_deeper is not None:
            if ind > skip_deeper:
                continue                         # body of a code block / skipped directive
            skip_deeper = None
        first = lines[0].strip()

        # directives:  .. name:: args
        m = re.match(r"\.\.\s+([\w:-]+)::\s*(.*)", first)
        if m:
            name, arg = m.group(1), m.group(2)
            if name in SIGNATURE_DIRECTIVES and arg:
                out.append(arg)                  # e.g. "sorted(iterable, /, *, key=None, reverse=False)"
            elif name not in SIGNATURE_DIRECTIVES and name not in (
                    "note", "warning", "tip", "important", "versionadded", "versionchanged",
                    "deprecated", "admonition", "topic", "attention", "caution", "hint"):
                skip_deeper = ind
            rest = [l for l in lines[1:] if not l.strip().startswith(":")]   # drop :options:
            if rest and name not in CODE_DIRECTIVES and skip_deeper is None:
                lines, first = rest, rest[0].strip()
            else:
                continue
        elif first.startswith(".."):            # comments, link targets
            skip_deeper = ind
            continue

        dedented = [l[ind:] for l in lines]
        # section heading: text with an underline (optionally an overline)
        if set(dedented[-1].strip()) <= set("=-~^*#\"'+`") and len(dedented[-1].strip()) >= 3:
            title = [l for l in dedented if not set(l.strip()) <= set("=-~^*#\"'+`")]
            if len(title) == 1 and title[0][:1].isalnum():
                out.append(inline(title[0]))
            continue
        if any(l.lstrip().startswith((">>>", "|", "+-", "=====")) for l in dedented):
            continue                             # interactive sessions, tables
        if first.startswith(("$ ", "% ")):
            continue
        # bullet / numbered lists
        if re.match(r"([*+-]|\d+\.|#\.)\s", dedented[0]):
            items, cur = [], []
            for l in dedented:
                if re.match(r"([*+-]|\d+\.|#\.)\s", l):
                    if cur: items.append(" ".join(cur))
                    cur = [re.sub(r"^([*+-]|\d+\.|#\.)\s+", "", l)]
                else:
                    cur.append(l.strip())
            if cur: items.append(" ".join(cur))
            items = [inline(i) for i in items]
            if all(len(i) > 3 for i in items):
                out.append("\n".join(textwrap.fill(i, 77, initial_indent="- ", subsequent_indent="  ")
                                     for i in items))
            continue
        if ":" in first and re.match(r":\w[\w ]*:", first):
            continue                             # field lists
        text = inline(" ".join(l.strip() for l in dedented))
        literal_next = text.endswith("::")
        if literal_next:
            skip_deeper = ind
            text = re.sub(r"\s*::$", ":", text)
            if text == ":":
                continue
        if len(text) < 30 or "http" in text or not text[0].isalnum():
            continue
        out.append(textwrap.fill(text, 79))
    while out and len(out[-1]) < 80:            # no dangling headings at the end
        out.pop()
    return "\n\n".join(out)


def prose_docs(root, pattern, is_pep=False, min_paras=4):
    docs = []
    for f in sorted(glob.glob(os.path.join(root, pattern), recursive=True)):
        t = open(f, encoding="utf-8", errors="ignore").read()
        d = clean_rst(t, is_pep)
        d = d.encode("ascii", "ignore").decode()  # docs are mostly ASCII; drop stray symbols
        d = "\n\n".join(p for p in d.split("\n\n") if "placed in the public domain" not in p)
        d = dedup_paragraphs(d)
        if d.count("\n\n") >= min_paras:
            docs.append(d)
    return docs


def split_long(docs, limit=30_000):
    """Split very long documents at paragraph breaks so no single file dominates a batch."""
    out = []
    for d in docs:
        while len(d) > limit:
            cut = d.rfind("\n\n", 0, limit)
            cut = cut if cut > limit // 2 else limit
            out.append(d[:cut].strip()); d = d[cut:].strip()
        if d: out.append(d)
    return out


if __name__ == "__main__":
    import sysconfig
    algos, peps, pydoc = sys.argv[1:4]
    stdlib = sys.argv[4] if len(sys.argv) > 4 else sysconfig.get_paths()["stdlib"]
    # docs first, so tutorial/reference paragraphs win the paragraph de-duplication
    pydocs = prose_docs(pydoc, "**/*.rst")
    sources = {
        "code (standard library)": sample(dedup_docs(stdlib_docs(stdlib)), TARGETS["stdlib"]),
        "code (TheAlgorithms)": sample(dedup_docs(code_docs(algos)), TARGETS["algos"]),
        "docs (Python documentation)": sample(dedup_docs(pydocs), TARGETS["docs"]),
        "essays (PEPs)": sample(dedup_docs(prose_docs(peps, "pep-*.rst", is_pep=True)), TARGETS["peps"]),
    }
    docs = []
    for name, ds in sources.items():
        ds = split_long(ds)
        print(f"{name:30s} {len(ds):5d} docs {sum(map(len, ds)):>12,} chars")
        docs += ds
    random.shuffle(docs)
    n_val = max(1, len(docs) // 20)             # 5% of documents held out
    val, train = docs[:n_val], docs[n_val:]
    import runtime
    out = runtime.data_dir()
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "train.txt"), "w").write(SEP.join(train) + "\n")
    open(os.path.join(out, "val.txt"), "w").write(SEP.join(val) + "\n")
    print(f"train: {len(train)} docs, {sum(map(len, train)):,} chars | "
          f"val: {len(val)} docs, {sum(map(len, val)):,} chars")
