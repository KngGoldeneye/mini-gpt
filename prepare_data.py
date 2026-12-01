"""
Build the training corpus (~500 KB): half clean Python code, half essay prose.

  Code : TheAlgorithms/Python (MIT) - sorts, searches, data structures, graphs,
         dynamic programming, strings, maths. Small, docstring-rich files.
  Prose: Python Enhancement Proposals (public domain) - long-form design essays,
         stripped of reStructuredText markup so only clean paragraphs remain.

Usage:
  git clone --depth 1 https://github.com/TheAlgorithms/Python algos
  git clone --depth 1 https://github.com/python/peps peps
  python prepare_data.py algos peps/peps

Writes data/train.txt and data/val.txt. Validation uses whole held-out
documents, so val loss measures generalisation, not memorisation.
"""
import glob, os, random, re, sys

random.seed(42)
CODE_DIRS = ["sorts", "searches", "data_structures", "graphs", "dynamic_programming",
             "strings", "backtracking", "divide_and_conquer", "greedy_methods",
             "maths", "matrix", "conversions", "bit_manipulation", "ciphers"]
CODE_TARGET = PROSE_TARGET = 250_000
SEP = "\n\n\n"  # document separator


def clean_code(src):
    src = src.replace("\t", "    ")
    lines = [l.rstrip() for l in src.splitlines()]
    # drop the doctest runner boilerplate at the bottom of most files
    out = "\n".join(lines)
    out = re.sub(r'\nif __name__ == "__main__":\n(    .*\n?)*', "\n", out)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out


def code_docs(root):
    files = []
    for d in CODE_DIRS:
        files += glob.glob(os.path.join(root, d, "**", "*.py"), recursive=True)
    docs = []
    for f in files:
        if os.path.basename(f).startswith(("__", "test_")):
            continue
        t = open(f, encoding="utf-8", errors="ignore").read()
        if not t.isascii() or not (600 < len(t) < 6000) or '"""' not in t:
            continue
        docs.append(clean_code(t))
    return docs


def clean_rst(src):
    """Keep plain prose paragraphs from a PEP; drop headers, tables, code, directives."""
    body = src.split("\n\n", 1)[-1]          # skip the RFC-822 style header block
    paras = []
    for p in re.split(r"\n\s*\n", body):
        lines = p.splitlines()
        if len(lines) == 2 and lines[0][:1].isalpha() and set(lines[1]) <= set("=-~^*#"):
            paras.append(lines[0].strip())    # section heading
            continue
        if not lines or any(l.startswith((" ", "..", "*", "-", "+", "=", "|", ">>>"))
                            for l in lines):
            continue                          # code / lists / directives / tables
        text = " ".join(l.strip() for l in lines)
        text = re.sub(r"`([^`<]+?)\s*<[^>]+>`_+", r"\1", text)   # `text <url>`_
        text = re.sub(r":\w+:`([^`]+)`", r"\1", text)           # :role:`x`
        text = re.sub(r"`+([^`]+)`+_*", r"\1", text)             # ``x`` / `x`_
        text = re.sub(r"\[\d+\]_|\[#\w*\]_", "", text)          # citations
        text = re.sub(r"\s+", " ", text).strip()
        text = re.sub(r"\s*::$", ":", text)                    # literal-block marker
        if len(text) < 80 or "http" in text or not text[0].isupper() or text[-1] not in ".?!:":
            continue
        paras.append(text)
    # wrap prose to readable line length
    import textwrap
    while paras and len(paras[-1]) < 80:     # no dangling headings at the end
        paras.pop()
    return "\n\n".join(textwrap.fill(p, 79) for p in paras)


def prose_docs(root):
    docs = []
    for f in glob.glob(os.path.join(root, "pep-*.rst")):
        t = open(f, encoding="utf-8", errors="ignore").read()
        if not t.isascii():
            continue
        d = clean_rst(t)
        if d.count("\n\n") >= 4:              # at least ~5 real paragraphs
            docs.append(d[:8000])             # cap so no single PEP dominates
    return docs


def take(docs, target):
    random.shuffle(docs)
    out, n = [], 0
    for d in docs:
        if n >= target:
            break
        out.append(d); n += len(d)
    return out


if __name__ == "__main__":
    code = take(code_docs(sys.argv[1]), CODE_TARGET)
    prose = take(prose_docs(sys.argv[2]), PROSE_TARGET)
    docs = code + prose
    random.shuffle(docs)
    n_val = max(1, len(docs) // 10)
    val, train = docs[:n_val], docs[n_val:]
    os.makedirs("data", exist_ok=True)
    open("data/train.txt", "w").write(SEP.join(train) + "\n")
    open("data/val.txt", "w").write(SEP.join(val) + "\n")
    print(f"code: {len(code)} files, {sum(map(len, code)):,} chars | "
          f"prose: {len(prose)} essays, {sum(map(len, prose)):,} chars")
    print(f"train: {len(train)} docs, {sum(map(len, train)):,} chars | "
          f"val: {len(val)} docs, {sum(map(len, val)):,} chars")
