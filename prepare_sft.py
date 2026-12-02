"""
Build the supervised fine-tuning (SFT) data for v3 Pro, the Python Q&A assistant:

  python prepare_sft.py --download      # fetch missing sources, write data_sft/
  python prepare_sft.py                 # reuse the source cache

It writes data_sft/train.txt, data_sft/val.txt and data_sft/manifest.json (or
--data_dir / MINI_GPT_SFT_DIR). Every example has the same shape:

  ### Question:
  How do I get the greatest common divisor of two integers in Python?

  ### Answer:
  Use `math.gcd(*integers)` from the `math` module: ...
  <|endoftext|>

The pairs are generated mechanically (no language model involved) from the same
pinned, permissively licensed sources as prepare_data.py, in the same source cache:

  CPython 3.14.0 (PSF-2.0)
    - Doc/faq: the official FAQ; its "How do I ...?" headings are the questions
    - Doc/library: every documented function, method and class signature, turned
      into "How do I <first sentence>?" / "What does `x()` do?" with its description
      and any example from the docs
    - Lib/*.py: docstrings of public stdlib functions the reference doesn't cover
    - Doc/tutorial and Doc/howto: sections as "Explain ... in Python" answers
  TheAlgorithms/Python (MIT)
    - self-contained functions with docstrings and doctests, as
      "Write a Python function to <docstring summary>." with the code as the answer

The build is deterministic (sorted inputs, hash-based choices, a seeded shuffle)
and prints SHA-256 digests of both files. Answers are capped in length so most
examples fit in the 512-token context, and kept ASCII (the tokenizer's alphabet).
"""
import argparse, ast, glob, hashlib, json, os, random, re, textwrap

import prepare_data as pd

EOS = "<|endoftext|>"
TEMPLATE = "### Question:\n{q}\n\n### Answer:\n{a}\n" + EOS + "\n"
MAX_ANSWER = 1400          # characters (~400 tokens); longer answers are cut at a paragraph
MAX_CODE_ANSWER = 1700     # code answers are not cut, just skipped above this
VAL_FRACTION = 0.04
CAPS = {                   # examples per source, so no single source dominates
    "faq": 10_000, "library": 6_000, "stdlib docstrings": 2_500, "tutorial + howto": 1_200,
    "TheAlgorithms": 4_000,
}
RARE_LIBRARY = 1_500       # library entries outside the everyday modules
FAQ_FILES = ["programming.rst", "library.rst", "design.rst", "general.rst", "extending.rst", "windows.rst"]
HOWTO_FILES = ["sorting.rst", "functional.rst", "regex.rst", "logging.rst", "argparse.rst", "enum.rst",
               "descriptor.rst", "ipaddress.rst", "urllib2.rst", "sockets.rst", "unicode.rst", "annotations.rst"]


def h(s):
    """Stable hash (Python's hash() is salted per process)."""
    return int(hashlib.md5(s.encode()).hexdigest()[:12], 16)


def pick(options, key):
    return options[h(key) % len(options)]


def ascii_ok(s, allowed=8):
    return pd.mostly_ascii(s, allowed)


def to_ascii(s):
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2014", " -- ").replace("\u2013", "-").replace("\u2026", "...").replace("\u00a0", " ")
    return s.encode("ascii", "ignore").decode()


def tidy(text):
    text = "\n".join(l.rstrip() for l in to_ascii(text).splitlines())
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def shorten(text, limit=MAX_ANSWER):
    """Cut at a paragraph boundary (never inside a code fence) to fit `limit` characters."""
    if len(text) <= limit:
        return text
    out, n, fence = [], 0, False
    for para in text.split("\n\n"):
        if n + len(para) > limit and out and not fence:
            break
        out.append(para); n += len(para) + 2
        fence ^= para.count("```") % 2 == 1
    text = "\n\n".join(out)
    if text.count("```") % 2:
        text += "\n```"
    return text if len(text) <= limit * 1.3 else ""


# ---------------------------------------------------------------- reStructuredText -> Markdown answer
SKIP_ADMONITIONS = {"versionadded", "versionchanged", "deprecated", "deprecated-removed", "seealso",
                    "impl-detail", "availability", "audit-event", "index", "only", "highlight",
                    "toctree", "contents", "rubric", "image", "figure", "raw", "include", "tabularcolumns",
                    "list-table", "csv-table", "table", "productionlist", "literalinclude", "graphviz",
                    "sectionauthor", "moduleauthor", "module", "currentmodule", "testsetup", "testcleanup",
                    "testoutput", "math", "data", "attribute", "opcode", "envvar", "option", "cmdoption"}
KEEP_ADMONITIONS = {"note", "tip", "important", "warning", "hint", "caution", "attention", "admonition"}
CODE_BLOCKS = {"code-block", "code", "sourcecode", "doctest", "testcode"}
SIG_DIRECTIVES = {"function", "method", "classmethod", "staticmethod", "class", "exception", "decorator",
                  "coroutinefunction", "coroutinemethod", "abstractmethod", "property"}


def md_inline(text):
    """Inline reST -> Markdown: roles become `code`, links become their text."""
    text = re.sub(r"`([^`<]+?)\s*<[^>]+>`__?", r"\1", text)                      # `text <url>`_
    text = re.sub(r":(?:func|meth):`!?~?([^`<]+?)(?:\s*<[^>]+>)?`",
                  lambda m: f"`{m.group(1).strip()}{'' if m.group(1).endswith(')') else '()'}`", text)
    text = re.sub(r":(?:class|mod|attr|data|const|exc|obj|keyword|envvar|option|program|file|"
                  r"samp|py:\w+|c:\w+|opcode|kbd|token|ref|term|pep|rfc|abbr|dfn|mimetype|"
                  r"source|gh|issue|newsgroup|makevar|menuselection|guilabel|ref)"
                  r":`!?~?([^`<]+?)(?:\s*<[^>]+>)?`",
                  lambda m: m.group(1).strip(), text)
    text = re.sub(r":(?:class|mod|attr|data|const|exc|obj|samp|file|keyword):`!?~?([^`]+)`", r"`\1`", text)
    text = re.sub(r"``([^`]+)``", r"`\1`", text)                                    # ``x`` -> `x`
    text = re.sub(r"(?<![`\w])`([^`]+)`_+", r"\1", text)                            # `ref`_
    text = re.sub(r"\[\d+\]_|\[#\w*\]_|\|[\w-]+\|", "", text)
    text = re.sub(r"(?<![\w*`])\*(\w+)\*(?![\w*])", r"`\1`", text)                # *param* -> `param`
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    # drop reST escapes (\*) outside code spans; backslashes inside `code` are literal
    text = "`".join(p if k % 2 else re.sub(r"\\(\S)", r"\1", p) for k, p in enumerate(text.split("`")))
    return re.sub(r"[ \t]+", " ", text).strip()


def is_underline(line, title=None):
    s = line.strip()
    return len(s) >= 3 and len(set(s)) == 1 and s[0] in "=-~^*#\"'+`." and (title is None or len(s) >= len(title.strip()) - 1)


def rst_to_md(src, keep_code=True):
    """Turn a chunk of reST (one section or directive body) into a Markdown answer:
    prose paragraphs and lists, with literal blocks / code directives / doctest
    sessions as ```python fences. Version notes, tables and indexes are dropped."""
    out, code, code_ind, skip_ind = [], None, None, None

    def flush():
        nonlocal code
        if code:
            body = textwrap.dedent("\n\n".join(code)).strip("\n")
            if body.strip() and keep_code:
                out.append("```python\n" + body + "\n```")
        code = None

    for para in re.split(r"\n[ \t]*\n", src.expandtabs(4)):
        lines = [l.rstrip() for l in para.splitlines() if l.strip()]
        if not lines:
            continue
        ind = pd.indent_of(lines)
        if code is not None:
            if ind > code_ind:
                code.append("\n".join(l for l in para.splitlines() if l.strip() or True).strip("\n")); continue
            flush()
        if skip_ind is not None:
            if ind > skip_ind:
                continue
            skip_ind = None
        first = lines[0].strip()
        m = re.match(r"\.\.\s+([\w:-]+)::\s*(.*)", first)
        if m:
            name = m.group(1)
            body = [l for l in lines[1:] if not re.match(r"\s*:[\w-]+:", l)]
            if name in CODE_BLOCKS:
                code, code_ind = ([textwrap.dedent("\n".join(body))] if body else []), ind
                continue
            if name in KEEP_ADMONITIONS:
                if body:
                    out.append(md_inline(" ".join(l.strip() for l in body)))
                continue
            skip_ind = ind                    # anything else (and its body) is dropped
            continue
        if first.startswith(".."):            # comments, link targets
            skip_ind = ind
            continue
        ded = [l[ind:] for l in lines]
        if len(ded) >= 2 and is_underline(ded[-1]):
            continue                          # a sub-heading inside the chunk
        if ded[0].startswith(">>>"):
            out.append("```python\n" + "\n".join(ded) + "\n```")
            continue
        if any(l.lstrip().startswith(("+-", "====", "|")) for l in ded):
            continue                          # tables, line blocks
        if re.match(r"([*+-]|\d+\.|#\.)\s", ded[0]):
            items, cur = [], []
            for l in ded:
                if re.match(r"([*+-]|\d+\.|#\.)\s", l):
                    if cur: items.append(" ".join(cur))
                    cur = [re.sub(r"^([*+-]|\d+\.|#\.)\s+", "", l)]
                else:
                    cur.append(l.strip())
            if cur: items.append(" ".join(cur))
            out.append("\n".join("- " + md_inline(i) for i in items if i.strip()))
            continue
        if re.match(r":[\w -]+:", first):
            continue                          # field lists
        text = md_inline(" ".join(l.strip() for l in ded))
        if text.endswith("::"):               # paragraph introducing a literal block
            text = re.sub(r"\s*::$", ":", text)
            code, code_ind = [], ind
            if text == ":":
                continue
        if text:
            out.append(text)
    flush()
    return tidy("\n\n".join(p for p in out if p.strip()))


def sections(src):
    """Split reST into (title, body) by section headings (any underline style)."""
    lines = src.splitlines()
    heads = []
    for i in range(len(lines) - 1):
        t = lines[i]
        if t.strip() and not t.startswith((" ", "..")) and is_underline(lines[i + 1], t) \
                and not is_underline(t):
            heads.append(i)
    out = []
    for k, i in enumerate(heads):
        end = heads[k + 1] if k + 1 < len(heads) else len(lines)
        body = lines[i + 2:end]
        if body and is_underline(lines[end - 1] if end - 1 > i + 1 else ""):   # overline of the next heading
            body = body[:-1]
        out.append((md_inline(lines[i].strip()), "\n".join(body)))
    return out


# ---------------------------------------------------------------- "How do I ...?" from a summary sentence
VERBS = """add append apply build calculate call change check clear close combine compare compile compress
compute concatenate construct convert copy count create decode decompress delete deserialize determine
display divide dump encode encrypt decrypt escape evaluate execute expand extract fetch fill filter find
flatten flush format generate get hash insert install invert iterate join load lock make map match merge
move multiply normalize open pack pad parse perform pop print process quote raise read receive register
remove rename repeat replace reset resolve reverse rotate round run save search send serialize set shift
shuffle sort split start stop strip subtract swap test transform translate traverse truncate unpack
unquote update validate wait walk wrap write yield""".split()
VERB_SET = set(VERBS)


def first_sentence(text):
    text = re.sub(r"\s+", " ", text).strip()
    m = re.match(r"(.+?[.!?])(\s+[A-Z(`]|$)", text)
    s = m.group(1) if m else text
    return s.strip()


def base_verb(word):
    w = word.lower()
    if w in VERB_SET:
        return w
    for suf, rep in (("ies", "y"), ("es", ""), ("s", "")):
        if w.endswith(suf) and w[: -len(suf)] + rep in VERB_SET:
            return w[: -len(suf)] + rep
    return None


def how_phrase(summary):
    """'Return the greatest common divisor of ...' -> 'get the greatest common divisor of ...'.
    Returns None if the sentence doesn't start with a known verb."""
    s = summary.rstrip(".").strip()
    if not s or len(s) > 150 or "`" in s[:1]:
        return None
    word, _, rest = s.partition(" ")
    v = base_verb(word)
    if not v or not rest:
        return None
    rest = rest.strip()
    if v == "return":
        m = re.match(r"(?:``)?(true|True)(?:``)? (?:if|when|iff) (.+)", rest)
        if m:
            return "check whether " + m.group(2)
        if re.match(r"(?i)(true|false|``true``|``false``)\b", rest):
            return None
        return "get " + rest
    if v == "yield":
        return "iterate over " + rest
    return v + " " + rest


def lower_first(s):
    return s[:1].lower() + s[1:] if s[1:2].islower() or len(s) == 1 else s


# ---------------------------------------------------------------- sources
def faq_pairs(doc):
    out = []
    for f in FAQ_FILES:
        for title, body in sections(pd.read(os.path.join(doc, "faq", f))):
            if not title.endswith("?") or len(title) > 160:
                continue
            a = shorten(rst_to_md(body))
            if len(a) >= 60 and ascii_ok(a):
                out.append(("faq", title, a))
    return out


def directive_blocks(src):
    """Yield (directive, signature, current module, class prefix, body) for API entries."""
    lines = src.expandtabs(4).splitlines()
    module, classes = "", []
    i = 0
    while i < len(lines):
        m = re.match(r"(\s*)\.\.\s+(?:py:)?([\w-]+)::\s*(.*)", lines[i])
        if not m:
            i += 1; continue
        ind, name, arg = len(m.group(1)), m.group(2), m.group(3).strip()
        if name in ("module", "currentmodule"):
            module = "" if arg == "None" else arg
            i += 1; continue
        if name not in SIG_DIRECTIVES:
            i += 1; continue
        sigs = [arg]
        j = i + 1
        while j < len(lines) and lines[j].strip() and not lines[j].strip().startswith(":") \
                and len(lines[j]) - len(lines[j].lstrip()) > ind and "(" in lines[j] \
                and not lines[j].strip().endswith(".") and len(lines[j].strip().split()) <= 6:
            sigs.append(lines[j].strip()); j += 1      # extra signatures of the same entry
        body = []
        while j < len(lines) and (not lines[j].strip() or len(lines[j]) - len(lines[j].lstrip()) > ind):
            body.append(lines[j]); j += 1
        while classes and classes[-1][0] >= ind:
            classes.pop()
        prefix = classes[-1][1] + "." if classes else ""
        # the body of a class stops at its first nested entry
        cut = next((k for k, l in enumerate(body) if re.match(r"\s*\.\.\s+(?:py:)?(%s)::" % "|".join(SIG_DIRECTIVES), l)),
                   len(body))
        yield name, sigs[0], module, prefix, "\n".join(body[:cut])
        if name in ("class", "exception"):
            classes.append((ind, re.split(r"[(\[]", sigs[0])[0].strip().split(".")[-1]))
            i += 1                                     # descend into the class body
        else:
            i = j


def qualify(sig, module, prefix):
    name = re.split(r"[(\[]", sig)[0].strip()
    if "." not in name and prefix:
        name = prefix + name
    full = name if (not module or module == "builtins" or name.startswith(module + ".")) else f"{module}.{name}"
    params = sig[len(re.split(r"[(\[]", sig)[0].strip()):].strip()
    return full, params


def api_answer(kind, full, params, module, desc):
    call = f"{full}{params}" if params else full
    top = full.split(".")[0]
    imp = ""
    if module and module != "builtins" and top == module.split(".")[0]:
        imp = f" from the `{module}` module (`import {module}`)"
    if kind in ("class", "exception"):
        lead = f"Use the `{full}` class{imp}: `{call}`."
    elif "." in full and not imp:
        lead = f"Use the `{full}()` method." if params in ("", "()") else f"Use the `{full}()` method: `{call}`."
    else:
        lead = f"Use `{call}`{imp}."
    return lead + "\n\n" + desc


# Everyday modules: every documented entry is kept, and each function gets both a
# "How do I ...?" and a "What does ...?" question. Elsewhere only module-level
# functions and classes are kept (not methods of specialised classes), up to a cap.
COMMON = set("""builtins str list dict set tuple int float bytes os os.path pathlib re json math random
datetime collections itertools functools string sys time shutil glob csv statistics heapq bisect copy
subprocess argparse logging textwrap dataclasses enum operator hashlib base64 urllib.parse uuid decimal
fractions tempfile contextlib pprint secrets difflib calendar sqlite3 threading zipfile gzip io pickle
typing abc fnmatch timeit unittest array cmath html shlex getpass platform traceback warnings
inspect types weakref keyword locale struct zoneinfo""".split())
COMMON_FILES = {"functions.rst", "stdtypes.rst", "exceptions.rst"}


def library_pairs(doc):
    out, seen, rare = [], set(), []
    files = sorted(glob.glob(os.path.join(doc, "library", "*.rst")))
    files += sorted(glob.glob(os.path.join(doc, "tutorial", "*.rst")))    # list.append() & co.
    for f in files:
        src = pd.read(f)
        for kind, sig, module, prefix, body in directive_blocks(src):
            if not sig or sig.startswith(("_", "@")) or "(" not in sig and kind not in ("class", "exception"):
                continue
            full, params = qualify(sig, module, prefix)
            if full in seen or re.search(r"(^|\.)_", full) or not re.fullmatch(r"[\w.]+", full):
                continue
            common = (os.path.basename(f) in COMMON_FILES or (module or "builtins") in COMMON
                      or os.sep + "tutorial" + os.sep in f)
            if not common and prefix:
                continue                       # a method of a specialised class
            desc = rst_to_md(body)
            if len(desc) < (25 if common else 60) or not ascii_ok(desc):
                continue
            seen.add(full)
            summary = first_sentence(desc.split("\n\n")[0])
            phrase = how_phrase(summary)
            short = full.split(".")[-1]
            qs = []
            if phrase and kind not in ("class", "exception"):
                qs.append(pick([f"How do I {phrase} in Python?", f"How can I {phrase} in Python?",
                                f"In Python, how do I {phrase}?"], full))
            if kind in ("class", "exception"):
                qs.append(pick([f"What is the `{full}` class in Python?", f"How do I use `{full}` in Python?",
                                f"What is `{full}` used for?"], full))
            elif not qs or common:
                what = "method" if kind.endswith("method") else "function"
                qs.append(pick([f"What does `{full}()` do in Python?", f"How do I use `{full}()`?",
                                f"Explain the Python {what} `{full}()`."], full))
            a = shorten(api_answer(kind, full, params, module, desc))
            if a:
                (out if common else rare).extend(("library", q, a) for q in qs)
    rare.sort(key=lambda x: h(x[1]))
    return out + rare[:RARE_LIBRARY], seen


SKIP_STDLIB = pd.SKIP_STDLIB | {"__main__.py", "this.py", "antigravity.py", "multiprocessing", "asyncio",
                                "concurrent", "email", "xml", "xmlrpc", "wsgiref", "sysconfig", "venv",
                                "unittest", "pydoc.py", "importlib", "zipfile", "_pydecimal.py", "_pydatetime.py",
                                "_pyio.py", "config-3", "pickletools.py", "typing.py", "ctypes", "dbm",
                                "curses", "sqlite3", "msilib", "compression", "_pylong.py", "string"}


def stdlib_pairs(lib, documented):
    out = []
    for f in sorted(glob.glob(os.path.join(lib, "**", "*.py"), recursive=True)):
        rel = os.path.relpath(f, lib)
        parts = rel.split(os.sep)
        if any(p in SKIP_STDLIB or p.startswith(("_", "test")) for p in parts):
            continue
        mod = rel[:-3].replace(os.sep, ".").removesuffix(".__init__")
        src = pd.read(f)
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
                continue
            full = f"{mod}.{node.name}"
            doc = ast.get_docstring(node)
            if full in documented or not doc or len(doc) < 50 or not doc.isascii():
                continue
            if any(w in doc.lower() for w in ("deprecated", "internal", "private", "helper")):
                continue
            args = ast.unparse(node.args)
            doc = tidy(doc)
            summary = first_sentence(doc.split("\n\n")[0])
            phrase = how_phrase(summary)
            q = (pick([f"How do I {phrase} in Python?", f"How can I {phrase} using the `{mod}` module?"], full)
                 if phrase else f"What does `{full}()` do in Python?")
            body = re.sub(r"\n(?=[ \t]*>>>)", "\n", doc)
            a = shorten(f"Use `{full}({args})` from the `{mod}` module (`import {mod}`).\n\n{body}")
            if a and len(body) >= 50:
                out.append(("stdlib docstrings", q, a))
    return out


def tutorial_pairs(doc):
    out = []
    files = [os.path.join(doc, "tutorial", f) for f in sorted(os.listdir(os.path.join(doc, "tutorial")))
             if f.endswith(".rst") and f not in ("index.rst", "appetite.rst", "whatnow.rst", "appendix.rst",
                                                  "interactive.rst")]
    files += [os.path.join(doc, "howto", f) for f in HOWTO_FILES]
    for f in files:
        for title, body in sections(pd.read(f)):
            if len(title) < 4 or len(title) > 70 or title.endswith("?") or \
                    re.match(r"(?i)(introduction|summary|references|acknowledgements|footnotes|"
                             r"glossary|contents|more|other|odds and ends|further reading)", title):
                continue
            a = shorten(rst_to_md(body))
            if len(a) < 150 or "```" not in a and len(a) < 300 or not ascii_ok(a):
                continue
            t = title.rstrip(".:")
            q = pick([f"Explain {t} in Python, with an example.", f"Can you explain {t} in Python?",
                      f"How does {lower_first(t)} work in Python?", f"Give me an overview of {t} in Python."],
                     f + t)
            out.append(("tutorial + howto", q, a))
    return out


SKIP_ALGO_DIRS = pd.SKIP_CODE_DIRS | {"project_euler", "quantum", "computer_vision", "digital_image_processing",
                                      "neural_network", "machine_learning", "audio_filters", "fractals",
                                      "graphics", "networking_flow"}


def algos_pairs(root):
    out = []
    for f in sorted(glob.glob(os.path.join(root, "**", "*.py"), recursive=True)):
        rel = os.path.relpath(f, root).split(os.sep)
        if rel[0] in SKIP_ALGO_DIRS or os.path.basename(f).startswith(("__", "test_")):
            continue
        src = pd.read(f)
        if not src.isascii():
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        defs = {}                             # top-level name -> defining statement
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                defs[n.name] = n
            elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                    if isinstance(t, ast.Name):
                        defs[t.id] = n
        imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        names_in = lambda n: {x.id for x in ast.walk(n) if isinstance(x, ast.Name)}
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef) or node.name.startswith("_") or node.name == "main":
                continue
            doc = ast.get_docstring(node)
            if not doc or ">>>" not in doc:
                continue
            # bundle the helper functions / constants it uses (transitively), in file order
            deps, todo = set(), [node]
            while todo:
                for name in names_in(todo.pop()) & defs.keys():
                    if name != node.name and defs[name] not in deps:
                        deps.add(defs[name]); todo.append(defs[name])
            if len(deps) > 4 or any(isinstance(d, ast.ClassDef) for d in deps):
                continue
            parts = [ast.get_source_segment(src, d) for d in tree.body if d in deps]
            code = ast.get_source_segment(src, node)
            if not code or not (6 <= code.count("\n") <= 60) or None in parts:
                continue
            used = set().union(*(names_in(n) for n in [node, *deps]))
            need = []
            for imp in imports:
                names = {(a.asname or a.name).split(".")[0] for a in imp.names}
                if names & used:
                    need.append(ast.get_source_segment(src, imp))
            blocks = (["\n".join(need)] if need else []) + parts + [code]
            code = "\n\n".join(b for b in blocks if b)
            if len(code) > MAX_CODE_ANSWER:
                continue
            summary = first_sentence(doc.split("\n\n")[0].split(">>>")[0])
            params = ast.unparse(node.args)
            if len(summary) < 12 or summary.lower().startswith((":", "args", "param", "this function", "doctest",
                                                                 "test", "example", "https", "input", "return:")):
                summary = ""
            phrase = how_phrase(summary) if summary else None
            if not summary:
                q = pick([f"Write a Python function `{node.name}({params})`.",
                          f"Implement `{node.name}({params})` in Python."], f + node.name)
            elif phrase:
                q = pick([f"Write a Python function to {phrase}.", f"How do I write a Python function to {phrase}?",
                          f"Write a function in Python that can {phrase}."], f + node.name)
            else:
                q = f"Write a Python function `{node.name}({params})`: {lower_first(summary.rstrip('.'))}."
            intro = pick(["Here is a Python function that does it:", "Here is one way to write it:",
                          "You can write it like this:"], node.name)
            out.append(("TheAlgorithms", q, f"{intro}\n\n```python\n{code}\n```"))
    return out


# ---------------------------------------------------------------- build
def build(cache, out_dir):
    git = {n: os.path.join(cache, n) for n in pd.GIT_SOURCES}
    for n in ("cpython", "algos"):
        if not os.path.isdir(git[n]):
            raise SystemExit(f"{git[n]} missing; run with --download")
    doc, lib = os.path.join(git["cpython"], "Doc"), os.path.join(git["cpython"], "Lib")
    print("generating Q&A pairs...", flush=True)
    lib_pairs, documented = library_pairs(doc)
    pools = {
        "faq": faq_pairs(doc),
        "library": lib_pairs,
        "stdlib docstrings": stdlib_pairs(lib, documented),
        "tutorial + howto": tutorial_pairs(doc),
        "TheAlgorithms": algos_pairs(git["algos"]),
    }
    rng = random.Random(42)
    examples, report, seen_q = [], {}, set()
    for name, pool in pools.items():
        uniq = []
        for _, q, a in sorted(pool, key=lambda x: (x[1], x[2])):
            q, a = tidy(q), tidy(a)
            key = re.sub(r"\W+", " ", q.lower()).strip()
            if key in seen_q or EOS in a or "### Question:" in a or "\n\n\n" in a:
                continue
            seen_q.add(key)
            uniq.append((name, q, a))
        rng.shuffle(uniq)
        uniq = uniq[:CAPS[name]]
        report[name] = {"examples": len(uniq), "chars": sum(len(q) + len(a) for _, q, a in uniq)}
        print(f"  {name:18s} {len(uniq):6d} examples {report[name]['chars']:>10,} chars", flush=True)
        examples += uniq
    examples.sort(key=lambda x: (x[1], x[2]))
    rng.shuffle(examples)
    val = [e for e in examples if h(e[1]) % 1000 < VAL_FRACTION * 1000]
    train = [e for e in examples if h(e[1]) % 1000 >= VAL_FRACTION * 1000]
    os.makedirs(out_dir, exist_ok=True)
    write = lambda fn, ex: open(os.path.join(out_dir, fn), "w").write(
        "".join(TEMPLATE.format(q=q, a=a) for _, q, a in ex))
    write("train.txt", train); write("val.txt", val)
    digests = {f: hashlib.sha256(open(os.path.join(out_dir, f), "rb").read()).hexdigest()
               for f in ("train.txt", "val.txt")}
    sizes = {f: os.path.getsize(os.path.join(out_dir, f)) for f in digests}
    print(f"train: {len(train):,} examples, {sizes['train.txt']:,} chars | "
          f"val: {len(val):,} examples, {sizes['val.txt']:,} chars")
    print("sha256: " + ", ".join(f"{f} {d[:16]}" for f, d in digests.items()))
    json.dump({"format": "### Question:\\n...\\n\\n### Answer:\\n...\\n" + EOS,
               "sources": {"cpython": pd.GIT_SOURCES["cpython"][1], "algos": pd.GIT_SOURCES["algos"][1]},
               "sections": report, "train_examples": len(train), "val_examples": len(val),
               "train_chars": sizes["train.txt"], "val_chars": sizes["val.txt"], "sha256": digests},
              open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="fetch CPython and TheAlgorithms if missing")
    ap.add_argument("--sources", default=None, help="source cache (default .cache/sources or MINI_GPT_SOURCES)")
    ap.add_argument("--data_dir", default=None, help="output folder (default data_sft/ or MINI_GPT_SFT_DIR)")
    a = ap.parse_args()
    import runtime
    cache = os.path.abspath(os.path.expanduser(a.sources or os.environ.get("MINI_GPT_SOURCES")
                                               or os.path.join(runtime.REPO, ".cache", "sources")))
    if a.download:
        os.makedirs(cache, exist_ok=True)
        for n in ("cpython", "algos"):
            print(f"fetching {n} ({pd.GIT_SOURCES[n][1][:24]}) into {cache} ...", flush=True)
            pd.fetch_git(cache, n)
    out = os.path.abspath(os.path.expanduser(a.data_dir or os.environ.get("MINI_GPT_SFT_DIR")
                                             or os.path.join(runtime.REPO, "data_sft")))
    build(cache, out)
