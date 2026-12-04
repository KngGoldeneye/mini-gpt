"""
Build training data for a chat model that calls tools (v6 Tools):

  python prepare_tool_sft.py --out_dir data_tools --chat_dir data_chat --n 3000

Each tool example is one chat turn in the form the page uses when a model writes a tool call
(web/tools.js: parseToolCall, resultTag, runToolCall). The model writes the call and stops;
the page works it out and writes the result back, and the model goes on:

    <|user|>
    I have 12 apples and I buy 7 more. How many apples do I have now?
    <|assistant|>
    [[tool: 12 + 7]]
    [[result: 19]]
    You have 19 apples now.
    <|endoftext|>

So the training text contains the result. The model learns to copy it, and to write the call
first. --chat_dir adds ordinary chat conversations (from prepare_chat_sft.py) that never call a
tool, so the model learns when not to.

The values are computed here with the same formulas as web/tools.js, so the page and the data
agree. tests/tool_data_check.mjs re-runs every call through the page's route() to check that.

Writes out_dir/train.txt and val.txt. Train with train.py --loss_on assistant, as for the chat models.
"""
import argparse, math, random
from pathlib import Path

# Factors to one base unit (metre, gram, litre); the same numbers as LENGTH, MASS, VOLUME in web/tools.js.
LENGTH = {"m": 1, "km": 1000, "cm": 0.01, "mm": 0.001, "miles": 1609.344, "feet": 0.3048, "inches": 0.0254}
MASS = {"g": 1, "kg": 1000, "lb": 453.59237, "oz": 28.349523125}
VOLUME = {"l": 1, "ml": 0.001, "gal": 3.785411784, "cups": 0.2365882365}
# Pairs the examples use. Each is in one table; C, F are the temperature scales.
PAIRS = [
    ("miles", "km", LENGTH), ("km", "miles", LENGTH), ("feet", "m", LENGTH), ("m", "feet", LENGTH),
    ("inches", "cm", LENGTH), ("cm", "inches", LENGTH), ("kg", "lb", MASS), ("lb", "kg", MASS),
    ("oz", "g", MASS), ("g", "oz", MASS), ("gal", "l", VOLUME), ("l", "gal", VOLUME),
    ("cups", "ml", VOLUME), ("ml", "cups", VOLUME), ("c", "f", None), ("f", "c", None),
]
TEMP_PHRASE = {"c": "C", "f": "F"}
BASES = {"binary": 2, "hex": 16}


def fmt(v, digits):
    """Match JS: +v.toPrecision(digits), then String(). Values here stay in plain-number range."""
    f = float(f"{v:.{digits}g}")
    return str(int(f)) if f.is_integer() else repr(f)


def convert(x, a, b, table):
    if table is None:                                   # temperature
        c = x if a == "c" else (x - 32) * 5 / 9
        return fmt(c * 9 / 5 + 32 if b == "f" else c, 6)
    return fmt(x * table[a] / table[b], 6)


def arithmetic(rng):
    a, b = rng.randint(2, 999), rng.randint(2, 99)
    kind = rng.random()
    if kind < 0.5:                                      # plain sums and products
        sym, word, v = rng.choice([("+", "plus", a + b), ("*", "times", a * b)])
        q = f"{a} {sym} {b}"
        forms = [f"What is {a} {sym} {b}?", f"What is {a} {word} {b}?", f"Calculate {a} {sym} {b}."]
        return rng.choice(forms), q, f"{a} {word} {b} is {v}."
    if kind < 0.75:                                     # word problems
        return (f"I have {a} apples and I buy {b} more. How many apples do I have now?",
                f"{a} + {b}", f"You have {a + b} apples now.")
    if kind < 0.9:
        return (f"A box holds {a} pens. How many pens are in {b} boxes?",
                f"{a} * {b}", f"There are {a * b} pens in {b} boxes.")
    a, b = min(a, b) + 50, min(a, b)                    # subtraction, kept non-negative
    return (f"There were {a} people and {b} left. How many are still here?",
            f"{a} - {b}", f"{a - b} people are still here.")


def units(rng):
    a, b, table = rng.choice(PAIRS)
    x = rng.randint(-20, 100) if table is None else rng.randint(1, 200)
    v = convert(x, a, b, table)
    tail = {"c": "C", "f": "F"}.get(b, b)
    frame = rng.choice([f"Convert {x} {a} to {b}.", f"How many {b} is {x} {a}?", f"What is {x} {a} in {b}?"])
    return frame, f"{x} {a} to {b}", f"{x} {a} is {v} {tail}."


def base(rng):
    n = rng.randint(2, 4095)
    name = rng.choice(list(BASES))
    v = format(n, "b") if name == "binary" else format(n, "x")
    return (f"What is {n} in {name}?", f"{n} in {name}", f"{n} in {name} is {v}.")


def tool_example(rng):
    r = rng.random()
    question, query, answer = arithmetic(rng) if r < 0.6 else units(rng) if r < 0.9 else base(rng)
    # the result is the part of the answer the tool computed: everything the model must copy
    value = result_of(query)
    return (f"<|user|>\n{question}\n<|assistant|>\n[[tool: {query}]]\n[[result: {value}]]\n"
            f"{answer}\n<|endoftext|>")


def result_of(query):
    """The value the page's runToolCall gives for a query built above."""
    parts = query.split()
    if " to " in query:                                 # units: "3 miles to km"
        x, a, _, b = query.split(" ")
        for a2, b2, table in PAIRS:
            if (a2, b2) == (a, b):
                return convert(float(x) if "." in x else int(x), a, b, table)
    if " in " in query:                                 # bases: "255 in binary"
        n, _, name = query.split(" ")
        return format(int(n), "b") if name == "binary" else format(int(n), "x")
    # arithmetic: "a + b", "a * b", "a - b"
    a, op, b = int(parts[0]), parts[1], int(parts[2])
    return str({"+": a + b, "-": a - b, "*": a * b}[op])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--chat_dir", default=None, help="data_chat from prepare_chat_sft.py: plain chat, no tools")
    ap.add_argument("--n", type=int, default=3000, help="tool examples")
    ap.add_argument("--chat_ratio", type=float, default=1.0, help="plain chat examples per tool example")
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    docs = [tool_example(rng) for _ in range(a.n)]
    if a.chat_dir:
        chat = (Path(a.chat_dir) / "train.txt").read_text(encoding="utf-8").split("\n\n\n")
        chat = [d.strip() for d in chat if d.strip().startswith("<|user|>") and "[[tool" not in d]
        docs += rng.sample(chat, min(len(chat), int(a.n * a.chat_ratio)))
    rng.shuffle(docs)
    k = max(1, int(len(docs) * a.val_frac))
    val, train = docs[:k], docs[k:]

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.txt").write_text("\n\n\n".join(train) + "\n", encoding="utf-8")
    (out / "val.txt").write_text("\n\n\n".join(val) + "\n", encoding="utf-8")
    print(f"{len(train)} train, {len(val)} val documents -> {out}")


if __name__ == "__main__":
    main()
