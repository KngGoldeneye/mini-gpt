"""
Build training data for a chat model that calls tools (v6 Tools):

  python prepare_tool_sft.py --out_dir data_tools --chat_dir data_chat --n 6000

Each tool example is one chat turn in the form the page uses when a model writes a tool call
(web/tools.js: parseToolCall, resultTag, nextToolCall). The model writes the call and stops;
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

Each task has several question phrasings, and units appear under their short and full names
(the names web/tools.js accepts). The queries use the same spellings the page accepts.
The results are computed with the same formulas as web/tools.js; tests/tool_data_check.mjs
re-runs every call through the page's route() to check that they agree.

Writes out_dir/train.txt and val.txt. Train with train.py --loss_on assistant, as for the chat models.
"""
import argparse, random
from decimal import Decimal
from pathlib import Path

# Unit names and factors: the same as the tables in web/tools.js (factor to metre, gram or litre).
UNITS = {
    "length": {1: ["m", "meter", "meters", "metre", "metres"],
               1000: ["km", "kilometer", "kilometers", "kilometre", "kilometres"],
               0.01: ["cm", "centimeter", "centimeters", "centimetre", "centimetres"],
               1609.344: ["mile", "miles", "mi"],
               0.9144: ["yard", "yards", "yd"],
               0.3048: ["foot", "feet", "ft"],
               0.0254: ["inch", "inches"]},
    "mass": {1: ["g", "gram", "grams", "gramme", "grammes"],
             1000: ["kg", "kilo", "kilos", "kilogram", "kilograms", "kilogramme", "kilogrammes"],
             0.001: ["mg", "milligram", "milligrams"],
             453.59237: ["lb", "lbs", "pound", "pounds"],
             28.349523125: ["oz", "ounce", "ounces"]},
    "volume": {1: ["l", "liter", "liters", "litre", "litres"],
               0.001: ["ml", "milliliter", "milliliters", "millilitre", "millilitres"],
               0.2365882365: ["cup", "cups"],
               0.473176473: ["pint", "pints"],
               0.946352946: ["quart", "quarts"],
               3.785411784: ["gal", "gallon", "gallons"]},
}
TEMP = {"C": ["c", "celsius", "centigrade"], "F": ["f", "fahrenheit"]}
BASES = {"binary": ["binary", "bin"], "hex": ["hex", "hexadecimal"], "decimal": ["decimal", "dec"]}


def factor_of(name):
    for kind in UNITS.values():
        for factor, names in kind.items():
            if name in names:
                return factor
    raise KeyError(name)


def fmt6(v):
    """The page's String(+v.toPrecision(6)): shortest digits, plain decimal notation for small values too."""
    f = float(f"{v:.6g}")
    if f.is_integer():
        return str(int(f))
    return format(Decimal(repr(f)), "f")


def convert(x, a, b):
    """x in unit a -> unit b, as web/tools.js computes it."""
    if a in TEMP_OF and b in TEMP_OF:
        ca = x if TEMP_OF[a] == "C" else (x - 32) * 5 / 9
        return fmt6(ca if TEMP_OF[b] == "C" else ca * 9 / 5 + 32)
    return fmt6(x * factor_of(a) / factor_of(b))


TEMP_OF = {n: scale for scale, names in TEMP.items() for n in names}


def arithmetic(rng):
    """Returns (question, query, answer, result)."""
    a, b = rng.randint(2, 999), rng.randint(2, 99)
    r = rng.random()
    if r < 0.25:                                        # sums
        v = a + b
        q = rng.choice([f"What is {a} + {b}?", f"Calculate {a} + {b}.", f"Add {a} and {b}.",
                        f"What is {a} plus {b}?", f"What do you get when you add {a} and {b}?"])
        return q, f"{a} + {b}", f"{a} plus {b} is {v}.", str(v)
    if r < 0.45:                                        # products
        v = a * b
        q = rng.choice([f"What is {a} * {b}?", f"What is {a} times {b}?", f"Multiply {a} by {b}.",
                        f"What is {a} multiplied by {b}?"])
        return q, f"{a} * {b}", f"{a} times {b} is {v}.", str(v)
    if r < 0.6:                                         # differences, kept non-negative
        a, b = max(a, b), min(a, b)
        v = a - b
        q = rng.choice([f"What is {a} - {b}?", f"What is {a} minus {b}?", f"Subtract {b} from {a}."])
        return q, f"{a} - {b}", f"{a} minus {b} is {v}.", str(v)
    if r < 0.7:                                         # exact divisions
        b = rng.randint(2, 20)
        a = b * rng.randint(2, 50)
        v = a // b
        q = rng.choice([f"What is {a} / {b}?", f"What is {a} divided by {b}?"])
        return q, f"{a} / {b}", f"{a} divided by {b} is {v}.", str(v)
    if r < 0.8:                                         # word problems
        v = a + b
        return (rng.choice([f"I have {a} apples and I buy {b} more. How many do I have now?",
                            f"I have {a} stickers and my friend gives me {b}. How many stickers do I have?"]),
                f"{a} + {b}", f"You have {v} in total.", str(v))
    if r < 0.9:
        v = a * b
        return (rng.choice([f"A box holds {a} pens. How many pens are in {b} boxes?",
                            f"If I buy {b} notebooks at {a} cents each, how many cents do I spend?"]),
                f"{a} * {b}", f"That comes to {v} in total.", str(v))
    a, b = max(a, b), min(a, b)
    v = a - b
    return (f"There were {a} people and {b} left. How many are still here?",
            f"{a} - {b}", f"{v} people are still here.", str(v))


def units(rng):
    """Returns (question, query, answer, result)."""
    if rng.random() < 0.25:                             # temperature
        a, b = rng.choice([("C", "F"), ("F", "C")])
        x = rng.randint(-20, 100)
        ua, ub = rng.choice(TEMP[a]), rng.choice(TEMP[b])
        v = convert(x, ua, ub)
        query = f"{x} {ua} to {ub}"
        frame = rng.choice([f"What is {x} degrees {_full(a)} in {_full(b)}?", f"Convert {x} {ua} to {ub}.",
                            f"How many degrees {_full(b)} is {x} degrees {_full(a)}?"])
        return frame, query, f"{x} {ua} is {v} {ub}.", v
    kind = rng.choice(["length", "mass", "volume"])
    table = UNITS[kind]
    ka, kb = rng.sample(list(table.keys()), 2)
    ua, ub = rng.choice(table[ka]), rng.choice(table[kb])
    x = rng.randint(1, 200)
    v = convert(x, ua, ub)
    query = f"{x} {ua} to {ub}"
    frame = rng.choice([f"Convert {x} {ua} to {ub}.", f"How many {ub} is {x} {ua}?",
                        f"What is {x} {ua} in {ub}?", f"How many {ub} are in {x} {ua}?"])
    return frame, query, f"{x} {ua} is {v} {ub}.", v


def _full(scale):
    return {"C": "Celsius", "F": "Fahrenheit"}[scale]


def base(rng):
    """Returns (question, query, answer, result)."""
    r = rng.random()
    if r < 0.6:                                         # decimal -> binary or hex
        n = rng.randint(2, 4095)
        name = rng.choice(["binary", "hex"])
        target = rng.choice(BASES[name])
        v = format(n, "b") if name == "binary" else format(n, "x")
        q = rng.choice([f"What is {n} in {target}?", f"Write {n} in {target}.", f"Convert {n} to {target}."])
        return q, f"{n} in {target}", f"{n} in {name} is {v}.", v
    n = rng.randint(2, 4095)                            # hex -> decimal
    h = format(n, "x")
    q = rng.choice([f"What is {h} in decimal, where {h} is hexadecimal?",
                    f"Convert the hex number {h} to decimal."])
    return q, f"{h} hex to decimal", f"{h} in hexadecimal is {n} in decimal.", str(n)


def tool_example(rng):
    r = rng.random()
    question, query, answer, value = arithmetic(rng) if r < 0.6 else units(rng) if r < 0.9 else base(rng)
    return (f"<|user|>\n{question}\n<|assistant|>\n[[tool: {query}]]\n[[result: {value}]]\n"
            f"{answer}\n<|endoftext|>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--chat_dir", default=None, help="data_chat from prepare_chat_sft.py: plain chat, no tools")
    ap.add_argument("--n", type=int, default=6000, help="tool examples")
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
