"""
Tiny AI: a character-level Recurrent Neural Network (RNN), from scratch in NumPy.

It reads a text file, learns to predict the next character, then generates
new text in the same style.

Usage:
    python model.py                 # train on the built-in sample text
    python model.py mytext.txt      # train on your own text (bigger = better)
"""
import sys
import numpy as np

SAMPLE_TEXT = """\
The cat sat on the mat. The dog sat on the log. The bird sat in the tree.
A cat likes to nap in the sun. A dog likes to run in the park.
The sun is warm and the sky is blue. The tree is tall and green.
The cat and the dog are friends. They play in the park all day.
When the sun goes down, the cat sleeps on the mat and the dog sleeps on the log.
""" * 20

# ---------------- data ----------------
text = open(sys.argv[1], encoding="utf-8").read() if len(sys.argv) > 1 else SAMPLE_TEXT
chars = sorted(set(text))
V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
print(f"Training on {len(text):,} characters, vocabulary of {V} unique characters.")

# ---------------- model ----------------
H = 128          # hidden size (the "memory" of the network)
SEQ = 25         # how many characters to look at per training step
LR = 0.1         # learning rate
rng = np.random.default_rng(0)

Wxh = rng.standard_normal((H, V)) * 0.01   # input  -> hidden
Whh = rng.standard_normal((H, H)) * 0.01   # hidden -> hidden (memory)
Why = rng.standard_normal((V, H)) * 0.01   # hidden -> output
bh = np.zeros((H, 1))
by = np.zeros((V, 1))
params = [Wxh, Whh, Why, bh, by]
mem = [np.zeros_like(p) for p in params]   # Adagrad memory


def step(inputs, targets, hprev):
    """Forward + backward pass. Returns loss, gradients, last hidden state."""
    xs, hs, ps = {}, {-1: hprev}, {}
    loss = 0.0
    for t, ix in enumerate(inputs):
        xs[t] = np.zeros((V, 1)); xs[t][ix] = 1
        hs[t] = np.tanh(Wxh @ xs[t] + Whh @ hs[t - 1] + bh)
        y = Why @ hs[t] + by
        ps[t] = np.exp(y - y.max()); ps[t] /= ps[t].sum()
        loss -= np.log(ps[t][targets[t], 0])

    grads = [np.zeros_like(p) for p in params]
    dWxh, dWhh, dWhy, dbh, dby = grads
    dhnext = np.zeros_like(hprev)
    for t in reversed(range(len(inputs))):
        dy = ps[t].copy(); dy[targets[t]] -= 1
        dWhy += dy @ hs[t].T; dby += dy
        dh = Why.T @ dy + dhnext
        draw = (1 - hs[t] ** 2) * dh
        dbh += draw; dWxh += draw @ xs[t].T; dWhh += draw @ hs[t - 1].T
        dhnext = Whh.T @ draw
    for g in grads:
        np.clip(g, -5, 5, out=g)   # prevent exploding gradients
    return loss, grads, hs[len(inputs) - 1]


def generate(seed_char, n, temperature=0.8):
    """Let the trained model write n characters."""
    h = np.zeros((H, 1))
    x = np.zeros((V, 1)); x[stoi[seed_char]] = 1
    out = [seed_char]
    for _ in range(n):
        h = np.tanh(Wxh @ x + Whh @ h + bh)
        y = (Why @ h + by) / temperature
        p = np.exp(y - y.max()); p /= p.sum()
        ix = rng.choice(V, p=p.ravel())
        x = np.zeros((V, 1)); x[ix] = 1
        out.append(itos[ix])
    return "".join(out)


# ---------------- training ----------------
data = [stoi[c] for c in text]
smooth_loss = -np.log(1.0 / V) * SEQ
pos, h = 0, np.zeros((H, 1))
ITERS = 3000
for it in range(ITERS + 1):
    if pos + SEQ + 1 >= len(data):
        pos, h = 0, np.zeros((H, 1))
    loss, grads, h = step(data[pos:pos + SEQ], data[pos + 1:pos + SEQ + 1], h)
    smooth_loss = smooth_loss * 0.999 + loss * 0.001
    for p, g, m in zip(params, grads, mem):
        m += g * g
        p -= LR * g / np.sqrt(m + 1e-8)
    pos += SEQ
    if it % 1000 == 0:
        print(f"\n--- step {it}, loss {smooth_loss:.2f} ---")
        print(generate(text[0], 150))

np.savez("weights.npz", Wxh=Wxh, Whh=Whh, Why=Why, bh=bh, by=by)
print("\nSaved trained weights to weights.npz")
