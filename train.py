"""
Train the Mini-GPT on data/train.txt, evaluate on data/val.txt.

  python train.py                    # defaults below
  python train.py --iters 3000 --lr 1e-3

Saves the best checkpoint by validation loss to checkpoints/model.pt,
the tokenizer to checkpoints/tokenizer.json, and the loss curve to
checkpoints/losses.csv.
"""
import argparse, math, os, time
import torch
from bpe import BPETokenizer
from model import GPT, GPTConfig, checkpoint_dict

p = argparse.ArgumentParser()
p.add_argument("--iters", type=int, default=2500)
p.add_argument("--batch_size", type=int, default=32)
p.add_argument("--block_size", type=int, default=256)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--min_lr", type=float, default=1e-4)
p.add_argument("--warmup", type=int, default=100)
p.add_argument("--weight_decay", type=float, default=0.1)
p.add_argument("--dropout", type=float, default=0.2)
p.add_argument("--n_layer", type=int, default=4)
p.add_argument("--n_head", type=int, default=4)
p.add_argument("--n_embd", type=int, default=192)
p.add_argument("--merges", type=int, default=1000)
p.add_argument("--eval_every", type=int, default=100)
p.add_argument("--patience", type=int, default=6, help="evals without improvement before stopping")
args = p.parse_args()

torch.manual_seed(1337)
torch.set_num_threads(os.cpu_count())
os.makedirs("checkpoints", exist_ok=True)

# ---------- tokenizer + data ----------
train_text, val_text = open("data/train.txt").read(), open("data/val.txt").read()
tok_path = "checkpoints/tokenizer.json"
tok = BPETokenizer.train(train_text, args.merges, verbose=False)   # trained on train split only
tok.save(tok_path)
train_ids = torch.tensor(tok.encode(train_text), dtype=torch.long)
val_ids = torch.tensor(tok.encode(val_text), dtype=torch.long)
print(f"vocab {len(tok)} | train {len(train_ids):,} tokens | val {len(val_ids):,} tokens")

B, T = args.batch_size, args.block_size

def get_batch():
    ix = torch.randint(len(train_ids) - T - 1, (B,))
    x = torch.stack([train_ids[i:i + T] for i in ix])
    y = torch.stack([train_ids[i + 1:i + T + 1] for i in ix])
    return x, y

@torch.no_grad()
def evaluate(model):
    """Validation loss over the *entire* held-out set; train loss on 16 random batches."""
    model.eval()
    starts = range(0, len(val_ids) - T - 1, T)
    vl = []
    for k in range(0, len(starts), B):
        s = starts[k:k + B]
        x = torch.stack([val_ids[i:i + T] for i in s])
        y = torch.stack([val_ids[i + 1:i + T + 1] for i in s])
        vl.append(model(x, y)[1].item() * len(s))
    val = sum(vl) / len(starts)
    tr = sum(model(*get_batch())[1].item() for _ in range(16)) / 16
    model.train()
    return tr, val

# ---------- model ----------
cfg = GPTConfig(vocab_size=len(tok), block_size=T, n_layer=args.n_layer,
                n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout)
model = GPT(cfg)
opt = model.configure_optimizer(args.lr, args.weight_decay)
print(f"model: {model.num_params() / 1e6:.2f}M parameters | "
      f"{args.n_layer} layers, {args.n_head} heads, {args.n_embd} dim, context {T}")
print(f"one epoch = {len(train_ids) // (B * T)} steps")

def lr_at(it):
    if it < args.warmup:
        return args.lr * (it + 1) / args.warmup
    prog = (it - args.warmup) / max(1, args.iters - args.warmup)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * prog))

# ---------- train ----------
log = open("checkpoints/losses.csv", "w")
log.write("step,train_loss,val_loss,lr\n")
best, bad, t0 = float("inf"), 0, time.time()
for it in range(args.iters + 1):
    lr = lr_at(it)
    for g in opt.param_groups:
        g["lr"] = lr
    if it % args.eval_every == 0 or it == args.iters:
        tr, va = evaluate(model)
        log.write(f"{it},{tr:.4f},{va:.4f},{lr:.6f}\n"); log.flush()
        mark = ""
        if va < best:
            best, bad, mark = va, 0, "  * saved"
            torch.save(checkpoint_dict(model, it, va), "checkpoints/model.pt")
        else:
            bad += 1
        print(f"step {it:5d} | train {tr:.3f} | val {va:.3f} (ppl {math.exp(va):6.1f}) "
              f"| lr {lr:.2e} | {time.time() - t0:5.0f}s{mark}", flush=True)
        if bad >= args.patience:
            print(f"early stop: val loss has not improved for {bad} evals")
            break
    x, y = get_batch()
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

print(f"best val loss {best:.3f} (perplexity {math.exp(best):.1f}); checkpoint in checkpoints/model.pt")
