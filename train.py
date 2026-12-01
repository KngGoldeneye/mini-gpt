"""
Train Mini-GPT v2 on data/train.txt, evaluate on data/val.txt.

  python train.py                       # defaults below
  python train.py --iters 3000 --lr 8e-4
  python train.py --reuse_tokenizer --resume   # continue after an interruption

Saves the best checkpoint by validation loss to checkpoints/model.pt,
the tokenizer to checkpoints/tokenizer.json, and the train/val loss and
validation perplexity curve to checkpoints/losses.csv.
"""
import argparse, math, os, time
import torch
from bpe import BPETokenizer
from model import GPT, GPTConfig, checkpoint_dict

p = argparse.ArgumentParser()
p.add_argument("--iters", type=int, default=1600)
p.add_argument("--batch_size", type=int, default=16)
p.add_argument("--block_size", type=int, default=512)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--min_lr", type=float, default=1e-4)
p.add_argument("--warmup", type=int, default=150)
p.add_argument("--weight_decay", type=float, default=0.1)
p.add_argument("--grad_clip", type=float, default=1.0)
p.add_argument("--dropout", type=float, default=0.15)
p.add_argument("--short_block", type=int, default=256,
               help="train at this shorter context first (faster), then switch to --block_size")
p.add_argument("--short_frac", type=float, default=0.7, help="fraction of steps at --short_block")
p.add_argument("--n_layer", type=int, default=6)
p.add_argument("--n_head", type=int, default=6)
p.add_argument("--n_embd", type=int, default=288)
p.add_argument("--mlp_hidden", type=int, default=576)
p.add_argument("--merges", type=int, default=3000)
p.add_argument("--eval_every", type=int, default=100)
p.add_argument("--eval_windows", type=int, default=128, help="fixed validation windows per eval")
p.add_argument("--patience", type=int, default=5, help="evals without improvement before stopping")
p.add_argument("--reuse_tokenizer", action="store_true", help="load checkpoints/tokenizer.json")
p.add_argument("--resume", action="store_true",
               help="continue from checkpoints/model.pt (+ optim.pt if present) on the same schedule")
p.add_argument("--rewarm", type=int, default=50, help="LR re-warmup steps when resuming without optimizer state")
args = p.parse_args()

torch.manual_seed(1337)
torch.set_num_threads(os.cpu_count())
os.makedirs("checkpoints", exist_ok=True)

# ---------- tokenizer + data ----------
train_text, val_text = open("data/train.txt").read(), open("data/val.txt").read()
tok_path = "checkpoints/tokenizer.json"
if args.reuse_tokenizer and os.path.exists(tok_path):
    tok = BPETokenizer.load(tok_path)
else:
    t0 = time.time()
    tok = BPETokenizer.train(train_text, args.merges, verbose=False)   # train split only
    tok.save(tok_path)
    print(f"tokenizer: {args.merges} merges in {time.time() - t0:.0f}s")
train_ids = torch.tensor(tok.encode(train_text), dtype=torch.long)
val_ids = torch.tensor(tok.encode(val_text), dtype=torch.long)
print(f"vocab {len(tok)} | train {len(train_ids):,} tokens ({len(train_text) / len(train_ids):.2f} chars/token)"
      f" | val {len(val_ids):,} tokens")

B, T = args.batch_size, args.block_size
# fixed, evenly spaced validation windows: the same text is scored at every eval
n_win = min(args.eval_windows, (len(val_ids) - 1) // T)
val_starts = torch.linspace(0, len(val_ids) - T - 2, n_win).long().tolist()


def get_batch(t=T):
    # same number of tokens per step whatever the context length
    b = B * T // t
    ix = torch.randint(len(train_ids) - t - 1, (b,))
    x = torch.stack([train_ids[i:i + t] for i in ix])
    y = torch.stack([train_ids[i + 1:i + t + 1] for i in ix])
    return x, y


short_until = int(args.iters * args.short_frac) if args.short_block < T else 0


@torch.no_grad()
def evaluate(model):
    model.eval()
    tot = 0.0
    for k in range(0, len(val_starts), B):
        s = val_starts[k:k + B]
        x = torch.stack([val_ids[i:i + T] for i in s])
        y = torch.stack([val_ids[i + 1:i + T + 1] for i in s])
        tot += model(x, y)[1].item() * len(s)
    val = tot / len(val_starts)
    tr = sum(model(*get_batch())[1].item() for _ in range(8)) / 8
    model.train()
    return tr, val


# ---------- model ----------
cfg = GPTConfig(vocab_size=len(tok), block_size=T, n_layer=args.n_layer, n_head=args.n_head,
                n_embd=args.n_embd, mlp_hidden=args.mlp_hidden, dropout=args.dropout)
model = GPT(cfg)
opt = model.configure_optimizer(args.lr, args.weight_decay)
start_it, best, rewarm_until = 0, float("inf"), 0
if args.resume:
    ck = torch.load("checkpoints/model.pt", map_location="cpu")
    model.load_state_dict(ck["model"])
    start_it, best = ck["step"] + 1, ck["val_loss"]
    if os.path.exists("checkpoints/optim.pt"):
        opt.load_state_dict(torch.load("checkpoints/optim.pt", map_location="cpu"))
        note = "with optimizer state"
    else:
        rewarm_until = start_it + args.rewarm
        note = f"without optimizer state (re-warming LR over {args.rewarm} steps)"
    print(f"resuming from step {ck['step']} (val loss {best:.3f}) {note}")
print(f"model: {model.num_params() / 1e6:.2f}M parameters | {args.n_layer} layers, {args.n_head} heads, "
      f"d_model {args.n_embd}, SwiGLU {args.mlp_hidden}, context {T}, RoPE + RMSNorm")
print(f"one epoch = {len(train_ids) // (B * T)} steps; validating on {n_win * T:,} tokens at context {T}")
if short_until:
    print(f"context schedule: {args.short_block} tokens for steps 0-{short_until - 1}, then {T}")


def lr_at(it):
    if it < rewarm_until:                        # fresh Adam moments after a resume: ease back in
        return lr_at_schedule(it) * (it - start_it + 1) / args.rewarm
    return lr_at_schedule(it)


def lr_at_schedule(it):
    if it < args.warmup:
        return args.lr * (it + 1) / args.warmup
    prog = min(1.0, (it - args.warmup) / max(1, args.iters - args.warmup))
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * prog))


# ---------- train ----------
if args.resume and os.path.exists("checkpoints/losses.csv"):
    kept = [l for l in open("checkpoints/losses.csv").read().splitlines()[1:] if int(l.split(",")[0]) < start_it]
    log = open("checkpoints/losses.csv", "w")
    log.write("step,train_loss,val_loss,val_ppl,lr\n" + "".join(l + "\n" for l in kept))
else:
    log = open("checkpoints/losses.csv", "w")
    log.write("step,train_loss,val_loss,val_ppl,lr\n")
bad, t0 = 0, time.time()
for it in range(start_it, args.iters + 1):
    lr = lr_at(it)
    for g in opt.param_groups:
        g["lr"] = lr
    if (it % args.eval_every == 0 and it >= start_it) or it == args.iters:
        tr, va = evaluate(model)
        log.write(f"{it},{tr:.4f},{va:.4f},{math.exp(va):.2f},{lr:.6f}\n"); log.flush()
        mark = ""
        if va < best:
            best, bad, mark = va, 0, "  * saved"
            torch.save(checkpoint_dict(model, it, va), "checkpoints/model.pt")
            torch.save(opt.state_dict(), "checkpoints/optim.pt")   # for exact resumes (not in git)
        else:
            bad += 1
        print(f"step {it:5d} | train {tr:.3f} | val {va:.3f} | val ppl {math.exp(va):7.2f} "
              f"| lr {lr:.2e} | {time.time() - t0:5.0f}s{mark}", flush=True)
        if bad >= args.patience:
            print(f"early stop: val loss has not improved for {bad} evals")
            break
    if it == short_until and short_until and it > start_it:
        print(f"step {it:5d} | switching to the full {T}-token context", flush=True)
    x, y = get_batch(args.short_block if it < short_until else T)
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
    opt.step()

print(f"best val loss {best:.3f} (perplexity {math.exp(best):.2f}); checkpoint in checkpoints/model.pt")
