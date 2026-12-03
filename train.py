"""
Train Mini-GPT on <data_dir>/train.txt, evaluate on <data_dir>/val.txt.
Defaults are the v3 model (8 layers, 8 heads, d_model 384, 4,096 BPE merges, ~15.8M params).

  python train.py                                # local: data/ -> checkpoints/
  python train.py --iters 3000 --lr 8e-4
  python train.py --reuse_tokenizer --resume     # continue after an interruption
  python train.py --out_dir /content/drive/MyDrive/tiny_model   # e.g. Google Colab

Supervised fine-tuning (v3 Pro): start from a trained checkpoint instead of random weights.
  python prepare_sft.py                          # -> data_sft/train.txt, data_sft/val.txt
  python train.py --finetune /path/to/v3_plus/model.pt --data_dir data_sft --out_dir checkpoints_pro
--finetune loads the weights and the tokenizer.json next to them (or --tokenizer), adds
the <|endoftext|> token (one new embedding row, initialised to the mean embedding), keeps
the checkpoint's architecture, and starts from step 0 with a fresh optimizer. Its defaults
are gentler: --lr 1e-4 --min_lr 1e-5 --iters 1500 --warmup 100 --dropout 0.1, full context.

Custom dataset folders (e.g. exported by miniGPT Studio / mini-trainer) work as --data_dir:
  python train.py --data_dir path/to/my_dataset --out_dir runs/my_run
They need train.txt (val.txt is recommended; without it 5% of train.txt is held out).
Files are read as UTF-8. A tokenizer is reused instead of trained when --tokenizer names
one, or when the folder holds a tokenizer.json (--new_tokenizer trains one anyway). Chat
markers in the text (<|user|>, <|assistant|>, <|endoftext|>) become single tokens.
--grad_accum N accumulates N micro-batches per step; creating <out_dir>/.stop pauses
cleanly (saves last.pt and final.pt; continue with --resume). See custom_data.py.

Paths and device come from runtime.py: --data_dir / MINI_GPT_DATA_DIR,
--out_dir / MINI_GPT_OUT_DIR, --device / MINI_GPT_DEVICE (auto = cuda > tpu > mps > cpu).
Mixed precision: float16 + gradient scaling on CUDA; bfloat16 on TPU, through
PyTorch/XLA ("xla" device) or the native PyTorch "tpu" device.

Everything is written to the output directory as training goes, so a
disconnect loses at most --save_every steps:
  model.pt        best weights by validation loss (what generate.py / export_web.py use)
  last.pt         latest weights + optimizer state, every --save_every steps (for --resume)
  final.pt        weights at the last step, written when training ends
  tokenizer.json  the BPE tokenizer
  losses.csv      train/val loss and validation perplexity
Files are saved atomically (temp file + rename), so a cut-off write can't corrupt them.
"""
import argparse, contextlib, math, os, sys, time
import torch
import custom_data
import runtime
from bpe import BPETokenizer, EOS
from model import GPT, GPTConfig, checkpoint_dict

p = argparse.ArgumentParser()
p.add_argument("--data_dir", default=None, help="folder with train.txt and val.txt (default: data)")
p.add_argument("--out_dir", default=None, help="folder for checkpoints, tokenizer, logs (default: checkpoints)")
p.add_argument("--device", default=None, help="auto (default), cuda, tpu, mps or cpu")
p.add_argument("--amp", choices=["auto", "on", "off"], default="auto",
               help="mixed precision: float16 on CUDA, bfloat16 on TPU; auto = on for CUDA and TPU")
# defaults marked "pre/ft" differ between pre-training and --finetune (see FT_DEFAULTS)
p.add_argument("--iters", type=int, default=None, help="pre/ft: 1600 / 1500")
p.add_argument("--batch_size", type=int, default=16)
p.add_argument("--grad_accum", type=int, default=1, help="micro-batches accumulated per optimizer step")
p.add_argument("--block_size", type=int, default=512, help="context length (--finetune keeps the checkpoint's)")
p.add_argument("--lr", type=float, default=None, help="pre/ft: 1e-3 / 1e-4")
p.add_argument("--min_lr", type=float, default=None, help="pre/ft: 1e-4 / 1e-5")
p.add_argument("--warmup", type=int, default=None, help="pre/ft: 150 / 100")
p.add_argument("--weight_decay", type=float, default=0.1)
p.add_argument("--grad_clip", type=float, default=1.0)
p.add_argument("--dropout", type=float, default=None, help="pre/ft: 0.15 / 0.1")
p.add_argument("--short_block", type=int, default=256,
               help="train at this shorter context first (faster on CPU), then switch to --block_size")
p.add_argument("--short_frac", type=float, default=None,
               help="fraction of steps at --short_block; 0 trains at full context throughout (pre/ft: 0.7 / 0)")
p.add_argument("--finetune", default=None, metavar="CKPT",
               help="supervised fine-tuning: start from this checkpoint (a model.pt, or the folder holding it)")
p.add_argument("--loss_on", choices=["all", "assistant"], default="all",
               help="assistant: learn only the replies inside <|assistant|> ... <|endoftext|> (chat data)")
p.add_argument("--tokenizer", default=None,
               help="reuse this tokenizer.json (or a folder holding one) instead of training a new one; "
                    "default: <data_dir>/tokenizer.json if present. With --finetune: the base model's "
                    "tokenizer (default: the one next to the checkpoint)")
p.add_argument("--new_tokenizer", action="store_true",
               help="train a new tokenizer even if <data_dir>/tokenizer.json exists")
p.add_argument("--n_layer", type=int, default=8)
p.add_argument("--n_head", type=int, default=8)
p.add_argument("--n_embd", type=int, default=384)
p.add_argument("--mlp_hidden", type=int, default=1024)
p.add_argument("--merges", type=int, default=4096)
p.add_argument("--compile", action="store_true", help="torch.compile the model (faster on GPU; ignored on TPU)")
p.add_argument("--eval_every", type=int, default=100)
p.add_argument("--save_every", type=int, default=None, help="steps between last.pt saves (default: eval_every)")
p.add_argument("--eval_windows", type=int, default=128, help="fixed validation windows per eval")
p.add_argument("--patience", type=int, default=5, help="evals without improvement before stopping")
p.add_argument("--reuse_tokenizer", action="store_true", help="load tokenizer.json from the output directory")
p.add_argument("--resume", action="store_true",
               help="continue from last.pt (or model.pt) in the output directory on the same schedule")
p.add_argument("--rewarm", type=int, default=50, help="LR re-warmup steps when resuming without optimizer state")
args = p.parse_args()
PRE_DEFAULTS = dict(iters=1600, lr=1e-3, min_lr=1e-4, warmup=150, dropout=0.15, short_frac=0.7)
FT_DEFAULTS = dict(iters=1500, lr=1e-4, min_lr=1e-5, warmup=100, dropout=0.1, short_frac=0.0)
for k, v in (FT_DEFAULTS if args.finetune else PRE_DEFAULTS).items():
    if getattr(args, k) is None:
        setattr(args, k, v)
save_every = args.save_every or args.eval_every
args.grad_accum = max(1, args.grad_accum)

# ---------- environment ----------
DATA, OUT = runtime.data_dir(args.data_dir), runtime.out_dir(args.out_dir)
dev = runtime.device(args.device)
torch.manual_seed(1337)
if dev.type == "cpu":
    torch.set_num_threads(os.cpu_count())
if dev.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True     # faster matmuls on Ampere+ (no effect on T4)
on_xla, on_tpu = runtime.is_xla(dev), runtime.is_tpu(dev)
use_amp = args.amp == "on" or (args.amp == "auto" and (dev.type == "cuda" or on_tpu))
amp_dtype = torch.bfloat16 if on_tpu else torch.float16
if use_amp and runtime.is_native_tpu(dev) and not runtime.autocast_works("tpu", amp_dtype):
    print("note: torch.autocast('tpu', bfloat16) isn't supported by this backend; training in float32")
    use_amp = False
if not use_amp:
    amp_ctx = contextlib.nullcontext
else:                                            # device_type is "cuda", "xla" or "tpu"
    amp_ctx = lambda: torch.autocast(device_type=dev.type, dtype=amp_dtype)
# float16 needs loss scaling to keep small gradients from underflowing; bfloat16 doesn't
scaler = torch.amp.GradScaler(dev.type, enabled=True) if use_amp and amp_dtype == torch.float16 else None
xm = runtime.xla() if on_xla else None
path = lambda name: os.path.join(OUT, name)
precision = f" + {'bfloat16' if amp_dtype == torch.bfloat16 else 'float16'} mixed precision" if use_amp else ""
print(f"device: {runtime.describe(dev)}{precision}")
print(f"data: {DATA}\noutput: {OUT}")
custom_data.describe(DATA)
custom_data.clear_stop(OUT)

# ---------- base checkpoint for --finetune ----------
base_ck = None
if args.finetune:
    ft = os.path.expanduser(args.finetune)
    ft_ckpt = os.path.join(ft, "model.pt") if os.path.isdir(ft) else ft
    ft_tok = args.tokenizer or os.path.join(os.path.dirname(os.path.abspath(ft_ckpt)), "tokenizer.json")
    for f in (ft_ckpt, ft_tok):
        if not os.path.exists(f):
            raise SystemExit(f"--finetune: {f} not found")
    base_ck = torch.load(ft_ckpt, map_location="cpu")
    args.block_size = base_ck["config"]["block_size"]
    print(f"fine-tuning from {ft_ckpt} (step {base_ck['step']}, val loss {base_ck['val_loss']:.3f})")

# ---------- tokenizer + data ----------
train_text, val_text = custom_data.load_splits(DATA)
markers = custom_data.markers_in(train_text, val_text)   # <|user|>, <|assistant|>, <|endoftext|>
reuse_tok = None if args.finetune or args.new_tokenizer else custom_data.find_tokenizer(DATA, args.tokenizer)


def add_specials(tok, wanted):
    """Add missing special tokens; returns the ones added."""
    new = [m for k, m in enumerate(wanted) if m not in tok.specials and m not in wanted[:k]]
    for m in new:
        tok.add_special(m)
    return new


if (args.reuse_tokenizer or args.resume) and os.path.exists(path("tokenizer.json")):
    tok = BPETokenizer.load(path("tokenizer.json"))
    missing = [m for m in markers if m not in tok.specials]
    if missing:
        print(f"warning: the data uses {', '.join(missing)} but {path('tokenizer.json')} doesn't have "
              f"them as tokens; they will be split into characters")
elif args.finetune:
    tok = BPETokenizer.load(ft_tok)                # the base model's merges, unchanged
    added = add_specials(tok, [EOS] + markers)     # + <|endoftext|> to end each answer (+ chat markers)
    tok.save(path("tokenizer.json"))
    print(f"tokenizer: {len(tok.merges)} merges from {ft_tok}" + "".join(f" + {m}" for m in added))
elif reuse_tok:
    tok = BPETokenizer.load(reuse_tok)
    had = list(tok.specials)
    added = add_specials(tok, markers)
    tok.save(path("tokenizer.json"))
    print(f"tokenizer: reusing {reuse_tok} ({len(tok.merges)} merges{', specials ' + ' '.join(had) if had else ''})"
          f"{' + added ' + ' '.join(added) if added else ''}")
else:
    t0 = time.time()
    tok = BPETokenizer.train(train_text, args.merges, verbose=False, specials=markers)   # train split only
    tok.save(path("tokenizer.json"))
    print(f"tokenizer: {len(tok.merges)} merges in {time.time() - t0:.0f}s"
          f"{' + ' + ' '.join(markers) if markers else ''}")
train_ids = torch.tensor(tok.encode(train_text), dtype=torch.long)
val_ids = torch.tensor(tok.encode(val_text), dtype=torch.long)
if tok.eos_id is not None and EOS in markers:
    print(f"examples: train {train_text.count(EOS):,} | val {val_text.count(EOS):,}")
print(f"vocab {len(tok)} | train {len(train_ids):,} tokens ({len(train_text) / max(1, len(train_ids)):.2f} chars/token)"
      f" | val {len(val_ids):,} tokens")

# --loss_on assistant: targets outside the assistant replies are ignored (-100) by the loss
if args.loss_on == "assistant":
    asst_id, end_id = tok.stoi[custom_data.ASSISTANT], tok.stoi[custom_data.END]
    train_mask = torch.tensor(custom_data.assistant_mask(train_ids.tolist(), asst_id, end_id))
    val_mask = torch.tensor(custom_data.assistant_mask(val_ids.tolist(), asst_id, end_id))
    print(f"loss on assistant replies: {int(train_mask.sum()):,} of {len(train_ids):,} train tokens, "
          f"{int(val_mask.sum()):,} of {len(val_ids):,} val tokens")
else:
    train_mask = val_mask = None

B, T = args.batch_size, args.block_size
# fixed, evenly spaced validation windows: the same text is scored at every eval
custom_data.check_lengths(len(train_ids), len(val_ids), T)
val_starts = custom_data.eval_starts(len(val_ids), T, args.eval_windows)
n_win = len(val_starts)


def get_batch(t=T):
    # same number of tokens per step whatever the context length
    b = B * T // t
    ix = torch.randint(len(train_ids) - t - 1, (b,))
    x = torch.stack([train_ids[i:i + t] for i in ix])
    y = torch.stack([train_ids[i + 1:i + t + 1] for i in ix])
    if train_mask is not None:
        y = y.masked_fill(~torch.stack([train_mask[i + 1:i + t + 1] for i in ix]), -100)
    if dev.type == "cuda":
        return x.pin_memory().to(dev, non_blocking=True), y.pin_memory().to(dev, non_blocking=True)
    return x.to(dev), y.to(dev)


short_until = int(args.iters * args.short_frac) if args.short_block < T else 0


@torch.no_grad()
def evaluate(model):
    model.eval()
    tot = 0.0
    with amp_ctx():
        for k in range(0, len(val_starts), B):
            s = val_starts[k:k + B]
            x = torch.stack([val_ids[i:i + T] for i in s]).to(dev)
            y = torch.stack([val_ids[i + 1:i + T + 1] for i in s])
            if val_mask is not None:
                y = y.masked_fill(~torch.stack([val_mask[i + 1:i + T + 1] for i in s]), -100)
            y = y.to(dev)
            tot += model(x, y)[1].item() * len(s)
        tr = sum(model(*get_batch())[1].item() for _ in range(8)) / 8
    model.train()
    runtime.synchronize(dev)                     # finish queued work so the logged time is accurate
    return tr, tot / len(val_starts)


# ---------- model ----------
if base_ck is not None:                 # architecture comes from the base checkpoint
    cfg = GPTConfig(**{**base_ck["config"], "vocab_size": len(tok), "dropout": args.dropout})
    args.n_layer, args.n_head, args.n_embd, args.mlp_hidden = cfg.n_layer, cfg.n_head, cfg.n_embd, cfg.mlp_hidden
else:
    cfg = GPTConfig(vocab_size=len(tok), block_size=T, n_layer=args.n_layer, n_head=args.n_head,
                    n_embd=args.n_embd, mlp_hidden=args.mlp_hidden, dropout=args.dropout)
raw_model = GPT(cfg)
if base_ck is not None:
    sd = dict(base_ck["model"])
    emb = sd["tok_emb.weight"]
    if emb.shape[0] < cfg.vocab_size:       # new special-token rows start at the mean embedding
        extra = emb.mean(0, keepdim=True).expand(cfg.vocab_size - emb.shape[0], -1)
        emb = torch.cat([emb, extra])
        print(f"embedding: {base_ck['config']['vocab_size']} -> {cfg.vocab_size} rows (new rows = mean embedding)")
    sd["tok_emb.weight"] = sd["head.weight"] = emb
    raw_model.load_state_dict(sd)
raw_model = raw_model.to(dev)          # checkpoints always come from the uncompiled module
opt = raw_model.configure_optimizer(args.lr, args.weight_decay)
model = raw_model
start_it, best, bad, rewarm_until, from_last = 0, float("inf"), 0, 0, False
if args.resume:
    if os.path.exists(path("last.pt")):                      # exact resume
        # load on CPU first: works whatever device saved it (CUDA, TPU, CPU), then
        # load_state_dict copies the weights and optimizer state onto this device
        ck = torch.load(path("last.pt"), map_location="cpu")
        raw_model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if ck.get("scaler") and scaler is not None:
            scaler.load_state_dict(ck["scaler"])      # a CUDA run's loss scale; unused on TPU
        start_it, best, bad = ck["step"] + 1, ck["best_val_loss"], ck.get("bad_evals", 0)
        from_last = True        # last.pt is written right after the eval at start_it, so skip repeating it
        note = "from last.pt with optimizer state"
    elif os.path.exists(path("model.pt")):                   # resume from the best weights only
        ck = torch.load(path("model.pt"), map_location="cpu")
        raw_model.load_state_dict(ck["model"])
        start_it, best = ck["step"] + 1, ck["val_loss"]
        if os.path.exists(path("optim.pt")):
            opt.load_state_dict(torch.load(path("optim.pt"), map_location="cpu"))
            note = "from model.pt with optimizer state"
        else:
            rewarm_until = start_it + args.rewarm
            note = f"from model.pt without optimizer state (re-warming LR over {args.rewarm} steps)"
    else:
        raise SystemExit(f"--resume: no last.pt or model.pt in {OUT}")
    print(f"resuming at step {start_it} {note}; best val loss so far {best:.3f}")
if args.compile and on_tpu:
    print("note: --compile ignored on TPU")
elif args.compile:
    model = torch.compile(raw_model)
print(f"model: {raw_model.num_params() / 1e6:.2f}M parameters | {args.n_layer} layers, {args.n_head} heads, "
      f"d_model {args.n_embd}, SwiGLU {args.mlp_hidden}, context {T}, RoPE + RMSNorm")
print(f"one epoch = {max(1, len(train_ids) // (B * args.grad_accum * T))} steps; validating on {n_win * T:,} tokens at context {T}")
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


def save_last(it):
    runtime.atomic_save({**checkpoint_dict(raw_model, it, best), "optimizer": opt.state_dict(),
                         "scaler": scaler.state_dict() if scaler is not None else None,
                         "best_val_loss": best, "bad_evals": bad, "args": vars(args)}, path("last.pt"))


# ---------- train ----------
header = "step,train_loss,val_loss,val_ppl,lr\n"
kept = []
if args.resume and os.path.exists(path("losses.csv")):
    keep_upto = start_it if from_last else start_it - 1
    kept = [l for l in custom_data.read_text(path("losses.csv")).splitlines()[1:] if l and int(l.split(",")[0]) <= keep_upto]
log = open(path("losses.csv"), "w")
log.write(header + "".join(l + "\n" for l in kept)); log.flush()

t0, it, stopped_early = time.time(), start_it, False
for it in range(start_it, args.iters + 1):
    lr = lr_at(it)
    for g in opt.param_groups:
        g["lr"] = lr
    already_done = from_last and it == start_it and any(l.startswith(f"{it},") for l in kept)
    if (it % args.eval_every == 0 or it == args.iters) and not already_done:
        tr, va = evaluate(model)
        log.write(f"{it},{tr:.4f},{va:.4f},{math.exp(va):.2f},{lr:.6f}\n"); log.flush()
        mark = ""
        if va < best:
            best, bad, mark = va, 0, "  * best saved"
            runtime.atomic_save(checkpoint_dict(raw_model, it, va), path("model.pt"))
        else:
            bad += 1
        print(f"step {it:5d} | train {tr:.3f} | val {va:.3f} | val ppl {math.exp(va):7.2f} "
              f"| lr {lr:.2e} | {time.time() - t0:5.0f}s{mark}", flush=True)
        if bad >= args.patience:
            print(f"early stop: val loss has not improved for {bad} evals")
            stopped_early = True
            break
    if it == args.iters:
        break                                    # final eval done; no extra step
    if it % save_every == 0 and it > start_it:
        save_last(it - 1)                        # weights after step it-1 = state before step it
    if it == short_until and short_until and it > start_it:
        print(f"step {it:5d} | switching to the full {T}-token context", flush=True)
    ctx_len = args.short_block if it < short_until else T
    opt.zero_grad(set_to_none=True)
    for _ in range(args.grad_accum):             # micro-batches; gradients add up
        x, y = get_batch(ctx_len)
        with amp_ctx():
            _, loss = model(x, y)
        loss = loss / args.grad_accum
        if scaler is not None:                   # CUDA float16
            scaler.scale(loss).backward()
        else:
            loss.backward()
        if on_xla and args.grad_accum > 1:
            runtime.sync(dev)                    # keep each micro-batch graph small
    if scaler is not None:
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
        scaler.step(opt)
        scaler.update()
    else:                                        # TPU bfloat16 (XLA or native), MPS / CPU float32
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
        if on_xla:
            xm.optimizer_step(opt)               # all-reduces gradients across cores, then steps
        else:
            opt.step()                           # CUDA-less eager devices, incl. native "tpu"
    runtime.sync(dev)                            # XLA: run this step's graph now; no-op elsewhere
    if custom_data.stop_requested(OUT):          # <out_dir>/.stop, e.g. miniGPT Studio's Pause
        save_last(it)                            # step `it` is applied; --resume continues at it + 1
        runtime.atomic_save(checkpoint_dict(raw_model, it, best), path("final.pt"))
        log.close()
        print(f"paused after step {it}. best val loss {best:.3f} (perplexity {math.exp(best):.2f}) in "
              f"{path('model.pt')}; continue with --resume (state in {path('last.pt')})", flush=True)
        sys.exit(0)

save_last(it - 1)                                # every step before `it` has been applied
runtime.atomic_save(checkpoint_dict(raw_model, it, best), path("final.pt"))
log.close()
print(f"{'stopped early' if stopped_early else 'finished'} at step {it}. best val loss {best:.3f} "
      f"(perplexity {math.exp(best):.2f}) in {path('model.pt')}; final weights in {path('final.pt')}")
