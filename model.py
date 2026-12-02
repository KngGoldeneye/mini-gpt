"""
Mini-GPT (v2 architecture, v5 size): a small decoder-only (causal) transformer
with modern components. v5 defaults: 10 layers, 8 heads, d_model 512, SwiGLU 1360,
8,288-token vocabulary, 1,024-token context, about 35.6M parameters.
(v3 was 8 layers, 8 heads, d_model 384, SwiGLU 1024, vocab 4,192, context 512: 15.8M.)

  - RoPE (rotary position embeddings): position is encoded by rotating each
    query/key pair by an angle proportional to its position, so attention
    depends on *relative* distance. No learned position table is needed.
  - RMSNorm instead of LayerNorm: rescale by root-mean-square, no mean
    subtraction, no bias.
  - SwiGLU MLP: silu(x W1) * (x W3), then W2. A gated MLP used by most
    modern LLMs.
  - Tied input/output embeddings; no bias terms anywhere.
"""
from dataclasses import dataclass, asdict
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 8288     # 96 base characters + 8,192 BPE merges
    block_size: int = 1024     # context length, in tokens
    n_layer: int = 10
    n_head: int = 8
    n_embd: int = 512
    mlp_hidden: int = 1360     # SwiGLU hidden size (~8/3 x n_embd)
    dropout: float = 0.1
    rope_base: float = 10000.0
    norm_eps: float = 1e-5
    arch: str = "v2"


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope_tables(head_dim, length, base=10000.0, device=None):
    """cos/sin tables of shape (length, head_dim/2)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    angles = torch.outer(torch.arange(length, device=device).float(), inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Rotate-half RoPE. x: (B, heads, T, head_dim); cos/sin: (T, head_dim/2).
    Computed in float32 and returned in x's dtype, so under bfloat16/float16 autocast
    queries and keys keep the same dtype as values (attention requires it)."""
    dtype, h = x.dtype, x.shape[-1] // 2
    x = x.float()
    x1, x2 = x[..., :h], x[..., h:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0 and (cfg.n_embd // cfg.n_head) % 2 == 0
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.resid_drop = nn.Dropout(cfg.dropout)
        self.n_head, self.dropout = cfg.n_head, cfg.dropout

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.w1 = nn.Linear(cfg.n_embd, cfg.mlp_hidden, bias=False)   # gate
        self.w3 = nn.Linear(cfg.n_embd, cfg.mlp_hidden, bias=False)   # value
        self.w2 = nn.Linear(cfg.mlp_hidden, cfg.n_embd, bias=False)   # back down
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class Block(nn.Module):
    """Pre-norm block: x + attn(norm(x)), then x + mlp(norm(x))."""
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.norm2 = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.attn, self.mlp = CausalSelfAttention(cfg), SwiGLU(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm_f = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight          # weight tying
        cos, sin = rope_tables(cfg.n_embd // cfg.n_head, cfg.block_size, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        for name, p in self.named_parameters():          # scaled init for residual outputs
            if name.endswith("proj.weight") or name.endswith("w2.weight"):
                nn.init.normal_(p, std=0.02 / (2 * cfg.n_layer) ** 0.5)

    def _apply(self, fn, *args, **kwargs):
        # Moving a module to some devices (PyTorch/XLA in particular) copies each
        # parameter separately, which silently unties the shared embedding/output
        # weight. Re-tie it after every .to() / .cuda() / .half() and the like.
        super()._apply(fn, *args, **kwargs)
        self.head.weight = self.tok_emb.weight
        return self

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, loss_mask=None):
        """loss_mask (same shape as targets, 0/1): average the loss over the masked-in
        targets only. Chat fine-tuning uses it to train on assistant replies only."""
        T = idx.shape[1]
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        x = self.drop(self.tok_emb(idx))
        for blk in self.blocks:
            x = blk(x, cos, sin)
        logits = self.head(self.norm_f(x))
        loss = None
        if targets is not None and loss_mask is None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        elif targets is not None:
            per_tok = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.view(-1), reduction="none")
            m = loss_mask.reshape(-1).to(per_tok.dtype)
            loss = (per_tok * m).sum() / m.sum().clamp(min=1.0)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=40, top_p=1.0,
                 repetition_penalty=1.0, stop_ids=()):
        """Sample up to max_new_tokens; stop early (without appending) on any of stop_ids."""
        for _ in range(max_new_tokens):
            ctx = idx[:, -self.cfg.block_size:]          # sliding window
            logits = self(ctx)[0][:, -1, :].clone()
            nxt = sample_next(logits[0], ctx[0], temperature, top_k, top_p, repetition_penalty)
            if int(nxt) in stop_ids:
                break
            idx = torch.cat([idx, nxt.view(1, 1)], dim=1)
        return idx

    def configure_optimizer(self, lr, weight_decay):
        decay = [p for p in self.parameters() if p.dim() >= 2]
        no_decay = [p for p in self.parameters() if p.dim() < 2]
        return torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                                  {"params": no_decay, "weight_decay": 0.0}],
                                 lr=lr, betas=(0.9, 0.95))


def sample_next(logits, context, temperature=0.8, top_k=40, top_p=1.0, repetition_penalty=1.0):
    """Repetition penalty -> temperature -> top-k -> top-p -> sample. Same order as web/gpt.js."""
    logits = logits.float().clone()
    if repetition_penalty != 1.0:
        seen = torch.unique(context)
        v = logits[seen]
        logits[seen] = torch.where(v > 0, v / repetition_penalty, v * repetition_penalty)
    if temperature <= 0:
        return logits.argmax()
    logits = logits / temperature
    if top_k:
        kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits[logits < kth] = -float("inf")
    if top_p < 1.0:
        sorted_logits, order = torch.sort(logits, descending=True)
        cum = torch.softmax(sorted_logits, -1).cumsum(-1)
        drop = cum - torch.softmax(sorted_logits, -1) >= top_p   # keep the smallest set reaching top_p
        logits[order[drop]] = -float("inf")
    return torch.multinomial(torch.softmax(logits, -1), 1)[0]


def checkpoint_dict(model, step, val_loss):
    return {"model": model.state_dict(), "config": asdict(model.cfg),
            "step": step, "val_loss": val_loss}
