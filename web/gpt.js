// mini-gpt in the browser: BPE tokenizer + transformer forward pass in plain JavaScript.
// Mirrors bpe.py and model.py exactly, so the numbers match the PyTorch model.
// Works in browsers and in Node (for tests).

// ---------------------------------------------------------------- tokenizer
const PATTERN = /'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z_]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9_]+|\s+(?!\S)|\s+/g;

export class Tokenizer {
  constructor({ base_chars, merges }) {
    this.vocab = [...base_chars, ...merges.map(([a, b]) => a + b)];
    this.stoi = new Map(this.vocab.map((t, i) => [t, i]));
    this.ranks = new Map(merges.map(([a, b], r) => [a + "\u0000" + b, r]));
    this.cache = new Map();
  }
  static normalize(text) {
    text = text.replace(/\r\n/g, "\n").replace(/\t/g, "    ");
    let out = "";
    for (const c of text) {
      const k = c.charCodeAt(0);
      out += c === "\n" || (k >= 32 && k < 127) ? c : "?";
    }
    return out;
  }
  chunks(text) {
    return Tokenizer.normalize(text).match(PATTERN) || [];
  }
  encodeChunk(chunk) {
    if (this.cache.has(chunk)) return this.cache.get(chunk);
    let toks = [...chunk];
    while (toks.length > 1) {
      let best = Infinity, at = -1;
      for (let k = 0; k < toks.length - 1; k++) {
        const r = this.ranks.get(toks[k] + "\u0000" + toks[k + 1]);
        if (r !== undefined && r < best) { best = r; at = k; }
      }
      if (at < 0) break;
      toks.splice(at, 2, toks[at] + toks[at + 1]);
    }
    const ids = toks.map((t) => this.stoi.get(t));
    this.cache.set(chunk, ids);
    return ids;
  }
  encode(text) {
    return this.chunks(text).flatMap((c) => this.encodeChunk(c));
  }
  decode(ids) {
    return ids.map((i) => this.vocab[i]).join("");
  }
}

// ---------------------------------------------------------------- float16 -> float32
const HALF = (() => {
  const t = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
    t[h] = e === 0 ? s * 2 ** -14 * (f / 1024)
         : e === 31 ? (f ? NaN : s * Infinity)
         : s * 2 ** (e - 15) * (1 + f / 1024);
  }
  return t;
})();

// ---------------------------------------------------------------- math helpers
function matvec(W, b, x, rows, cols, out) {
  // out = W x + b, with W stored row-major as (rows, cols), like nn.Linear.weight
  for (let r = 0; r < rows; r++) {
    let s = b ? b[r] : 0;
    const o = r * cols;
    for (let c = 0; c < cols; c++) s += W[o + c] * x[c];
    out[r] = s;
  }
  return out;
}
function layerNorm(x, g, b, out) {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  let v = 0;
  for (let i = 0; i < n; i++) v += (x[i] - mean) ** 2;
  const inv = 1 / Math.sqrt(v / n + 1e-5);
  for (let i = 0; i < n; i++) out[i] = (x[i] - mean) * inv * g[i] + b[i];
  return out;
}
function erf(x) {
  // Abramowitz & Stegun 7.1.26, max error 1.5e-7
  const s = Math.sign(x); x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return s * y;
}
const gelu = (x) => 0.5 * x * (1 + erf(x / Math.SQRT2)); // exact GELU, as nn.GELU()

export function softmax(logits, temperature = 1) {
  let max = -Infinity;
  for (const v of logits) if (v > max) max = v;
  const p = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) { p[i] = Math.exp((logits[i] - max) / temperature); sum += p[i]; }
  for (let i = 0; i < p.length; i++) p[i] /= sum;
  return p;
}

// ---------------------------------------------------------------- model
export class GPT {
  static async load(base = "web/") {
    const [meta, buf] = await Promise.all([
      fetch(base + "model.json").then((r) => r.json()),
      fetch(base + "model.bin").then((r) => r.arrayBuffer()),
    ]);
    return new GPT(meta, buf);
  }
  constructor(meta, buffer) {
    this.meta = meta;
    this.cfg = meta.config;
    this.tokenizer = new Tokenizer(meta.tokenizer);
    const half = new Uint16Array(buffer);
    this.w = {};
    for (const [name, { offset, size }] of Object.entries(meta.tensors)) {
      const a = new Float32Array(size);
      for (let i = 0; i < size; i++) a[i] = HALF[half[offset + i]];
      this.w[name] = a;
    }
    this.reset();
  }
  numParams() {
    return Object.values(this.w).reduce((s, a) => s + a.length, 0);
  }
  reset() {
    const { n_layer, block_size, n_embd } = this.cfg;
    // KV cache: for each layer, keys and values of every position seen so far
    this.K = Array.from({ length: n_layer }, () => new Float32Array(block_size * n_embd));
    this.V = Array.from({ length: n_layer }, () => new Float32Array(block_size * n_embd));
    this.pos = 0;
  }

  // Feed ONE token at the next position. Returns the logits for the token after it,
  // plus everything the page visualises: attention weights per layer/head.
  step(tokenId) {
    const { n_layer, n_head, n_embd: C, block_size, vocab_size } = this.cfg;
    if (this.pos >= block_size) throw new Error("context full");
    const w = this.w, T = this.pos, hd = C / n_head;
    const x = new Float32Array(C), h = new Float32Array(C);
    const qkv = new Float32Array(3 * C), y = new Float32Array(C), tmp = new Float32Array(C);
    const mlp = new Float32Array(4 * C);

    // 1. token embedding + position embedding
    const te = w["tok_emb.weight"], pe = w["pos_emb.weight"];
    for (let i = 0; i < C; i++) x[i] = te[tokenId * C + i] + pe[T * C + i];

    const attention = [];
    for (let l = 0; l < n_layer; l++) {
      const p = `blocks.${l}.`;
      // 2a. self-attention: this token looks back at every earlier token
      layerNorm(x, w[p + "ln1.weight"], w[p + "ln1.bias"], h);
      matvec(w[p + "attn.qkv.weight"], w[p + "attn.qkv.bias"], h, 3 * C, C, qkv);
      this.K[l].set(qkv.subarray(C, 2 * C), T * C);
      this.V[l].set(qkv.subarray(2 * C, 3 * C), T * C);
      const heads = [];
      for (let hh = 0; hh < n_head; hh++) {
        const o = hh * hd, scores = new Float32Array(T + 1);
        for (let t = 0; t <= T; t++) {
          let s = 0;
          for (let d = 0; d < hd; d++) s += qkv[o + d] * this.K[l][t * C + o + d];
          scores[t] = s / Math.sqrt(hd);
        }
        const a = softmax(scores);
        heads.push(a);
        for (let d = 0; d < hd; d++) {
          let s = 0;
          for (let t = 0; t <= T; t++) s += a[t] * this.V[l][t * C + o + d];
          y[o + d] = s;
        }
      }
      attention.push(heads);
      matvec(w[p + "attn.proj.weight"], w[p + "attn.proj.bias"], y, C, C, tmp);
      for (let i = 0; i < C; i++) x[i] += tmp[i];
      // 2b. MLP: think about what was gathered, per token
      layerNorm(x, w[p + "ln2.weight"], w[p + "ln2.bias"], h);
      matvec(w[p + "mlp.net.0.weight"], w[p + "mlp.net.0.bias"], h, 4 * C, C, mlp);
      for (let i = 0; i < 4 * C; i++) mlp[i] = gelu(mlp[i]);
      matvec(w[p + "mlp.net.2.weight"], w[p + "mlp.net.2.bias"], mlp, C, 4 * C, tmp);
      for (let i = 0; i < C; i++) x[i] += tmp[i];
    }
    // 3. final LayerNorm, then score every vocabulary token (tied output weights)
    layerNorm(x, w["ln_f.weight"], w["ln_f.bias"], h);
    const logits = matvec(te, null, h, vocab_size, C, new Float32Array(vocab_size));
    this.pos++;
    return { logits, attention };
  }
}

// ---------------------------------------------------------------- sampling
// Returns the sampled token plus the before/after distributions for display.
export function sample(logits, { temperature = 0.7, topK = 30, rand = Math.random } = {}) {
  const raw = softmax(logits, 1);
  const order = Array.from(raw.keys()).sort((a, b) => raw[b] - raw[a]);
  let final;
  if (temperature <= 0) {
    final = new Float32Array(raw.length);
    final[order[0]] = 1;
  } else {
    const keep = topK > 0 ? new Set(order.slice(0, topK)) : null;
    const masked = Float32Array.from(logits, (v, i) => (keep && !keep.has(i) ? -Infinity : v));
    final = softmax(masked, temperature);
  }
  let r = rand(), id = order[0];
  for (const i of order) { r -= final[i]; if (r <= 0) { id = i; break; } }
  return { id, raw, final, order };
}
