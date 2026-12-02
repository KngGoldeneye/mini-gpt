// mini-gpt in the browser: BPE tokenizer + transformer forward pass in plain JavaScript.
// Mirrors bpe.py and model.py (RoPE, RMSNorm, SwiGLU, tied embeddings), so the
// numbers match the PyTorch model. Works in browsers and in Node (for tests).

// ---------------------------------------------------------------- tokenizer
const PATTERN = /'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z_]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9_]+|\s+(?!\S)|\s+/g;

export const EOS = "<|endoftext|>";
const escapeRe = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

export class Tokenizer {
  // specials (e.g. "<|endoftext|>" in fine-tuned models) come after the merges and
  // are matched as whole strings before pre-splitting, like bpe.py
  constructor({ base_chars, merges, specials = [] }) {
    this.specials = specials;
    this.vocab = [...base_chars, ...merges.map(([a, b]) => a + b), ...specials];
    this.stoi = new Map(this.vocab.map((t, i) => [t, i]));
    this.ranks = new Map(merges.map(([a, b], r) => [a + "\u0000" + b, r]));
    this.cache = new Map();
    this.split = specials.length ? new RegExp("(" + specials.map(escapeRe).join("|") + ")") : null;
    this.eosId = specials.includes(EOS) ? this.stoi.get(EOS) : null;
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
  encodePlain(text) {
    return (Tokenizer.normalize(text).match(PATTERN) || []).flatMap((c) => this.encodeChunk(c));
  }
  encode(text) {
    if (!this.split) return this.encodePlain(text);
    // split() with a capture group keeps the specials at odd indices
    return text.split(this.split).flatMap((piece, k) => (k % 2 ? [this.stoi.get(piece)] : this.encodePlain(piece)));
  }
  decode(ids) {
    return ids.map((i) => this.vocab[i]).join("");
  }
}

// ---------------------------------------------------------------- math helpers
function matvec(W, x, rows, cols, out) {
  // out = W x, with W row-major (rows, cols) like nn.Linear.weight
  for (let r = 0; r < rows; r++) {
    let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    const o = r * cols;
    let c = 0;
    for (; c + 3 < cols; c += 4) {
      s0 += W[o + c] * x[c]; s1 += W[o + c + 1] * x[c + 1];
      s2 += W[o + c + 2] * x[c + 2]; s3 += W[o + c + 3] * x[c + 3];
    }
    for (; c < cols; c++) s0 += W[o + c] * x[c];
    out[r] = s0 + s1 + s2 + s3;
  }
  return out;
}
function rmsNorm(x, g, eps, out) {
  let ms = 0;
  for (let i = 0; i < x.length; i++) ms += x[i] * x[i];
  const inv = 1 / Math.sqrt(ms / x.length + eps);
  for (let i = 0; i < x.length; i++) out[i] = x[i] * inv * g[i];
  return out;
}
const silu = (x) => x / (1 + Math.exp(-x));

export function softmax(logits, temperature = 1) {
  let max = -Infinity;
  for (const v of logits) if (v > max) max = v;
  const p = new Float32Array(logits.length);
  if (max === -Infinity) return p;
  let sum = 0;
  for (let i = 0; i < logits.length; i++) { p[i] = Math.exp((logits[i] - max) / temperature); sum += p[i]; }
  for (let i = 0; i < p.length; i++) p[i] /= sum;
  return p;
}

// ---------------------------------------------------------------- weights
function loadWeights(meta, buffer) {
  const w = {};
  for (const [name, t] of Object.entries(meta.tensors)) {
    if (name.endsWith(".scale")) continue;
    const size = t.shape.reduce((a, b) => a * b, 1);
    if (t.dtype === "float32") {
      w[name] = new Float32Array(buffer.slice(t.offset, t.offset + size * 4));
    } else if (t.dtype === "int8") {            // per-row scale: w = q * scale[row]
      const q = new Int8Array(buffer, t.offset, size);
      const st = meta.tensors[t.scale];
      const scale = new Float32Array(buffer.slice(st.offset, st.offset + t.shape[0] * 4));
      const a = new Float32Array(size), cols = t.shape[1];
      for (let r = 0; r < t.shape[0]; r++) {
        const s = scale[r], o = r * cols;
        for (let c = 0; c < cols; c++) a[o + c] = q[o + c] * s;
      }
      w[name] = a;
    } else throw new Error("unknown dtype " + t.dtype);
  }
  return w;
}

async function readWithProgress(res, onProgress) {
  const total = +res.headers.get("Content-Length") || 0;   // may be the compressed size
  if (!onProgress || !total || !res.body) return res.arrayBuffer();
  const chunks = [], reader = res.body.getReader();
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length;
    onProgress(Math.min(1, got / total));
  }
  const out = new Uint8Array(got);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out.buffer;
}

// ---------------------------------------------------------------- model
export class GPT {
  // Loads <base><prefix>.json + <base><prefix>.bin. onProgress(fraction) reports the
  // download of the weights when the server sends a Content-Length.
  static async load(base = "web/", prefix = "model", onProgress = null) {
    const ok = (r) => { if (!r.ok) throw new Error(`${r.url}: HTTP ${r.status}`); return r; };
    const [meta, buf] = await Promise.all([
      fetch(base + prefix + ".json").then(ok).then((r) => r.json()),
      fetch(base + prefix + ".bin").then(ok).then((r) => readWithProgress(r, onProgress)),
    ]);
    return new GPT(meta, buf);
  }
  constructor(meta, buffer) {
    this.meta = meta;
    this.cfg = meta.config;
    this.binBytes = buffer.byteLength;
    this.tokenizer = new Tokenizer(meta.tokenizer);
    this.w = loadWeights(meta, buffer);
    const hd = this.cfg.n_embd / this.cfg.n_head;
    // RoPE frequencies, computed in float32 like torch
    this.invFreq = Float32Array.from({ length: hd / 2 }, (_, i) => 1 / Math.fround(this.cfg.rope_base ** Math.fround((2 * i) / hd)));
    this.reset();
  }
  numParams() {
    return Object.values(this.w).reduce((s, a) => s + a.length, 0);
  }
  reset() {
    const { n_layer, block_size, n_embd } = this.cfg;
    // KV cache as a ring buffer: slot = position % block_size. Once more than
    // block_size tokens have been seen, the oldest keys/values are overwritten.
    // RoPE makes attention depend only on relative position, so cached keys stay valid.
    this.K = Array.from({ length: n_layer }, () => new Float32Array(block_size * n_embd));
    this.V = Array.from({ length: n_layer }, () => new Float32Array(block_size * n_embd));
    this.pos = 0;
  }
  windowStart() {  // absolute position of the oldest token still in view
    return Math.max(0, this.pos - this.cfg.block_size);
  }

  rope(vec, offset, hd, pos) {
    const h = hd / 2;
    for (let i = 0; i < h; i++) {
      const ang = Math.fround(pos * this.invFreq[i]);
      const c = Math.cos(ang), s = Math.sin(ang);
      const a = vec[offset + i], b = vec[offset + h + i];
      vec[offset + i] = a * c - b * s;
      vec[offset + h + i] = a * s + b * c;
    }
  }

  // Feed ONE token at the next position. Returns the logits for the token after it,
  // plus attention weights per layer/head over the tokens in view (oldest first).
  step(tokenId) {
    const { n_layer, n_head, n_embd: C, block_size: W, vocab_size, mlp_hidden: Hm, norm_eps } = this.cfg;
    const w = this.w, P = this.pos, hd = C / n_head;
    const slot = P % W, start = Math.max(0, P + 1 - W), n = P + 1 - start;
    const x = new Float32Array(C), h = new Float32Array(C);
    const qkv = new Float32Array(3 * C), y = new Float32Array(C), tmp = new Float32Array(C);
    const g = new Float32Array(Hm), u = new Float32Array(Hm);

    // 1. token embedding (position is added inside attention by RoPE)
    const te = w["tok_emb.weight"];
    for (let i = 0; i < C; i++) x[i] = te[tokenId * C + i];

    const attention = [];
    const scale = 1 / Math.sqrt(hd);
    for (let l = 0; l < n_layer; l++) {
      const p = `blocks.${l}.`;
      // 2a. self-attention over the tokens in the window
      rmsNorm(x, w[p + "norm1.weight"], norm_eps, h);
      matvec(w[p + "attn.qkv.weight"], h, 3 * C, C, qkv);
      for (let hh = 0; hh < n_head; hh++) {
        this.rope(qkv, hh * hd, hd, P);          // rotate query
        this.rope(qkv, C + hh * hd, hd, P);      // rotate key
      }
      const K = this.K[l], V = this.V[l];
      K.set(qkv.subarray(C, 2 * C), slot * C);
      V.set(qkv.subarray(2 * C, 3 * C), slot * C);
      const heads = [];
      for (let hh = 0; hh < n_head; hh++) {
        const o = hh * hd, scores = new Float32Array(n);
        for (let t = 0; t < n; t++) {
          const ko = ((start + t) % W) * C + o;
          let s = 0;
          for (let d = 0; d < hd; d++) s += qkv[o + d] * K[ko + d];
          scores[t] = s * scale;
        }
        const a = softmax(scores);
        heads.push(a);
        for (let d = 0; d < hd; d++) y[o + d] = 0;
        for (let t = 0; t < n; t++) {
          const vo = ((start + t) % W) * C + o, at = a[t];
          for (let d = 0; d < hd; d++) y[o + d] += at * V[vo + d];
        }
      }
      attention.push(heads);
      matvec(w[p + "attn.proj.weight"], y, C, C, tmp);
      for (let i = 0; i < C; i++) x[i] += tmp[i];
      // 2b. SwiGLU MLP: silu(W1 h) * (W3 h), then W2
      rmsNorm(x, w[p + "norm2.weight"], norm_eps, h);
      matvec(w[p + "mlp.w1.weight"], h, Hm, C, g);
      matvec(w[p + "mlp.w3.weight"], h, Hm, C, u);
      for (let i = 0; i < Hm; i++) g[i] = silu(g[i]) * u[i];
      matvec(w[p + "mlp.w2.weight"], g, C, Hm, tmp);
      for (let i = 0; i < C; i++) x[i] += tmp[i];
    }
    // 3. final RMSNorm, then score every vocabulary token (tied output weights)
    rmsNorm(x, w["norm_f.weight"], norm_eps, h);
    const logits = matvec(te, h, vocab_size, C, new Float32Array(vocab_size));
    this.pos++;
    return { logits, attention, start };
  }
}

// ---------------------------------------------------------------- sampling
// Repetition penalty -> temperature -> top-k -> top-p -> sample (same order as model.py).
// Returns the sampled token plus what each stage did, for display.
export function sample(logits, context, {
  temperature = 0.7, topK = 40, topP = 0.95, repetitionPenalty = 1.1, rand = Math.random,
} = {}) {
  const V = logits.length;
  const raw = softmax(logits, 1);
  const order = Array.from(raw.keys()).sort((a, b) => raw[b] - raw[a]);
  const adj = Float32Array.from(logits);
  const penalized = new Set();
  if (repetitionPenalty !== 1) {
    for (const id of new Set(context)) {
      adj[id] = adj[id] > 0 ? adj[id] / repetitionPenalty : adj[id] * repetitionPenalty;
      penalized.add(id);
    }
  }
  const removed = new Map();  // id -> "top-k" | "top-p"
  let final;
  if (temperature <= 0) {
    let best = 0;
    for (let i = 1; i < V; i++) if (adj[i] > adj[best]) best = i;
    final = new Float32Array(V); final[best] = 1;
  } else {
    const byAdj = Array.from(adj.keys()).sort((a, b) => adj[b] - adj[a]);
    const masked = Float32Array.from(adj, (v) => v / temperature);
    if (topK > 0) for (const id of byAdj.slice(topK)) { masked[id] = -Infinity; removed.set(id, "top-k"); }
    if (topP < 1) {
      const p = softmax(masked);
      let cum = 0;
      for (const id of byAdj) {
        if (masked[id] === -Infinity) continue;
        if (cum >= topP) { masked[id] = -Infinity; removed.set(id, "top-p"); }
        cum += p[id];
      }
    }
    final = softmax(masked);
  }
  let r = rand(), id = -1;
  for (let i = 0; i < V; i++) { if (final[i] <= 0) continue; r -= final[i]; id = i; if (r <= 0) break; }
  return { id, raw, final, order, penalized, removed };
}
