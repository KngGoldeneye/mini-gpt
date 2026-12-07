// MNIST diffusion sampler and digit classifier in plain JavaScript (no dependencies).
// Mirrors diffusion/unet.py, diffusion/gaussian.py (DDIM with classifier-free guidance)
// and mnist/classifier.py. Weights come from export_web.py (web/mnist/*.json + *.bin).
// tests/mnist_parity.mjs checks the outputs against PyTorch.

// ---------------------------------------------------------------- weights
export async function loadWeights(base) {
  const [meta, buf] = await Promise.all([
    fetch(base + ".json").then((r) => { if (!r.ok) throw new Error(base + ".json: " + r.status); return r.json(); }),
    fetch(base + ".bin").then((r) => { if (!r.ok) throw new Error(base + ".bin: " + r.status); return r.arrayBuffer(); }),
  ]);
  return fromBuffer(meta, buf);
}

export function fromBuffer(meta, buf) {
  const all = new Float32Array(buf);
  const t = {};
  for (const [name, info] of Object.entries(meta.tensors)) {
    const n = info.shape.reduce((a, b) => a * b, 1);
    t[name] = { shape: info.shape, data: all.subarray(info.offset, info.offset + n) };
  }
  return { meta, t, has: (name) => name in t };
}

// ---------------------------------------------------------------- ops (CHW layout, flat Float32Array)
function conv2d(x, cin, H, W, w, b, stride = 1) {
  const [cout, , k] = w.shape;
  const pad = k === 3 ? 1 : 0;
  const Hp = H + 2 * pad, Wp = W + 2 * pad;
  const Ho = Math.floor((Hp - k) / stride) + 1;
  const Wo = Math.floor((Wp - k) / stride) + 1;
  // zero-padded copy of the input, so the inner loop needs no bounds checks
  const xp = new Float32Array(cin * Hp * Wp);
  for (let c = 0; c < cin; c++) {
    for (let y = 0; y < H; y++) {
      const src = c * H * W + y * W, dst = c * Hp * Wp + (y + pad) * Wp + pad;
      for (let xx = 0; xx < W; xx++) xp[dst + xx] = x[src + xx];
    }
  }
  const taps = cin * k * k;
  const offs = new Int32Array(taps);
  let q = 0;
  for (let ic = 0; ic < cin; ic++)
    for (let ky = 0; ky < k; ky++)
      for (let kx = 0; kx < k; kx++) offs[q++] = ic * Hp * Wp + ky * Wp + kx;
  const out = new Float32Array(cout * Ho * Wo);
  const wd = w.data;
  for (let oc = 0; oc < cout; oc++) {
    const wb = oc * taps, ob = oc * Ho * Wo, bias = b ? b.data[oc] : 0;
    for (let oy = 0; oy < Ho; oy++) {
      const rowBase = oy * stride * Wp, orow = ob + oy * Wo;
      for (let ox = 0; ox < Wo; ox++) {
        const pos = rowBase + ox * stride;
        let acc = bias;
        for (let t = 0; t < taps; t++) acc += wd[wb + t] * xp[pos + offs[t]];
        out[orow + ox] = acc;
      }
    }
  }
  return { data: out, C: cout, H: Ho, W: Wo };
}

function groupNorm(x, C, H, W, gn) {
  const g = gcd(C, 32), per = C / g, n = per * H * W;
  const out = new Float32Array(x.length);
  const gamma = gn.weight.data, beta = gn.bias.data;
  for (let grp = 0; grp < g; grp++) {
    const base = grp * per * H * W;
    let mean = 0;
    for (let i = 0; i < n; i++) mean += x[base + i];
    mean /= n;
    let v = 0;
    for (let i = 0; i < n; i++) { const d = x[base + i] - mean; v += d * d; }
    const inv = 1 / Math.sqrt(v / n + 1e-5);
    for (let c = 0; c < per; c++) {
      const ch = grp * per + c;
      for (let p = 0; p < H * W; p++) {
        const idx = ch * H * W + p;
        out[idx] = (x[idx] - mean) * inv * gamma[ch] + beta[ch];
      }
    }
  }
  return out;
}

function gcd(a, b) { return b ? gcd(b, a % b) : a; }
const silu = (v) => v / (1 + Math.exp(-v));
function siluArr(x) { const o = new Float32Array(x.length); for (let i = 0; i < x.length; i++) o[i] = silu(x[i]); return o; }

function linear(x, w, b) {
  const [out, inn] = w.shape;
  const y = new Float32Array(out);
  for (let o = 0; o < out; o++) {
    let acc = b.data[o];
    const wb = o * inn;
    for (let i = 0; i < inn; i++) acc += x[i] * w.data[wb + i];
    y[o] = acc;
  }
  return y;
}

// ---------------------------------------------------------------- U-Net blocks
function resBlock(M, prefix, x, C, H, W, emb) {
  const n1 = groupNorm(x, C, H, W, { weight: M.t[prefix + ".norm1.weight"], bias: M.t[prefix + ".norm1.bias"] });
  let h = conv2d(siluArr(n1), C, H, W, M.t[prefix + ".conv1.weight"], M.t[prefix + ".conv1.bias"]);
  const e = linear(siluArr(emb), M.t[prefix + ".emb.weight"], M.t[prefix + ".emb.bias"]);
  const cout = h.C;
  for (let c = 0; c < cout; c++) for (let p = 0; p < H * W; p++) h.data[c * H * W + p] += e[c];
  const n2 = groupNorm(h.data, cout, H, W, { weight: M.t[prefix + ".norm2.weight"], bias: M.t[prefix + ".norm2.bias"] });
  h = conv2d(siluArr(n2), cout, H, W, M.t[prefix + ".conv2.weight"], M.t[prefix + ".conv2.bias"]);
  let skip = x;
  if (M.has(prefix + ".skip.weight")) skip = conv2d(x, C, H, W, M.t[prefix + ".skip.weight"], M.t[prefix + ".skip.bias"]).data;
  const out = new Float32Array(h.data.length);
  for (let i = 0; i < out.length; i++) out[i] = skip[i] + h.data[i];
  return { data: out, C: cout, H, W };
}

function attnBlock(M, prefix, x, C, H, W) {
  const hw = H * W;
  const n = groupNorm(x, C, H, W, { weight: M.t[prefix + ".norm.weight"], bias: M.t[prefix + ".norm.bias"] });
  const qkv = conv2d(n, C, H, W, M.t[prefix + ".qkv.weight"], M.t[prefix + ".qkv.bias"]).data; // 3C x hw
  const scale = 1 / Math.sqrt(C);
  const out = new Float32Array(C * hw);           // out[ch][i]
  const scores = new Float32Array(hw);
  for (let i = 0; i < hw; i++) {
    let mx = -Infinity;
    for (let j = 0; j < hw; j++) {
      let s = 0;
      for (let ch = 0; ch < C; ch++) s += qkv[ch * hw + i] * qkv[(C + ch) * hw + j];
      s *= scale;
      scores[j] = s;
      if (s > mx) mx = s;
    }
    let sum = 0;
    for (let j = 0; j < hw; j++) { scores[j] = Math.exp(scores[j] - mx); sum += scores[j]; }
    for (let ch = 0; ch < C; ch++) {
      let acc = 0;
      for (let j = 0; j < hw; j++) acc += scores[j] * qkv[(2 * C + ch) * hw + j];
      out[ch * hw + i] = acc / sum;
    }
  }
  const proj = conv2d(out, C, H, W, M.t[prefix + ".proj.weight"], M.t[prefix + ".proj.bias"]).data;
  const y = new Float32Array(x.length);
  for (let i = 0; i < y.length; i++) y[i] = x[i] + proj[i];
  return y;
}

function upsample2(x, C, H, W) {
  const out = new Float32Array(C * 4 * H * W), H2 = 2 * H, W2 = 2 * W;
  for (let c = 0; c < C; c++) for (let y = 0; y < H2; y++) for (let xx = 0; xx < W2; xx++)
    out[(c * H2 + y) * W2 + xx] = x[(c * H + (y >> 1)) * W + (xx >> 1)];
  return { data: out, C, H: H2, W: W2 };
}

function timestepEmbedding(t, dim) {
  const half = dim / 2, out = new Float32Array(dim);
  for (let i = 0; i < half; i++) {
    const f = Math.exp(-Math.log(10000) * i / half);
    out[i] = Math.sin(t * f);
    out[half + i] = Math.cos(t * f);
  }
  return out;
}

// ---------------------------------------------------------------- full U-Net forward (one image)
export function unetForward(M, x, H0, t, y) {
  const cfg = M.meta.model_cfg;
  const chBase = cfg.ch, L = cfg.ch_mult.length, attnRes = cfg.attn_res;
  const emb0 = timestepEmbedding(t, chBase);
  const e1 = linear(emb0, M.t["time_mlp.0.weight"], M.t["time_mlp.0.bias"]);
  const e2 = linear(siluArr(e1), M.t["time_mlp.2.weight"], M.t["time_mlp.2.bias"]);
  const cls = M.t["class_emb.weight"].data.subarray(y * e2.length, (y + 1) * e2.length);
  const emb = new Float32Array(e2.length);
  for (let i = 0; i < emb.length; i++) emb[i] = e2[i] + cls[i];

  let h = conv2d(x, cfg.in_ch, H0, H0, M.t["conv_in.weight"], M.t["conv_in.bias"]);
  const hs = [h];
  let res = cfg.img_size;
  for (let li = 0; li < L; li++) {
    for (let j = 0; j < cfg.num_res; j++) {
      const p = `down.${li}.blocks.${j}`;
      h = resBlock(M, p, h.data, h.C, h.H, h.W, emb);
      if (attnRes.includes(res) && M.has(`down.${li}.attns.${j}.qkv.weight`))
        h.data = attnBlock(M, `down.${li}.attns.${j}`, h.data, h.C, h.H, h.W);
      hs.push(h);
    }
    if (M.has(`down.${li}.resample.weight`)) {
      h = conv2d(h.data, h.C, h.H, h.W, M.t[`down.${li}.resample.weight`], M.t[`down.${li}.resample.bias`], 2);
      hs.push(h);
      res = Math.floor(res / 2);
    }
  }

  h = resBlock(M, "mid1", h.data, h.C, h.H, h.W, emb);
  h.data = attnBlock(M, "mid_attn", h.data, h.C, h.H, h.W);
  h = resBlock(M, "mid2", h.data, h.C, h.H, h.W, emb);

  // decoder: up[k] is the level with ch_mult index L-1-k
  for (let k = 0; k < L; k++) {
    for (let j = 0; j < cfg.num_res + 1; j++) {
      const skip = hs.pop();
      const cat = new Float32Array(h.data.length + skip.data.length);
      cat.set(h.data, 0);
      cat.set(skip.data, h.data.length);
      const C = h.C + skip.C;
      const p = `up.${k}.blocks.${j}`;
      h = resBlock(M, p, cat, C, h.H, h.W, emb);
      if (attnRes.includes(res) && M.has(`up.${k}.attns.${j}.qkv.weight`))
        h.data = attnBlock(M, `up.${k}.attns.${j}`, h.data, h.C, h.H, h.W);
    }
    if (M.has(`up.${k}.resample.weight`)) {
      const u = upsample2(h.data, h.C, h.H, h.W);
      h = conv2d(u.data, u.C, u.H, u.W, M.t[`up.${k}.resample.weight`], M.t[`up.${k}.resample.bias`], 1);
      res *= 2;
    }
  }

  const on = groupNorm(h.data, h.C, h.H, h.W, { weight: M.t["out_norm.weight"], bias: M.t["out_norm.bias"] });
  return conv2d(siluArr(on), h.C, h.H, h.W, M.t["conv_out.weight"], M.t["conv_out.bias"]).data;
}

// ---------------------------------------------------------------- DDIM sampler with classifier-free guidance
// Schedule for a step count, from the export (web/mnist/diffusion.json).
export function schedule(M, steps) {
  const ts = M.meta.ts_by_steps[String(steps)];
  if (!ts) throw new Error("no DDIM schedule for " + steps + " steps");
  return ts;
}

// One DDIM update: x_t and the two noise predictions -> x_{t-1}. Mirrors Diffusion.sample (eta = 0).
export function ddimStep(M, x, epsC, epsU, guidance, ts, i) {
  const ab = M.meta.alpha_bar, size = x.length, steps = ts.length;
  const abT = ab[ts[i]];
  const abPrev = i + 1 < steps ? ab[ts[i + 1]] : 1.0;
  const sa = Math.sqrt(abT), sb = Math.sqrt(1 - abT);
  const eps = new Float32Array(size);
  for (let k = 0; k < size; k++) eps[k] = epsU ? epsU[k] + guidance * (epsC[k] - epsU[k]) : epsC[k];
  const x0 = new Float32Array(size), eps2 = new Float32Array(size), next = new Float32Array(size);
  for (let k = 0; k < size; k++) x0[k] = Math.min(1, Math.max(-1, (x[k] - sb * eps[k]) / sa));
  for (let k = 0; k < size; k++) eps2[k] = (x[k] - sa * x0[k]) / sb;
  const dirScale = Math.sqrt(Math.max(0, 1 - abPrev)), sp = Math.sqrt(abPrev);
  for (let k = 0; k < size; k++) next[k] = sp * x0[k] + dirScale * eps2[k];
  return next;
}

// Full sampler for one image, single thread. x0: initial noise, returns an image in [-1, 1].
export function ddimSample(M, noise, label, guidance, steps, onStep) {
  const cfg = M.meta.model_cfg, ts = schedule(M, steps), size = noise.length;
  let x = noise.slice(0, size);
  for (let i = 0; i < steps; i++) {
    const epsC = unetForward(M, x, cfg.img_size, ts[i], label);
    const epsU = guidance !== 1.0 ? unetForward(M, x, cfg.img_size, ts[i], cfg.num_classes) : null;
    x = ddimStep(M, x, epsC, epsU, guidance, ts, i);
    if (onStep) onStep(i);
  }
  return Float32Array.from(x, (v) => Math.min(1, Math.max(-1, v)));
}

// ---------------------------------------------------------------- classifier
export function classifierProbs(C, img01) {
  // img01: 28x28 values in [0, 1]
  const x = new Float32Array(784);
  for (let i = 0; i < 784; i++) x[i] = (img01[i] - C.meta.mean) / C.meta.std;
  const relu = (a) => { for (let i = 0; i < a.length; i++) if (a[i] < 0) a[i] = 0; return a; };
  const pool = (a, c, H, W) => {
    const Ho = H >> 1, Wo = W >> 1, o = new Float32Array(c * Ho * Wo);
    for (let ch = 0; ch < c; ch++) for (let y = 0; y < Ho; y++) for (let xx = 0; xx < Wo; xx++) {
      const b = ch * H * W + 2 * y * W + 2 * xx;
      o[(ch * Ho + y) * Wo + xx] = Math.max(a[b], a[b + 1], a[b + W], a[b + W + 1]);
    }
    return { data: o, C: c, H: Ho, W: Wo };
  };
  let h = { data: x, C: 1, H: 28, W: 28 };
  const step = (k, cin, cout) => { h = conv2d(h.data, h.C, h.H, h.W, C.t[`conv${k}.weight`], C.t[`conv${k}.bias`]); h.data = relu(h.data); };
  step(0); step(1);
  h = pool(h.data, h.C, h.H, h.W);
  step(2); step(3);
  h = pool(h.data, h.C, h.H, h.W);
  const f1 = relu(linear(h.data, C.t["fc1.weight"], C.t["fc1.bias"]));
  const logits = linear(f1, C.t["fc2.weight"], C.t["fc2.bias"]);
  let mx = -Infinity;
  for (const v of logits) if (v > mx) mx = v;
  const e = Array.from(logits, (v) => Math.exp(v - mx));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}
