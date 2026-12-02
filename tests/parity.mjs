// Check the browser engine (web/gpt.js) against PyTorch, test the sliding
// window, and benchmark the preset prompts.
//
//   python tests/make_ref.py tests/ref.json
//   node tests/parity.mjs tests/ref.json
//   node tests/parity.mjs /tmp/ref.json /path/to/web_dir    # a model exported with --web_dir
//   node tests/parity.mjs /tmp/ref_pro.json web model_v3_pro # web/model_v3_pro.json + .bin
//   tests/parity_all.sh                                       # every web/model*.json export
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import { GPT, sample } from "../web/gpt.js";

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const webDir = process.argv[3] ? path.resolve(process.argv[3]) : path.join(root, "web");
const prefix = process.argv[4] || "model";
const meta = JSON.parse(fs.readFileSync(path.join(webDir, prefix + ".json")));
const b = fs.readFileSync(path.join(webDir, prefix + ".bin"));
let t0 = performance.now();
const m = new GPT(meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
const c = m.cfg;
console.log(`loaded ${m.numParams().toLocaleString()} weights (step ${meta.step}; ${c.n_layer} layers, ${c.n_head} heads, ` +
            `d_model ${c.n_embd}, SwiGLU ${c.mlp_hidden}, vocab ${c.vocab_size}) in ${(performance.now() - t0).toFixed(0)} ms`);

// 1. parity with PyTorch
const ref = JSON.parse(fs.readFileSync(process.argv[2] || path.join(root, "tests/ref.json")));
const diff = (a, b) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));
const scale = (a) => Math.max(...a.map(Math.abs));
const top = (a, k = 5) => [...a.keys()].sort((x, y) => a[y] - a[x]).slice(0, k).join(",");
const TOL = 1e-3;
let worst = 0, ok = true;
for (const c of ref.cases) {
  let ids = m.tokenizer.encode(c.prompt);
  if (!m.canSlide) ids = ids.slice(0, c.ids.length);   // v1: make_ref.py cut long prompts to its window
  const tokOk = ids.length === c.ids.length && ids.every((v, i) => v === c.ids[i]);
  m.reset();
  let first, last;
  ids.forEach((id, i) => { const r = m.step(id).logits; if (i === 0) first = [...r]; last = [...r]; });
  const d = Math.max(diff(first, c.first), diff(last, c.last));
  worst = Math.max(worst, d);
  const pass = tokOk && d < TOL && top(last) === top(c.last);
  ok &&= pass;
  console.log(`${pass ? "PASS" : "FAIL"} ${JSON.stringify(c.prompt.slice(0, 26)).padEnd(32)} ${String(ids.length).padStart(3)} tokens | ` +
              `max |dlogit| ${d.toExponential(1)} (logits up to ${scale(c.last).toFixed(1)}) | top-5 ${top(last) === top(c.last) ? "same" : "different"}`);
}
console.log(`parity: ${ok ? "PASS" : "FAIL"}, worst |dlogit| ${worst.toExponential(2)} (tolerance ${TOL})`);

// deterministic sampler for repeatable benchmarks
function rng(seed) { return () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296); }

function generate(prompt, n, opts, seed = 1) {
  m.reset();
  const ids = m.tokenizer.encode(prompt);
  let out;
  const tp = performance.now();
  for (const id of ids) out = m.step(id);
  const prefill = performance.now() - tp;
  const rand = rng(seed), tg = performance.now();
  const W = m.cfg.block_size;
  if (!m.canSlide) n = Math.min(n, W - ids.length);   // v1: stops when its window is full
  for (let i = 0; i < n; i++) {
    const s = sample(out.logits, ids.slice(-W), { ...opts, rand });
    ids.push(s.id);
    out = m.step(s.id);
  }
  return { ids, prefill, msPerToken: (performance.now() - tg) / n };
}

// 2. sliding window: generate well past the context window (RoPE models only)
if (m.canSlide) {
  const long = generate("def f(x):\n    return x\n", 800, { temperature: 0.8, topK: 40, topP: 0.95, repetitionPenalty: 1.1 });
  console.log(`sliding window: ${long.ids.length} tokens total, model position ${m.pos}, window now starts at ${m.windowStart()}, ` +
              `${long.msPerToken.toFixed(1)} ms/token, all ids valid: ${long.ids.every((i) => i >= 0 && i < m.cfg.vocab_size)}`);
} else {
  console.log(`sliding window: skipped (${m.arch} uses learned absolute positions, so it stops at ${m.cfg.block_size} tokens)`);
}

// 3. preset prompts benchmark (Q&A prompts, wrapped in the template, for a fine-tuned model)
const qa = meta.prompt_format;
const presets = qa ? {
  "reverse a list": "How do I reverse a list in Python?",
  "read a file": "How do I read a file line by line?",
  "factorial": "Write a Python function to compute the factorial of a number.",
} : {
  "binary search": 'def binary_search(arr, target):\n    """',
  "stack class": "class Stack:\n    def __init__(self):\n",
  "argument": "The main argument for this change is",
  "rationale": "Rationale\n\nPython has always",
};
const opts = { temperature: 0.7, topK: 40, topP: 0.95, repetitionPenalty: 1.1 };
for (const [name, q] of Object.entries(presets)) {
  const p = qa ? qa.template.replace("{prompt}", q) : q;
  const r = generate(p, 160, opts, 7);
  const eos = m.tokenizer.eosId;
  const end = eos == null ? -1 : r.ids.indexOf(eos, m.tokenizer.encode(p).length);
  let text = m.tokenizer.decode(end >= 0 ? r.ids.slice(0, end) : r.ids);
  const stops = qa ? qa.stop : ["\n\n\n"];
  for (const s of stops) { const cut = text.indexOf(s, p.length); if (cut > 0) text = text.slice(0, cut); }
  console.log(`\n===== ${name}: ${r.msPerToken.toFixed(1)} ms/token (${(1000 / r.msPerToken).toFixed(0)} tokens/s), prompt read in ${r.prefill.toFixed(0)} ms =====\n${text}`);
}
process.exit(ok ? 0 : 1);
