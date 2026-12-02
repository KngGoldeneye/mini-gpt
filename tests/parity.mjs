// Check the browser engine (web/gpt.js) against PyTorch, test the tokenizer's
// Unicode handling and the sliding window, and benchmark the preset prompts.
//
//   python tests/make_ref.py tests/ref.json --web web --prefix model_v5_chat
//   node tests/parity.mjs tests/ref.json web model_v5_chat
//
//   node tests/parity.mjs tests/ref.json                     # web/model.json + model.bin
//   node tests/parity.mjs /tmp/ref.json /path/to/web_dir     # a model exported with --web_dir
//   SLIDE=0 node tests/parity.mjs ...                         # skip the (slow) sliding-window run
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
console.log(`loaded ${meta.title || prefix}: ${m.numParams().toLocaleString()} weights (step ${meta.step}; ${c.n_layer} layers, ` +
            `${c.n_head} heads, d_model ${c.n_embd}, SwiGLU ${c.mlp_hidden}, vocab ${c.vocab_size}, context ${c.block_size}) ` +
            `in ${(performance.now() - t0).toFixed(0)} ms`);

const ref = JSON.parse(fs.readFileSync(process.argv[2] || path.join(root, "tests/ref.json")));
let ok = true;

// 1. tokenizer: Unicode folding, special markers
for (const tc of ref.tokenizer_cases || []) {
  const ids = m.tokenizer.encode(tc.text);
  const pass = ids.length === tc.ids.length && ids.every((v, i) => v === tc.ids[i]);
  ok &&= pass;
  console.log(`${pass ? "PASS" : "FAIL"} tokenizer ${JSON.stringify(tc.text).slice(0, 40).padEnd(42)} ${ids.length} tokens` +
              (pass ? "" : `\n  js ${ids}\n  py ${tc.ids}`));
}

// 2. parity with PyTorch
const diff = (a, b) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));
const scale = (a) => Math.max(...a.map(Math.abs));
const top = (a, k = 5) => [...a.keys()].sort((x, y) => a[y] - a[x]).slice(0, k).join(",");
const TOL = 1e-3;
let worst = 0;
for (const tc of ref.cases) {
  const ids = m.tokenizer.encode(tc.prompt);
  const tokOk = ids.length === tc.ids.length && ids.every((v, i) => v === tc.ids[i]);
  m.reset();
  let first, last;
  ids.forEach((id, i) => { const r = m.step(id).logits; if (i === 0) first = [...r]; last = [...r]; });
  const d = Math.max(diff(first, tc.first), diff(last, tc.last));
  worst = Math.max(worst, d);
  const pass = tokOk && d < TOL && top(last) === top(tc.last);
  ok &&= pass;
  console.log(`${pass ? "PASS" : "FAIL"} ${JSON.stringify(tc.prompt.slice(0, 30)).padEnd(36)} ${String(ids.length).padStart(4)} tokens | ` +
              `max |dlogit| ${d.toExponential(1)} (logits up to ${scale(tc.last).toFixed(1)}) | top-5 ${top(last) === top(tc.last) ? "same" : "different"}`);
}
console.log(`parity: ${ok ? "PASS" : "FAIL"}, worst |dlogit| ${worst.toExponential(2)} (tolerance ${TOL})`);

// deterministic sampler for repeatable benchmarks
function rng(seed) { return () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296); }

const chat = meta.chat;
const stopIds = new Set(chat ? [chat.user, chat.assistant, chat.end].map((s) => m.tokenizer.specialId(s)) : []);

function generate(prompt, n, opts, seed = 1, stop = false) {
  m.reset();
  const ids = m.tokenizer.encode(prompt);
  let out;
  const tp = performance.now();
  for (const id of ids) out = m.step(id);
  const prefill = performance.now() - tp;
  const rand = rng(seed), tg = performance.now();
  const W = m.cfg.block_size;
  let made = 0;
  for (; made < n; made++) {
    const s = sample(out.logits, ids.slice(-W), { ...opts, rand });
    if (stop && stopIds.has(s.id)) break;
    ids.push(s.id);
    out = m.step(s.id);
  }
  return { ids, prefill, msPerToken: (performance.now() - tg) / Math.max(1, made) };
}

// 3. sliding window: generate past the context window
if (process.env.SLIDE !== "0") {
  const W = m.cfg.block_size;
  const long = generate(chat ? "<|user|>\nTell me a long story.\n<|assistant|>\n" : "def f(x):\n    return x\n",
                        W + 200, { temperature: 0.8, topK: 40, topP: 0.95, repetitionPenalty: 1.1 });
  const slid = m.windowStart() > 0;
  ok &&= slid;
  console.log(`sliding window: ${long.ids.length} tokens total, model position ${m.pos}, window now starts at ${m.windowStart()}, ` +
              `${long.msPerToken.toFixed(1)} ms/token, all ids valid: ${long.ids.every((i) => i >= 0 && i < m.cfg.vocab_size)}`);
}

// 4. preset prompts benchmark
const presets = chat ? {
  "greeting": "<|user|>\nHi! What can we talk about?\n<|assistant|>\n",
  "rainbows": "<|user|>\nHow do rainbows form?\n<|assistant|>\n",
  "weekend": "<|user|>\nGive me 3 fun weekend ideas\n<|assistant|>\n",
} : {
  "binary search": 'def binary_search(arr, target):\n    """',
  "stack class": "class Stack:\n    def __init__(self):\n",
  "argument": "The main argument for this change is",
  "rationale": "Rationale\n\nPython has always",
};
const opts = { temperature: 0.7, topK: 40, topP: 0.95, repetitionPenalty: 1.1 };
for (const [name, p] of Object.entries(presets)) {
  const r = generate(p, 160, opts, 7, true);
  let text = m.tokenizer.decode(r.ids);
  const cut = text.indexOf("\n\n\n", p.length);
  if (cut > 0) text = text.slice(0, cut);
  console.log(`\n===== ${name}: ${r.msPerToken.toFixed(1)} ms/token (${(1000 / r.msPerToken).toFixed(0)} tokens/s), prompt read in ${r.prefill.toFixed(0)} ms =====\n${text}`);
}
process.exit(ok ? 0 : 1);
