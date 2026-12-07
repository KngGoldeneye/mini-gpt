import { GPT, sample } from "./gpt.js";
import { MODELS, DEFAULT_MODEL } from "./models.js";
import { route, loadSearchIndex, searchPrompt, nextToolCall, resultTag, liveWikipediaHits } from "./tools.js";

const $ = (id) => document.getElementById(id);
const els = {
  modelSelect: $("model-select"), badge: $("model-badge"), loadNote: $("load-note"),
  lede: $("lede"), presets: $("presets"), qaMode: $("qa-mode"), qaWrap: $("qa-wrap"), qaPreview: $("qa-preview"),
  card: {
    name: $("card-name"), kind: $("card-kind"), arch: $("card-arch"), params: $("card-params"),
    vocab: $("card-vocab"), val: $("card-val"), size: $("card-size"), data: $("card-data"), train: $("card-train"),
  },
  learnSft: $("learn-sft"), learnChat: $("learn-chat"), qaExplain: $("qa-explain"), learnSize: $("learn-size"), learnMistakes: $("learn-mistakes"),
  stats: $("stats"), prompt: $("prompt"), chips: $("prompt-chips"), tokSummary: $("tok-summary"),
  temp: $("temp"), topk: $("topk"), topp: $("topp"), rep: $("rep"), len: $("len"),
  tempOut: $("temp-out"), topkOut: $("topk-out"), toppOut: $("topp-out"), repOut: $("rep-out"), lenOut: $("len-out"),
  go: $("go"), step: $("step"), stop: $("stop"), status: $("status"),
  stream: $("stream"), bounds: $("bounds"), pipeline: $("pipeline"),
  inspIntro: $("insp-intro"), inspGrid: $("insp-grid"), choiceExplain: $("choice-explain"),
  bars: $("bars"), heads: $("heads"), attnCtx: $("attn-ctx"), headsNote: $("heads-note"),
};
const TOP_N = 12;            // rows shown in the probability chart
// Attention maps are kept for the most recent tokens only. Each token's map holds
// n_layer x n_head x (up to) block_size weights, so the number kept is set from a fixed
// budget when a model is loaded: 400 tokens for v3 (8 x 8 heads, 512 context), 320 for
// v4 (10 x 8, 512) and 160 for v5 Chat (10 x 8, 1,024).
const ATTENTION_BUDGET = 400 * 64 * 512;
let KEEP_ATTENTION = 400;
const DELAY = { slow: 650, normal: 60, fast: 0 };
const DOC_SEP = "\n\n\n";   // documents were separated by two blank lines in the pre-training data
const CACHE_MODELS = 2;       // loaded models kept in memory, so switching back is instant

let model, tok;
let current = null;           // registry entry (web/models.js) of the loaded model
let format = null;            // prompt format {template, stop, eos} for Q&A and chat models, or null for raw completion
let owner = null;             // whose tokens are in the model's KV cache: "inspect" or "chat"
const available = new Map();  // model id -> true if its files are on the server
const loaded = new Map();     // model id -> GPT (least recently used first)
const S = {
  ids: [],          // every token so far, prompt first
  promptLen: 0,
  records: [],      // records[j] explains how token j was chosen (j >= 1)
  pending: null,    // model output after the last token: {logits, attention, start}
  primedFor: null,  // prompt text the context was built from
  running: false,
  stopReq: false,
  selected: -1,
  head: "avg",      // selected attention view: "avg" or "layer,head"
  goneUpTo: 0,      // tokens before this index have slid out of the window
  checkFrom: 0,
  docEnded: false,
  onIdle: null,     // resolves a pending stopRunning()
};

// ---------------------------------------------------------------- helpers
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const frame = () => new Promise((r) => requestAnimationFrame(() => r()));
const speed = () => document.querySelector("input[name=speed]:checked").value;
const settings = () => ({
  temperature: +els.temp.value, topK: +els.topk.value, topP: +els.topp.value,
  repetitionPenalty: +els.rep.value, maxNew: +els.len.value,
});
const pct = (p) => (p >= 0.995 ? "100%" : p >= 0.001 ? (p * 100).toFixed(1) + "%" : p > 0 ? "<0.1%" : "0%");
const windowOf = (ids) => ids.slice(-model.cfg.block_size);

// Show whitespace inside small labels so " return" and "\n    " are readable.
function visible(text, el) {
  el.textContent = "";
  for (const part of text.split(/(\n| )/)) {
    if (!part) continue;
    if (part === " " || part === "\n") {
      const s = document.createElement("span");
      s.className = "ws";
      s.textContent = part === " " ? "·" : "↵";
      el.append(s);
    } else el.append(part);
  }
  return el;
}

function setStage(n) {
  for (const li of els.pipeline.children) li.classList.toggle("on", +li.dataset.stage === n);
}
function status(msg) { els.status.textContent = msg; }

// ---------------------------------------------------------------- prompt format
const qaActive = () => !!format && els.qaWrap.checked;
// The exact text the model reads: the question wrapped in the fine-tuning template, or the raw prompt.
function modelInput() {
  const text = els.prompt.value;
  return qaActive() ? format.template.replace("{prompt}", text.trim()) : text;
}
// Stop strings for the generated text (EOS is handled separately, as a token).
let baseStops = [];            // extra stop strings for a raw-completion model (its registry "stop" list)
const stopStrings = () => (format ? format.stop : [DOC_SEP, ...baseStops]);

function renderQaPreview() {
  els.qaPreview.hidden = !qaActive();
  if (qaActive()) els.qaPreview.textContent = modelInput();
}

// ---------------------------------------------------------------- prompt tokens (live)
function renderPromptChips() {
  if (!tok) return;
  renderQaPreview();
  const text = modelInput();
  const ids = tok.encode(text);
  els.chips.textContent = "";
  for (const id of ids.slice(0, 400)) {
    const c = document.createElement("span");
    c.className = "chip";
    c.append(visible(tok.vocab[id], document.createElement("span")));
    const i = document.createElement("i");
    i.textContent = id;
    c.append(i);
    els.chips.append(c);
  }
  els.tokSummary.textContent = !ids.length ? "Your prompt as tokens will appear here."
    : qaActive() ? `What the model reads, as tokens: your question inside the Q&A template, ${text.length} characters, ${ids.length} tokens. The small number is each token's ID in the vocabulary.`
    : `Your prompt as tokens: ${text.length} characters became ${ids.length} tokens. The small number is each token's ID in the vocabulary.`;
}

// ---------------------------------------------------------------- stream
function addTokenSpan(j, fresh) {
  if (j === 0) els.stream.textContent = "";
  const s = document.createElement("span");
  const special = S.ids[j] === tok.eosId;
  s.className = "t" + (j < S.promptLen ? " p" : "") + (fresh ? " fresh" : "") + (special ? " eos" : "");
  s.dataset.j = j;
  s.textContent = tok.vocab[S.ids[j]];
  if (special) s.title = "End-of-answer token, learned in fine-tuning";
  els.stream.append(s);
  if (fresh) els.stream.scrollTop = els.stream.scrollHeight;
}

// Fade tokens that have slid out of the model's view.
function markGone(start) {
  for (let j = S.goneUpTo; j < start; j++) els.stream.children[j]?.classList.add("gone");
  S.goneUpTo = Math.max(S.goneUpTo, start);
}

els.stream.addEventListener("click", (e) => {
  const t = e.target.closest(".t");
  if (t) select(+t.dataset.j);
});
els.stream.addEventListener("keydown", (e) => {
  if (!S.ids.length) return;
  if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
    e.preventDefault();
    const cur = S.selected < 0 ? S.ids.length : S.selected;
    select(Math.min(S.ids.length - 1, Math.max(1, cur + (e.key === "ArrowLeft" ? -1 : 1))));
  }
});
els.bounds.addEventListener("change", () => els.stream.classList.toggle("bounds", els.bounds.checked));
els.stream.classList.toggle("bounds", els.bounds.checked);

// ---------------------------------------------------------------- records
// Attention is stored as 16-bit integers (weight * 65535) to keep long runs light.
function packAttention(attention) {
  const L = attention.length, H = attention[0].length, n = attention[0][0].length;
  const a = new Uint16Array(L * H * n);
  for (let l = 0; l < L; l++) for (let h = 0; h < H; h++) {
    const src = attention[l][h], o = (l * H + h) * n;
    for (let t = 0; t < n; t++) a[o + t] = Math.round(src[t] * 65535);
  }
  return { a, L, H, n };
}
function headWeights(att, l, h) {
  const out = new Float32Array(att.n), o = (l * att.H + h) * att.n;
  for (let t = 0; t < att.n; t++) out[t] = att.a[o + t] / 65535;
  return out;
}

function recordFor(j, pending, chosen, typed, cfg) {
  const ctx = windowOf(S.ids);
  const s = typed
    ? sample(pending.logits, ctx, { temperature: 1, topK: 0, topP: 1, repetitionPenalty: 1 })
    : sample(pending.logits, ctx, cfg);
  if (!typed) chosen = s.id;
  const row = (id, k) => ({ id, raw: s.raw[id], fin: s.final[id], rank: k,
                            pen: s.penalized.has(id), cut: s.removed.get(id) });
  return {
    j, chosen, typed, start: pending.start, att: packAttention(pending.attention),
    top: s.order.slice(0, TOP_N).map(row),
    mine: row(chosen, s.order.indexOf(chosen)),
    cfg: { ...cfg },
  };
}

function trimAttention() {
  const old = S.records.length - 1 - KEEP_ATTENTION;
  if (old >= 1 && S.records[old]) S.records[old].att = null;
}

// ---------------------------------------------------------------- inspector
function select(j) {
  if (j < 1 || !S.records[j]) {
    els.inspIntro.textContent = "The first token has nothing before it, so there was no prediction. Pick a later token.";
    els.inspGrid.hidden = true;
    return;
  }
  els.stream.querySelector(".t.sel")?.classList.remove("sel");
  els.stream.querySelector(`.t[data-j="${j}"]`)?.classList.add("sel");
  S.selected = j;
  const r = S.records[j];
  els.inspGrid.hidden = false;
  els.inspIntro.textContent = r.typed
    ? `Token ${j + 1} is from your prompt. Here is what the model expected at that point, compared with what you actually typed.`
    : `Token ${j + 1} was written by the model. Here is how it chose it.`;
  renderChoices(r);
  renderHeads(r);
  renderAttention(r);
}

function renderChoices(r) {
  const name = JSON.stringify(tok.vocab[r.chosen]);
  const seen = j0 => j0 - r.start;
  const c = r.cfg;
  const knobs = [`temperature ${c.temperature}`, `top-k ${c.topK || "off"}`, `top-p ${c.topP >= 1 ? "off" : c.topP}`,
                 `repetition penalty ${c.repetitionPenalty === 1 ? "off" : c.repetitionPenalty}`].join(", ");
  els.choiceExplain.innerHTML = r.typed
    ? `The model read the ${seen(r.j)} tokens in view and gave a probability to all ${tok.vocab.length.toLocaleString()} tokens it knows. You typed <strong></strong>, which it ranked <strong>#${r.mine.rank + 1}</strong> at ${pct(r.mine.raw)}.`
    : `The model read the ${seen(r.j)} tokens in view and gave a probability to all ${tok.vocab.length.toLocaleString()} tokens it knows. The sampling settings reshaped those odds (${knobs}), then it drew <strong></strong>, ranked <strong>#${r.mine.rank + 1}</strong>, at random from the blue odds.`;
  els.choiceExplain.querySelector("strong").textContent = name;

  els.bars.textContent = "";
  const rows = r.top.slice();
  if (!rows.some((x) => x.id === r.chosen)) rows.push({ ...r.mine, extra: true });
  const max = Math.max(...rows.map((x) => Math.max(x.raw, r.typed ? 0 : x.fin)), 1e-9);
  for (const x of rows) {
    if (x.extra) {
      const gap = document.createElement("div");
      gap.className = "gap";
      gap.textContent = `… down to rank #${x.rank + 1}`;
      els.bars.append(gap);
    }
    const row = document.createElement("div");
    row.className = "bar" + (x.id === r.chosen ? " chosen" : "") + (!r.typed && x.cut ? " cut" : "");
    const lab = visible(tok.vocab[x.id], document.createElement("span"));
    lab.className = "lab";
    const track = document.createElement("span");
    track.className = "track";
    const raw = document.createElement("span"); raw.className = "raw"; raw.style.width = (x.raw / max) * 100 + "%";
    track.append(raw);
    if (!r.typed) {
      const fin = document.createElement("span"); fin.className = "fin"; fin.style.width = (x.fin / max) * 100 + "%";
      track.append(fin);
    }
    const num = document.createElement("span");
    num.className = "num";
    num.textContent = pct(r.typed ? x.raw : x.fin);
    const tag = document.createElement("span");
    tag.className = "tag";
    if (!r.typed) tag.textContent = [x.pen && "repeat penalty", x.cut && `cut by ${x.cut}`].filter(Boolean).join(", ");
    row.title = `model's raw odds ${pct(x.raw)}; after sampling settings ${pct(x.fin)}${tag.textContent ? " (" + tag.textContent + ")" : ""}`;
    row.append(lab, track, num, tag);
    els.bars.append(row);
  }
}

function weightsFor(r) {
  const { att } = r;
  if (S.head === "avg") {
    const out = new Float32Array(att.n);
    for (let l = 0; l < att.L; l++) for (let h = 0; h < att.H; h++) {
      const w = headWeights(att, l, h);
      for (let t = 0; t < att.n; t++) out[t] += w[t] / (att.L * att.H);
    }
    return out;
  }
  const [l, h] = S.head.split(",").map(Number);
  return headWeights(att, l, h);
}

function renderHeads(r) {
  els.heads.textContent = "";
  if (!r.att) {
    els.headsNote.textContent = `To save memory, attention is only kept for the most recent ${KEEP_ATTENTION} tokens. Pick a later token.`;
    els.attnCtx.textContent = "";
    return;
  }
  const { L, H } = r.att;
  els.headsNote.textContent = `To make this choice, the newest position looked back at the tokens before it. Each of the ${L} layers has ${H} heads, and each head looks for different things. Darker means more attention.`;
  els.heads.style.gridTemplateColumns = `auto repeat(${H}, minmax(0, 1fr))`;
  els.heads.append(document.createElement("span"));
  for (let h = 0; h < H; h++) {
    const c = document.createElement("span"); c.className = "rowlab col"; c.textContent = `head ${h + 1}`;
    els.heads.append(c);
  }
  for (let l = 0; l < L; l++) {
    const lab = document.createElement("span"); lab.className = "rowlab"; lab.textContent = `layer ${l + 1}`;
    els.heads.append(lab);
    for (let h = 0; h < H; h++) {
      const w = headWeights(r.att, l, h);
      let best = 0;
      for (let t = 1; t < w.length; t++) if (w[t] > w[best]) best = t;
      const b = document.createElement("button");
      b.type = "button";
      b.setAttribute("aria-pressed", S.head === `${l},${h}`);
      b.title = `Layer ${l + 1}, head ${h + 1}: looked hardest at token ${r.start + best + 1} (${pct(w[best])})`;
      const strong = document.createElement("b"); strong.textContent = pct(w[best]);
      b.append(strong, visible(tok.vocab[S.ids[r.start + best]], document.createElement("span")));
      b.addEventListener("click", () => { S.head = `${l},${h}`; renderHeads(r); renderAttention(r); });
      els.heads.append(b);
    }
  }
  const avg = document.createElement("button");
  avg.type = "button"; avg.className = "avg";
  avg.setAttribute("aria-pressed", S.head === "avg");
  avg.textContent = `Average of all ${L * H} heads`;
  avg.addEventListener("click", () => { S.head = "avg"; renderHeads(r); renderAttention(r); });
  els.heads.append(avg);
}

function renderAttention(r) {
  els.attnCtx.textContent = "";
  if (!r.att) return;
  const w = weightsFor(r);
  let max = 0;
  for (const v of w) max = Math.max(max, v);
  if (r.start > 0) {
    const gone = document.createElement("div");
    gone.className = "hint gone-note";
    gone.textContent = `The first ${r.start} tokens had already slid out of the ${model.cfg.block_size}-token window, so the model couldn't see them.`;
    els.attnCtx.append(gone);
  }
  for (let t = 0; t < w.length; t++) {
    const s = document.createElement("span");
    s.className = "a" + (t === w.length - 1 ? " q" : "");
    s.textContent = tok.vocab[S.ids[r.start + t]];
    const a = Math.sqrt(w[t] / max);         // sqrt so faint attention is still visible
    s.style.background = `color-mix(in srgb, var(--cobalt) ${Math.round(a * 85)}%, transparent)`;
    if (a > 0.6) s.style.color = "var(--sheet)";
    s.title = `${pct(w[t])} of attention`;
    els.attnCtx.append(s);
  }
  const note = document.createElement("div");
  note.className = "hint attn-note";
  note.textContent = "The outlined token is the newest position, the one doing the looking. Hover any token for its exact share.";
  els.attnCtx.append(note);
}

// ---------------------------------------------------------------- generation
async function prime() {
  const text = modelInput();
  const ids = tok.encode(text);
  if (!ids.length) { status("Type a prompt first."); return false; }
  if (!model.canSlide && ids.length >= model.cfg.block_size) {
    status(`That prompt is ${ids.length} tokens, but ${current.name} can only see ${model.cfg.block_size}. Shorten it.`);
    return false;
  }
  model.reset();
  owner = "inspect";
  Object.assign(S, { ids: [], records: [], checkFrom: 0, goneUpTo: 0, promptLen: ids.length,
                     pending: null, primedFor: text, selected: -1 });
  els.inspGrid.hidden = true;
  els.inspIntro.textContent = "Click a token in the output to see how it was chosen.";
  setStage(1);
  status(`Reading your prompt: ${ids.length} tokens.`);
  await sleep(speed() === "slow" ? 500 : 0);
  setStage(3);
  for (let i = 0; i < ids.length; i++) {
    if (i > 0) { S.records[i] = recordFor(i, S.pending, ids[i], true, settings()); trimAttention(); }
    S.ids.push(ids[i]);
    addTokenSpan(i, false);
    S.pending = model.step(ids[i]);
    if (i % 64 === 63) { status(`Reading your prompt: ${i + 1} of ${ids.length} tokens.`); await frame(); }
  }
  markGone(model.windowStart());
  return true;
}

async function animateStages() {
  if (speed() !== "slow") { setStage(5); return; }
  for (const n of [2, 3, 4, 5]) { setStage(n); await sleep(DELAY.slow / 5); }
}

async function generateOne(cfg) {
  if (!model.canSlide && model.pos >= model.cfg.block_size) {
    status(`${current.name}'s ${model.cfg.block_size}-token window is full. It learned one position embedding per slot, so unlike the RoPE models it can't slide, and it stops here.`);
    return false;
  }
  await animateStages();
  const j = S.ids.length;
  const rec = recordFor(j, S.pending, null, false, cfg);
  S.records[j] = rec;
  trimAttention();
  S.ids.push(rec.chosen);
  addTokenSpan(j, true);
  if (speed() === "slow") setStage(6);
  select(j);
  // A fine-tuned model ends its answer with <|endoftext|>: stop there.
  if (tok.eosId !== null && rec.chosen === tok.eosId) {
    S.pending = null;                        // nothing sensible follows; Generate starts a fresh answer
    status(`The model picked <|endoftext|>, the end-of-${current.kind === "chat" ? "reply" : "answer"} token it learned in fine-tuning, so it stopped after ${S.ids.length - S.promptLen} tokens. Press Generate for another answer.`);
    return false;
  }
  S.pending = model.step(rec.chosen);        // the KV cache slides once it is full
  markGone(model.windowStart());
  const from = Math.max(S.promptLen, S.checkFrom);
  const written = tok.decode(S.ids.slice(from));
  for (const stop of stopStrings()) {
    const at = written.indexOf(stop);
    if (at < 0) continue;
    if (stop === DOC_SEP) {
      // Documents in the pre-training data are separated by two blank lines.
      status(`The model wrote two blank lines, which is how documents ended in its training data, so it stopped after ${S.ids.length - S.promptLen} tokens. Press Generate to make it carry on anyway.`);
      S.docEnded = true;
    } else {
      // The model started a new question: drop that part and stop.
      trimFrom(from, at);
      status(`The model began a new "${stop.trim()}" ${current.kind === "chat" ? "turn" : "block"}, so its answer ended there (${S.ids.length - S.promptLen} tokens). Press Generate for another answer.`);
    }
    return false;
  }
  return true;
}

// Remove the generated tokens from character `offset` (counted from token `from`) onwards.
function trimFrom(from, offset) {
  let acc = 0, cut = S.ids.length;
  for (let j = from; j < S.ids.length; j++) {
    acc += tok.vocab[S.ids[j]].length;
    if (acc > offset) { cut = j; break; }
  }
  while (els.stream.children.length > cut) els.stream.lastChild.remove();
  S.ids.length = cut;
  S.records.length = cut;
  S.pending = null;                          // the cache has read the dropped tokens: re-read next time
  select(Math.max(1, Math.min(S.selected, cut - 1)));
}

function contextStatus() {
  const W = model.cfg.block_size, n = S.ids.length;
  const made = `Wrote ${n - S.promptLen} tokens.`;
  return n <= W
    ? `${made} Context: ${n} of ${W} tokens.`
    : `${made} The ${W}-token window is full, so it slides: the model now sees tokens ${n - W + 1}–${n}, and older ones are faded.`;
}

function setRunning(on) {
  S.running = on;
  els.go.disabled = on || !model;
  els.step.disabled = on || !model;
  els.stop.disabled = !on;
  if (!on) {
    setStage(0);
    if (S.onIdle) { S.onIdle(); S.onIdle = null; }
  }
}

function stopRunning() {
  if (!S.running) return Promise.resolve();
  S.stopReq = true;
  return new Promise((r) => { S.onIdle = r; });
}

async function run(count) {
  if (S.running || C.busy || !model) return;
  setRunning(true);
  S.stopReq = false;
  const input = modelInput();
  const resumed = S.docEnded && S.primedFor === input;
  S.docEnded = false;
  try {
    if (S.primedFor !== input || !S.pending || owner !== "inspect") {
      if (!(await prime())) return;
    }
    if (resumed) S.checkFrom = S.ids.length;
    const cfg = settings();
    const n = count ?? cfg.maxNew;
    for (let made = 0; made < n && !S.stopReq; made++) {
      if (!(await generateOne(cfg))) break;
      status(contextStatus());
      const d = DELAY[speed()];
      if (d) await sleep(d); else await frame();
    }
    if (S.stopReq) status(`Stopped after ${S.ids.length - S.promptLen} tokens. Press Generate or Next token to continue.`);
  } finally {
    setRunning(false);
  }
}

// ---------------------------------------------------------------- models: registry, loading, switching
const fmtInt = (n) => n.toLocaleString("en-US");
const mb = (bytes) => `${(bytes / 1e6).toFixed(1)} MB`;

function renderPresets(entry) {
  els.presets.textContent = "";
  for (const p of entry.presets) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = p.label;
    b.title = p.prompt;
    b.addEventListener("click", () => { els.prompt.value = p.prompt; renderPromptChips(); els.prompt.focus(); });
    els.presets.append(b);
  }
}

function applyDefaults(d) {
  const set = (el, v) => { el.value = v; el.dispatchEvent(new Event("input")); };
  set(els.temp, d.temperature); set(els.topk, d.topK); set(els.topp, d.topP);
  set(els.rep, d.repetitionPenalty); set(els.len, d.maxNew);
}

function fill(name, value) {
  for (const el of document.querySelectorAll(`[data-fill="${name}"]`)) el.textContent = value;
}

// Update every model-specific part of the page for `entry`, whose weights are `m`.
function applyModel(entry, m) {
  onnxActive = false;
  const prev = current;
  model = m; tok = m.tokenizer; current = entry;
  baseStops = entry.kind === "base" ? (entry.stop || []) : [];
  format = entry.kind === "qa" ? (m.meta.prompt_format || entry.promptFormat)
         : entry.kind === "chat" ? chatFormat(m, entry) : null;
  const c0 = m.cfg;
  KEEP_ATTENTION = Math.max(50, Math.floor(ATTENTION_BUDGET / (c0.n_layer * c0.n_head * c0.block_size)));
  const meta = m.meta, c = m.cfg, n = m.numParams();
  const merges = meta.tokenizer.merges.length, specials = meta.tokenizer.specials || [];
  const ppl = Math.exp(meta.val_loss), bytes = m.binBytes || meta.bin_bytes || 0;
  const qa = entry.kind === "qa", chat = entry.kind === "chat", tuned = qa || chat;

  document.title = `mini-gpt ${entry.name}, opened up`;
  els.lede.textContent = entry.tagline;
  els.stats.textContent = `${(n / 1e6).toFixed(1)} million parameters in ${c.n_layer} layers with ${c.n_head} attention heads each, a ${fmtInt(tok.vocab.length)}-token vocabulary and a ${c.block_size}-token context window${model.canSlide ? " that slides for longer text" : ""}. ${chat ? "Fine-tuned for chat" : qa ? "Fine-tuned" : "Trained"} for ${fmtInt(meta.step)} steps; validation perplexity ${ppl.toFixed(1)}${chat ? " on assistant replies" : ""}.`;

  els.card.name.textContent = entry.label;
  els.card.kind.textContent = chat ? "chatbot" : qa ? "Q&A assistant" : entry.kindLabel || "base model";
  els.card.kind.className = "kind" + (tuned ? " qa" : "");
  els.card.arch.textContent = model.arch === "v1"
    ? `${c.n_layer} layers × ${c.n_head} heads, width ${c.n_embd}, GELU MLP ${fmtInt(4 * c.n_embd)}, ${c.block_size}-token context (learned positions, LayerNorm)`
    : `${c.n_layer} layers × ${c.n_head} heads, width ${c.n_embd}, SwiGLU ${fmtInt(c.mlp_hidden)}, ${c.block_size}-token context (RoPE, RMSNorm)`;
  els.card.params.textContent = `${(n / 1e6).toFixed(2)}M (${fmtInt(n)})`;
  els.card.vocab.textContent = `${fmtInt(tok.vocab.length)} BPE tokens: ${meta.tokenizer.base_chars.length} characters + ${fmtInt(merges)} merges` +
    (specials.length ? ` + ${specials.join(", ")}` : "");
  els.card.val.textContent = `loss ${meta.val_loss.toFixed(3)} · perplexity ${ppl.toFixed(2)} at step ${fmtInt(meta.step)}, ${entry.valNote}`;
  els.card.size.textContent = bytes ? `${mb(bytes)} of int8 weights (float32 would be ${mb(n * 4)})` : "int8 weights";
  els.card.data.textContent = entry.data;
  els.card.train.textContent = entry.training;

  fill("n_embd", c.n_embd); fill("n_layer", c.n_layer); fill("block_size", c.block_size);
  fill("merges", fmtInt(merges)); fill("size", bytes ? mb(bytes) : "int8");
  const tied = tok.vocab.length * c.n_embd;
  fill("tied", tied >= 1e6 ? `${(tied / 1e6).toFixed(1)} million` : fmtInt(Math.round(tied / 1e4) * 1e4));
  els.learnSize.textContent = `This model has about ${(n / 1e6).toFixed(1)} million parameters.`;
  els.learnMistakes.textContent = entry.mistakes;
  els.learnSft.hidden = !qa;
  if (qa) els.learnSft.open = true;
  els.learnChat.hidden = !chat;
  if (chat) els.learnChat.open = true;

  renderPresets(entry);
  els.qaMode.hidden = !tuned;
  if (tuned) els.qaWrap.checked = true;
  els.qaWrap.parentElement.lastChild.textContent = chat ? " Chat format" : " Q&A format";
  els.qaExplain.innerHTML = chat
    ? "Your message is wrapped in the chat markers the model was fine-tuned on, and it stops at <code>&lt;|endoftext|&gt;</code> or the next <code>&lt;|user|&gt;</code>. Untick to send the raw prompt."
    : "Your question is wrapped in the template the model was fine-tuned on, and it stops at <code>&lt;|endoftext|&gt;</code> or <code>### Question:</code>. Untick to send the raw prompt.";
  applyDefaults(entry.defaults);
  // Swap the prompt for this model's first preset, unless you wrote your own.
  const untouched = !prev || !els.prompt.value.trim() || prev.presets.some((p) => p.prompt === els.prompt.value);
  if (untouched) els.prompt.value = entry.presets[0].prompt;

  // Fresh state: the stream, records and attention maps belong to the old model.
  model.reset();
  owner = null;
  setupChat(entry, m);
  Object.assign(S, { ids: [], promptLen: 0, records: [], pending: null, primedFor: null, selected: -1,
                     head: "avg", goneUpTo: 0, checkFrom: 0, docEnded: false });
  els.stream.innerHTML = `<p class="empty">Press Generate to start, or Next token to go one step at a time.</p>`;
  els.inspGrid.hidden = true;
  els.inspIntro.textContent = "Click a token in the output to see how it was chosen.";
  els.heads.textContent = ""; els.attnCtx.textContent = "";
  renderPromptChips();
  status(prev && prev !== entry ? `Switched to ${entry.name}. Sampling settings were reset to its defaults.` : "");
}

async function getModel(entry) {
  if (loaded.has(entry.id)) {
    const m = loaded.get(entry.id);
    loaded.delete(entry.id); loaded.set(entry.id, m);      // most recently used last
    return m;
  }
  const m = await GPT.load("web/", entry.prefix, (f) => {
    els.loadNote.textContent = `Loading ${entry.name}… ${Math.round(f * 100)}%`;
  });
  loaded.set(entry.id, m);
  while (loaded.size > CACHE_MODELS) loaded.delete(loaded.keys().next().value);
  return m;
}

let switching = 0;
async function switchTo(id) {
  const entry = MODELS.find((e) => e.id === id && available.get(e.id)) || MODELS.find((e) => e.id === DEFAULT_MODEL);
  const ticket = ++switching;
  await Promise.all([stopRunning(), stopChat()]);
  if (entry.engine === "onnx") { await switchToOnnx(entry, ticket); return; }
  els.modelSelect.value = entry.id;
  els.go.disabled = els.step.disabled = true;
  els.loadNote.textContent = loaded.has(entry.id) ? "" : `Loading ${entry.name}…`;
  try {
    const m = await getModel(entry);
    if (ticket !== switching) return;                       // another switch started meanwhile
    applyModel(entry, m);
    els.loadNote.textContent = "";
    if (location.hash !== `#model=${entry.id}` && (entry.id !== DEFAULT_MODEL || location.hash))
      history.replaceState(null, "", `#model=${entry.id}`);
  } catch (err) {
    console.error(err);
    if (ticket !== switching) return;
    els.loadNote.textContent = `${entry.name} didn't load.`;
    if (!model) els.stats.textContent = "The model files didn't load. If you opened index.html straight from disk, serve the folder instead (for example: python -m http.server) and open it from there.";
    if (current) els.modelSelect.value = current.id;
  } finally {
    if (ticket === switching) setRunning(false);
  }
}

// ---------------------------------------------------------------- SmolLM2 (engine: onnx, see onnx_engine.js)
// This model runs on the GPU through ONNX Runtime Web, not gpt.js. It has no token inspector or
// attention view. Its files are loaded only when picked, and never kept in the browser's storage.
let onnxActive = false;
let onnxEngine = null;                 // the onnx_engine.js module, once loaded
const onnxChat = [];                   // the conversation sent to the model: {role, content}

async function switchToOnnx(entry, ticket) {
  els.modelSelect.value = entry.id;
  els.go.disabled = els.step.disabled = true;
  els.loadNote.textContent = `Loading ${entry.name}…`;
  try {
    if (!navigator.onLine) throw new Error("it needs an internet connection to download its files.");
    const eng = await import("./onnx_engine.js");
    await eng.loadSmolLM2((msg) => { if (ticket === switching) els.loadNote.textContent = `Loading ${entry.name}… ${msg}`; });
    if (ticket !== switching) return;
    onnxEngine = eng;
    enterOnnx(entry);
    els.loadNote.textContent = "";
    if (location.hash !== `#model=${entry.id}`) history.replaceState(null, "", `#model=${entry.id}`);
  } catch (err) {
    console.error(err);
    if (ticket !== switching) return;
    els.loadNote.textContent = `${entry.name} didn’t load: ${err.message}`;
    if (current) els.modelSelect.value = current.id;
  } finally {
    if (ticket === switching) setRunning(false);
  }
}

function enterOnnx(entry) {
  onnxActive = true;
  current = entry;
  format = null;
  baseStops = [];
  onnxChat.length = 0;
  document.title = `mini-gpt ${entry.name}, opened up`;
  els.lede.textContent = entry.tagline;
  els.stats.textContent = "This chat model runs on your GPU through ONNX Runtime Web rather than the page’s own engine, so the token inspector and attention view are not available for it.";
  els.card.name.textContent = entry.label;
  els.card.kind.textContent = "chatbot";
  els.card.kind.className = "kind qa";
  els.card.arch.textContent = "Llama-style, 32 layers, 15 attention heads (5 key/value heads), 4,096-token window";
  els.card.params.textContent = "361.8 million";
  els.card.vocab.textContent = "49,152 BPE tokens";
  els.card.val.textContent = "Not measured on this page";
  els.card.size.textContent = "About 300 MB of 4-bit weights, downloaded from Hugging Face on each visit";
  els.card.data.textContent = entry.credit;
  els.card.train.textContent = entry.training;
  setupOnnxChat(entry);
}

function setupOnnxChat(entry) {
  Object.assign(C, { fed: [], pending: null, stopReq: false, markers: null, endIds: new Set() });
  for (const el of chatEls.thread.querySelectorAll(".msg")) el.remove();
  chatEls.welcome.hidden = false;
  chatEls.modes.hidden = true;                    // no inspector for this model
  chatEls.view.hidden = false;
  chatEls.inspect.hidden = true;
  chatEls.searchRow.hidden = true;
  chatEls.searchBox.checked = false;
  chatEls.welcomeH.textContent = `Hi! I’m ${entry.name}.`;
  chatEls.welcomeP.textContent = entry.welcome;
  chatEls.starters.textContent = "";
  for (const p of entry.presets) {
    const b = document.createElement("button");
    b.type = "button"; b.textContent = p.prompt; b.dataset.starter = p.prompt;
    b.addEventListener("click", () => sendMessage(p.prompt));
    chatEls.starters.append(b);
  }
  chatEls.input.placeholder = `Message ${entry.name}…`;
  chatEls.input.disabled = chatEls.send.disabled = false;
  const d = entry.defaults, set = (el, v) => { el.value = v; el.dispatchEvent(new Event("input")); };
  set(chatEls.temp, d.temperature); set(chatEls.topk, d.topK); set(chatEls.topp, d.topP);
  set(chatEls.rep, d.repetitionPenalty); set(chatEls.len, Math.min(d.maxNew, +chatEls.len.max));
  if (matchMedia("(max-width: 1000px)").matches) chatEls.settings.open = false;
  chatEls.meter.textContent = "";
  setMode("chat");
}

async function sendOnnx(text) {
  text = text.trim();
  if (!text || C.busy || S.running || !onnxEngine) return;
  setChatBusy(true);
  C.stopReq = false;
  bubble("user", text);
  const out = bubble("assistant");
  out.classList.add("thinking");
  onnxChat.push({ role: "user", content: text });
  try {
    out.classList.remove("thinking");
    out.classList.add("typing");
    const res = await onnxEngine.reply(onnxChat, chatSettings(), (t) => { out.textContent = t; }, () => C.stopReq);
    out.textContent = res.text || "(no reply; try asking again)";
    if (res.broken) {
      onnxChat.pop();                             // the reply can't be trusted, so it is not kept in the conversation
      out.append(srcDiv("The GPU returned unusable output for this reply. Try another browser or computer, or pick another model."));
    } else {
      onnxChat.push({ role: "assistant", content: res.text });
      if (res.stopped) {
        const note = document.createElement("span");
        note.className = "cut-note";
        note.textContent = " (stopped)";
        out.append(note);
      }
    }
  } catch (err) {
    console.error(err);
    onnxChat.pop();
    out.textContent = `Something went wrong: ${err.message}`;
  } finally {
    out.classList.remove("thinking", "typing");
    chatEls.thread.scrollTop = chatEls.thread.scrollHeight;
    setChatBusy(false);
    if (!chatEls.view.hidden) chatEls.input.focus();
  }
}

// Which models are on the server? A model is "coming soon" until web/<prefix>.json exists.
async function probe() {
  await Promise.all(MODELS.map(async (e) => {
    if (e.engine === "onnx" || e.link) { available.set(e.id, true); return; }   // no files on the server; checked when picked
    try {
      const r = await fetch(`web/${e.prefix}.json`, { method: "HEAD", cache: "no-cache" });
      available.set(e.id, r.ok);
    } catch { available.set(e.id, e.id === DEFAULT_MODEL); }
  }));
  els.modelSelect.textContent = "";
  const groups = [["Models", MODELS.filter((e) => !e.legacy)], ["Earlier models", MODELS.filter((e) => e.legacy)]];
  for (const [title, list] of groups) {
    if (!list.length) continue;
    const g = document.createElement("optgroup");
    g.label = title;
    for (const e of list) {
      const o = document.createElement("option");
      o.value = e.id;
      o.disabled = !available.get(e.id);
      o.textContent = e.label + (o.disabled ? " (coming soon)" : "");
      g.append(o);
    }
    els.modelSelect.append(g);
  }
  const soon = MODELS.filter((e) => !available.get(e.id));
  els.badge.hidden = !soon.length;
  els.badge.textContent = soon.map((e) => `${e.name}: coming soon`).join(" · ");
  els.badge.title = soon.length ? "Not uploaded yet. Train and export it with the steps in colab_setup.md, then add web/<prefix>.json and .bin." : "";
}

// ---------------------------------------------------------------- chat (chat models: v5 Chat)
// The conversation is one token stream in the model's KV cache:
//   <|user|>\n{message}\n<|assistant|>\n{reply}\n<|user|>\n...
// Each new message feeds only its own tokens; the reply is sampled until the model
// writes <|endoftext|> or starts another turn. The end marker itself is not fed.
const C = {
  fed: [],          // token ids in the model's cache, oldest first
  pending: null,    // model output after the last fed token
  busy: false,
  stopReq: false,
  onIdle: null,
  markers: null,    // {user, assistant, end} strings
  endIds: new Set(),
};
const chatEls = {
  modes: $("modes"), view: $("chat-view"), inspect: $("inspect-view"),
  thread: $("thread"), welcome: $("welcome"), welcomeH: $("welcome-h"), welcomeP: $("welcome-p"), starters: $("starters"),
  input: $("chat-input"), send: $("send"), stop: $("chat-stop"), settings: $("chat-settings"),
  composer: $("composer"), meter: $("ctx-meter"), newChat: $("new-chat"), toInspector: $("to-inspector"),
  temp: $("c-temp"), topk: $("c-topk"), topp: $("c-topp"), rep: $("c-rep"), len: $("c-len"),
  searchRow: $("c-search-row"), searchBox: $("c-search"), sourceBox: $("c-source"), toolsBox: $("c-tools"),
};
// The search index is fetched on the first search, then kept.
let searchIdx = null, searchLoad = null;
const getSearchIndex = () => searchIdx ? Promise.resolve(searchIdx)
  : (searchLoad ||= loadSearchIndex("web/search_index.json.gz").then((i) => (searchIdx = i)));
const srcDiv = (text) => {
  const el = document.createElement("div");
  el.className = "src-note";
  el.textContent = text;
  return el;
};
const chatSettings = () => ({
  temperature: +chatEls.temp.value, topK: +chatEls.topk.value, topP: +chatEls.topp.value,
  repetitionPenalty: +chatEls.rep.value, maxNew: +chatEls.len.value,
});
const yieldUI = () => new Promise((r) => setTimeout(r, 0));

// The chat markers: the export's chat block (v5 branch), a chat prompt_format, or the registry's.
function chatMarkers(m, entry) {
  if (m.meta.chat) return m.meta.chat;
  const pf = m.meta.prompt_format;
  if (pf && pf.template.includes("<|user|>")) return { user: "<|user|>", assistant: "<|assistant|>", end: pf.eos || "<|endoftext|>" };
  return entry.chat;
}
function chatFormat(m, entry) {
  const k = chatMarkers(m, entry);
  return { template: `${k.user}\n{prompt}\n${k.assistant}\n`, stop: [k.user, k.assistant], eos: k.end };
}

function setMode(mode) {
  const chatOn = current?.kind === "chat";
  if (!chatOn) mode = "inspect";
  for (const t of chatEls.modes.querySelectorAll("[role=tab]")) t.setAttribute("aria-selected", String(t.dataset.mode === mode));
  chatEls.view.hidden = mode !== "chat";
  chatEls.inspect.hidden = mode !== "inspect";
  if (mode === "chat" && !chatEls.input.disabled) chatEls.input.focus();
}

function setupChat(entry, m) {
  const chat = entry.kind === "chat";
  Object.assign(C, { fed: [], pending: null, stopReq: false });
  for (const el of chatEls.thread.querySelectorAll(".msg")) el.remove();
  chatEls.welcome.hidden = false;
  chatEls.modes.hidden = !chat;
  if (!chat) { C.markers = null; C.endIds = new Set(); setMode("inspect"); return; }
  chatEls.searchRow.hidden = !entry.search;      // search only for models trained on search examples
  if (!entry.search) chatEls.searchBox.checked = false;
  C.markers = chatMarkers(m, entry);
  C.endIds = new Set([C.markers.end, C.markers.user, C.markers.assistant].map((t) => m.tokenizer.specialId(t)).filter((i) => i !== undefined));
  const ok = C.endIds.size > 0;
  chatEls.welcomeH.textContent = `Hi! I’m ${entry.name}.`;
  chatEls.welcomeP.textContent = ok ? (entry.welcome || "Say hello, or pick a starter below.")
    : "This model was exported without chat markers, so only the token inspector is available.";
  chatEls.starters.textContent = "";
  for (const p of entry.presets) {
    const b = document.createElement("button");
    b.type = "button"; b.textContent = p.prompt; b.dataset.starter = p.prompt;
    b.addEventListener("click", () => sendMessage(p.prompt));
    chatEls.starters.append(b);
  }
  chatEls.input.placeholder = `Message ${entry.name}…`;
  chatEls.input.disabled = chatEls.send.disabled = !ok;
  const d = entry.defaults, set = (el, v) => { el.value = v; el.dispatchEvent(new Event("input")); };
  set(chatEls.temp, d.temperature); set(chatEls.topk, d.topK); set(chatEls.topp, d.topP);
  set(chatEls.rep, d.repetitionPenalty); set(chatEls.len, Math.min(d.maxNew, +chatEls.len.max));
  if (matchMedia("(max-width: 1000px)").matches) chatEls.settings.open = false;   // phones: chat first
  updateMeter();
  setMode(ok ? "chat" : "inspect");
}

function bubble(role, text = "") {
  chatEls.welcome.hidden = true;
  const row = document.createElement("div");
  row.className = `msg ${role}`;
  const who = document.createElement("span");
  who.className = "who";
  who.textContent = role === "user" ? "You" : current.name;
  const b = document.createElement("div");
  b.className = "bubble";
  b.textContent = text;
  row.append(who, b);
  chatEls.thread.append(row);
  chatEls.thread.scrollTop = chatEls.thread.scrollHeight;
  return b;
}

function updateMeter() {
  if (onnxActive) { chatEls.meter.textContent = ""; return; }
  const W = model.cfg.block_size, n = C.fed.length;
  chatEls.meter.textContent = n <= W
    ? `Context: ${fmtInt(n)} of ${fmtInt(W)} tokens`
    : `Context: ${fmtInt(n)} tokens; the model sees the latest ${fmtInt(W)}, so the oldest messages have slid out of view`;
  chatEls.meter.classList.toggle("full", n > W);
}

function setChatBusy(on) {
  C.busy = on;
  chatEls.send.disabled = on || (!onnxActive && !C.endIds.size);
  chatEls.stop.hidden = !on;
  chatEls.newChat.disabled = on;
  chatEls.toInspector.disabled = on;
  for (const b of chatEls.starters.querySelectorAll("button")) b.disabled = on;
  if (!on && C.onIdle) { C.onIdle(); C.onIdle = null; }
}

function stopChat() {
  if (!C.busy) return Promise.resolve();
  C.stopReq = true;
  return new Promise((r) => { C.onIdle = r; });
}

async function feed(ids) {
  if (owner !== "chat") {            // the inspector used the model: rebuild the chat's cache
    model.reset();
    owner = "chat";
    S.pending = null;                // and the inspector re-reads its prompt next time
    const old = C.fed;
    C.fed = [];
    ids = [...old, ...ids];
  }
  for (let i = 0; i < ids.length; i++) {
    C.pending = model.step(ids[i]);
    C.fed.push(ids[i]);
    if (i % 16 === 15) await yieldUI();
  }
}

async function sendMessage(text) {
  if (onnxActive) return sendOnnx(text);
  text = text.trim().replace(/<\|/g, "< |");      // typed text can't fake a chat marker
  if (!text || C.busy || S.running || !model || !C.endIds.size) return;
  const m = model;
  setChatBusy(true);
  C.stopReq = false;
  bubble("user", text);
  const out = bubble("assistant");
  out.classList.add("thinking");
  let srcNote = "";
  try {
    const last = C.fed.length ? tok.vocab[C.fed[C.fed.length - 1]] : "\n";
    const lead = last.endsWith("\n") ? "" : "\n";
    const done = chatEls.toolsBox.checked ? route(text) : null;
    if (done) {                                   // a tool fits the message: the page works it out
      const sentence = done.sentence;
      out.classList.remove("thinking");
      out.textContent = sentence;
      out.append(srcDiv(`worked out by the ${done.label}`));
      // the exchange still goes into the model's context, so follow-up questions make sense
      await feed(tok.encode(`${lead}${C.markers.user}\n${text}\n${C.markers.assistant}\n${sentence}\n${C.markers.end}\n`));
      return;
    }
    let modelText = text;
    if (chatEls.searchBox.checked && !chatEls.searchRow.hidden) {
      try {
        let hits = null, fallback = "";
        const k = current?.searchPassages || 3;     // how many passages the model is shown
        if (chatEls.sourceBox.value === "live") {
          try { hits = await liveWikipediaHits(text, k); }
          catch { fallback = " (live Wikipedia unreachable; used the bundled copy)"; }
        }
        if (!hits) hits = (await getSearchIndex()).search(text, k);
        if (hits.length) {
          modelText = searchPrompt(text, hits);
          srcNote = "sources: " + hits.map((h) => h.title).join("; ") + fallback;
        } else {
          srcNote = "no sources found; answering from memory";
        }
      } catch (e) {
        srcNote = `search unavailable (${e.message})`;
      }
    }
    await feed(tok.encode(`${lead}${C.markers.user}\n${modelText}\n${C.markers.assistant}\n`));
    out.classList.remove("thinking");
    out.classList.add("typing");
    const cfg = chatSettings(), W = model.cfg.block_size, reply = [];
    // Models trained with tools write [[tool: ...]]; the page answers with [[result: ...]] and the model goes on.
    const useTools = !!current?.tools, toolsUsed = [];
    const visible = () => tok.decode(reply).replace(/\[\[(?:tool|result):[^\]]*\]\]/g, "").trim();
    let scanned = 0, ended = false;               // scanned: how much of the reply's text has been checked for a call
    for (let n = 0; n < cfg.maxNew && !C.stopReq && model === m; n++) {
      const s = sample(C.pending.logits, C.fed.slice(-W), cfg);
      if (C.endIds.has(s.id)) { ended = true; break; }
      reply.push(s.id);
      await feed([s.id]);
      if (useTools && toolsUsed.length < 3) {
        const call = nextToolCall(tok.decode(reply), scanned);
        if (call) {
          toolsUsed.push(`${call.query} = ${call.value}`);
          const tag = tok.encode(`\n${resultTag(call.value)}\n`);
          reply.push(...tag);
          await feed(tag);
          scanned = tok.decode(reply).length;
        }
      }
      out.textContent = visible();
      if (n % 2 === 1) { chatEls.thread.scrollTop = chatEls.thread.scrollHeight; updateMeter(); await yieldUI(); }
    }
    out.textContent = visible() || "(no reply; try asking again)";
    if (toolsUsed.length) out.append(srcDiv("tools: " + toolsUsed.join("; ")));
    if (srcNote) out.append(srcDiv(srcNote));
    if (!ended) {
      const note = document.createElement("span");
      note.className = "cut-note";
      note.textContent = C.stopReq ? " (stopped)" : " (reached the reply length limit)";
      out.append(note);
    }
  } finally {
    out.classList.remove("thinking", "typing");
    chatEls.thread.scrollTop = chatEls.thread.scrollHeight;
    updateMeter();
    setChatBusy(false);
    if (!chatEls.view.hidden) chatEls.input.focus();
  }
}

function newChat() {
  if (C.busy) return;
  if (onnxActive) {
    onnxChat.length = 0;
    for (const el of chatEls.thread.querySelectorAll(".msg")) el.remove();
    chatEls.welcome.hidden = false;
    chatEls.input.focus();
    return;
  }
  Object.assign(C, { fed: [], pending: null });
  if (owner === "chat") { model.reset(); owner = null; }
  for (const el of chatEls.thread.querySelectorAll(".msg")) el.remove();
  chatEls.welcome.hidden = false;
  updateMeter();
  chatEls.input.focus();
}

function autoGrow() {
  chatEls.input.style.height = "auto";
  chatEls.input.style.height = Math.min(chatEls.input.scrollHeight + 2, 200) + "px";
}
chatEls.composer.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = chatEls.input.value;
  if (!text.trim() || C.busy) return;
  chatEls.input.value = "";
  autoGrow();
  sendMessage(text);
});
chatEls.input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); chatEls.composer.requestSubmit(); }
});
chatEls.input.addEventListener("input", autoGrow);
chatEls.stop.addEventListener("click", () => { C.stopReq = true; });
chatEls.newChat.addEventListener("click", newChat);
chatEls.toInspector.addEventListener("click", () => {
  if (C.fed.length) {
    els.prompt.value = tok.decode(C.fed.slice(-model.cfg.block_size));
    els.qaWrap.checked = false;                     // the conversation already carries its markers
    renderPromptChips();
  }
  setMode("inspect");
});
for (const t of chatEls.modes.querySelectorAll("[role=tab]")) t.addEventListener("click", () => setMode(t.dataset.mode));

// ---------------------------------------------------------------- wiring
els.go.addEventListener("click", () => run());
els.step.addEventListener("click", () => run(1));
els.stop.addEventListener("click", () => { S.stopReq = true; });
els.prompt.addEventListener("input", renderPromptChips);
els.qaWrap.addEventListener("change", renderPromptChips);
els.modelSelect.addEventListener("change", () => {
  const picked = MODELS.find((e) => e.id === els.modelSelect.value);
  if (picked?.link) {                                   // a demo page, not a text model
    els.modelSelect.value = current?.id ?? DEFAULT_MODEL;
    location.href = picked.link;
    return;
  }
  switchTo(els.modelSelect.value);
});
window.addEventListener("hashchange", () => {
  const id = (location.hash.match(/model=([\w-]+)/) || [])[1];
  if (id && id !== current?.id) switchTo(id);
});
const bindOut = (input, out, fmt) => { const f = () => (out.textContent = fmt(+input.value)); input.addEventListener("input", f); f(); };
bindOut(els.temp, els.tempOut, (v) => v.toFixed(2));
bindOut(els.topk, els.topkOut, (v) => (v === 0 ? "off" : v));
bindOut(els.topp, els.toppOut, (v) => (v >= 1 ? "off" : v.toFixed(2)));
bindOut(els.rep, els.repOut, (v) => (v === 1 ? "off" : v.toFixed(2)));
bindOut(els.len, els.lenOut, (v) => v);
bindOut(chatEls.temp, $("c-temp-out"), (v) => v.toFixed(2));
bindOut(chatEls.topk, $("c-topk-out"), (v) => (v === 0 ? "off" : v));
bindOut(chatEls.topp, $("c-topp-out"), (v) => (v >= 1 ? "off" : v.toFixed(2)));
bindOut(chatEls.rep, $("c-rep-out"), (v) => (v === 1 ? "off" : v.toFixed(2)));
bindOut(chatEls.len, $("c-len-out"), (v) => v);

// ---------------------------------------------------------------- boot
(async () => {
  await probe();
  const want = (location.hash.match(/model=([\w-]+)/) || [])[1] || DEFAULT_MODEL;
  await switchTo(want);
  if (want !== current?.id && MODELS.some((e) => e.id === want))
    status(`${MODELS.find((e) => e.id === want).name} isn't available yet, so ${current?.name ?? "the base model"} is loaded instead.`);
})();

// Theme: follows the system setting until the reader picks one. The pick is kept in this browser.
const themeBtn = $("theme-toggle");
function currentTheme() {
  return document.documentElement.dataset.theme
    || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
}
function paintTheme() {
  const dark = currentTheme() === "dark";
  themeBtn.textContent = dark ? "Light mode" : "Dark mode";
  themeBtn.setAttribute("aria-pressed", String(dark));
}
themeBtn.addEventListener("click", () => {
  const next = currentTheme() === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("theme", next); } catch { /* private mode: the choice lasts this visit only */ }
  paintTheme();
});
paintTheme();
