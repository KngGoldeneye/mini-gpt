import { GPT, sample } from "./gpt.js";
import { MODELS, DEFAULT_MODEL } from "./models.js";

const $ = (id) => document.getElementById(id);
const els = {
  modelSelect: $("model-select"), badge: $("model-badge"), loadNote: $("load-note"),
  lede: $("lede"), presets: $("presets"), qaMode: $("qa-mode"), qaWrap: $("qa-wrap"), qaPreview: $("qa-preview"),
  card: {
    name: $("card-name"), kind: $("card-kind"), arch: $("card-arch"), params: $("card-params"),
    vocab: $("card-vocab"), val: $("card-val"), size: $("card-size"), data: $("card-data"), train: $("card-train"),
  },
  learnSft: $("learn-sft"), learnSize: $("learn-size"), learnMistakes: $("learn-mistakes"),
  stats: $("stats"), prompt: $("prompt"), chips: $("prompt-chips"), tokSummary: $("tok-summary"),
  temp: $("temp"), topk: $("topk"), topp: $("topp"), rep: $("rep"), len: $("len"),
  tempOut: $("temp-out"), topkOut: $("topk-out"), toppOut: $("topp-out"), repOut: $("rep-out"), lenOut: $("len-out"),
  go: $("go"), step: $("step"), stop: $("stop"), status: $("status"),
  stream: $("stream"), bounds: $("bounds"), pipeline: $("pipeline"),
  inspIntro: $("insp-intro"), inspGrid: $("insp-grid"), choiceExplain: $("choice-explain"),
  bars: $("bars"), heads: $("heads"), attnCtx: $("attn-ctx"), headsNote: $("heads-note"),
};
const TOP_N = 12;            // rows shown in the probability chart
const KEEP_ATTENTION = 400;  // keep attention maps for the most recent tokens only (64 heads x 512 each for v3)
const DELAY = { slow: 650, normal: 60, fast: 0 };
const DOC_SEP = "\n\n\n";   // documents were separated by two blank lines in the pre-training data
const CACHE_MODELS = 2;       // loaded models kept in memory, so switching back is instant

let model, tok;
let current = null;           // registry entry (web/models.js) of the loaded model
let format = null;            // Q&A prompt format {template, stop, eos}, or null for raw completion models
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
const stopStrings = () => (format ? format.stop : [DOC_SEP]);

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
    status(`The model picked <|endoftext|>, the end-of-answer token it learned in fine-tuning, so it stopped after ${S.ids.length - S.promptLen} tokens. Press Generate for another answer.`);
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
      status(`The model began a new "${stop.trim()}" block, so its answer ended there (${S.ids.length - S.promptLen} tokens). Press Generate for another answer.`);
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
  if (S.running || !model) return;
  setRunning(true);
  S.stopReq = false;
  const input = modelInput();
  const resumed = S.docEnded && S.primedFor === input;
  S.docEnded = false;
  try {
    if (S.primedFor !== input || !S.pending) {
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
  const prev = current;
  model = m; tok = m.tokenizer; current = entry;
  format = entry.kind === "qa" ? (m.meta.prompt_format || entry.promptFormat) : null;
  const meta = m.meta, c = m.cfg, n = m.numParams();
  const merges = meta.tokenizer.merges.length, specials = meta.tokenizer.specials || [];
  const ppl = Math.exp(meta.val_loss), bytes = m.binBytes || meta.bin_bytes || 0;
  const qa = entry.kind === "qa";

  document.title = `mini-gpt ${entry.name}, opened up`;
  els.lede.textContent = entry.tagline;
  els.stats.textContent = `${(n / 1e6).toFixed(1)} million parameters in ${c.n_layer} layers with ${c.n_head} attention heads each, a ${fmtInt(tok.vocab.length)}-token vocabulary and a ${c.block_size}-token context window${model.canSlide ? " that slides for longer text" : ""}. ${qa ? "Fine-tuned" : "Trained"} for ${fmtInt(meta.step)} steps; validation perplexity ${ppl.toFixed(1)}.`;

  els.card.name.textContent = entry.label;
  els.card.kind.textContent = qa ? "Q&A assistant" : entry.kindLabel || "base model";
  els.card.kind.className = "kind" + (qa ? " qa" : "");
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

  renderPresets(entry);
  els.qaMode.hidden = !qa;
  if (qa) els.qaWrap.checked = true;
  applyDefaults(entry.defaults);
  // Swap the prompt for this model's first preset, unless you wrote your own.
  const untouched = !prev || !els.prompt.value.trim() || prev.presets.some((p) => p.prompt === els.prompt.value);
  if (untouched) els.prompt.value = entry.presets[0].prompt;

  // Fresh state: the stream, records and attention maps belong to the old model.
  model.reset();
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
  await stopRunning();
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

// Which models are on the server? (v3 Pro is "coming soon" until web/model_v3_pro.json exists.)
async function probe() {
  await Promise.all(MODELS.map(async (e) => {
    if (e.status === "dev") { available.set(e.id, false); return; }
    try {
      const r = await fetch(`web/${e.prefix}.json`, { method: "HEAD", cache: "no-cache" });
      available.set(e.id, r.ok);
    } catch { available.set(e.id, e.id === DEFAULT_MODEL); }
  }));
  els.modelSelect.textContent = "";
  const groups = [["Models", MODELS.filter((e) => e.status !== "dev")],
                  ["In development", MODELS.filter((e) => e.status === "dev")]];
  for (const [title, list] of groups) {
    if (!list.length) continue;
    const g = document.createElement("optgroup");
    g.label = title;
    for (const e of list) {
      const o = document.createElement("option");
      o.value = e.id;
      o.disabled = !available.get(e.id);
      o.textContent = e.label + (e.status === "dev" ? " (in development)" : o.disabled ? " (coming soon)" : "");
      g.append(o);
    }
    els.modelSelect.append(g);
  }
  const soon = MODELS.filter((e) => !available.get(e.id) && e.status !== "dev");
  els.badge.hidden = !soon.length;
  els.badge.textContent = soon.map((e) => `${e.name}: coming soon`).join(" · ");
  els.badge.title = soon.length ? "Not uploaded yet. Train and export it with the steps in colab_setup.md." : "";
}

// ---------------------------------------------------------------- wiring
els.go.addEventListener("click", () => run());
els.step.addEventListener("click", () => run(1));
els.stop.addEventListener("click", () => { S.stopReq = true; });
els.prompt.addEventListener("input", renderPromptChips);
els.qaWrap.addEventListener("change", renderPromptChips);
els.modelSelect.addEventListener("change", () => switchTo(els.modelSelect.value));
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

// ---------------------------------------------------------------- boot
(async () => {
  await probe();
  const want = (location.hash.match(/model=([\w-]+)/) || [])[1] || DEFAULT_MODEL;
  await switchTo(want);
  if (want !== current?.id && MODELS.some((e) => e.id === want))
    status(`${MODELS.find((e) => e.id === want).name} isn't available yet, so ${current?.name ?? "the base model"} is loaded instead.`);
})();
