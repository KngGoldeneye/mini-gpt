import { GPT, sample } from "./gpt.js";

// The v5 site publishes one model: v5 Chat (web/model_v5_chat.json + .bin).
const MODEL_PREFIX = "model_v5_chat";

const $ = (id) => document.getElementById(id);
const els = {
  stats: $("stats"), prompt: $("prompt"), chips: $("prompt-chips"), tokSummary: $("tok-summary"),
  temp: $("temp"), topk: $("topk"), topp: $("topp"), rep: $("rep"), len: $("len"),
  tempOut: $("temp-out"), topkOut: $("topk-out"), toppOut: $("topp-out"), repOut: $("rep-out"), lenOut: $("len-out"),
  go: $("go"), step: $("step"), stop: $("stop"), status: $("status"),
  stream: $("stream"), bounds: $("bounds"), pipeline: $("pipeline"),
  inspIntro: $("insp-intro"), inspGrid: $("insp-grid"), choiceExplain: $("choice-explain"),
  bars: $("bars"), heads: $("heads"), attnCtx: $("attn-ctx"), headsNote: $("heads-note"),
};
const TOP_N = 12;            // rows shown in the probability chart
const KEEP_ATTENTION = 300;  // keep attention maps for the most recent tokens only (80 heads x 1,024 each for v5)
const DELAY = { slow: 650, normal: 60, fast: 0 };

let model, tok;
let owner = null;            // which view's text is in the model's KV cache: "chat" or "inspect"
let endIds = new Set();      // tokens that end a reply/document: <|endoftext|>, <|user|>, <|assistant|>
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

// ---------------------------------------------------------------- prompt tokens (live)
function renderPromptChips() {
  const text = els.prompt.value;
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
  els.tokSummary.textContent = ids.length
    ? `Your prompt as tokens: ${text.length} characters became ${ids.length} tokens. The small number is each token's ID in the vocabulary.`
    : "Your prompt as tokens will appear here.";
}

// ---------------------------------------------------------------- stream
function addTokenSpan(j, fresh) {
  if (j === 0) els.stream.textContent = "";
  const s = document.createElement("span");
  s.className = "t" + (j < S.promptLen ? " p" : "") + (fresh ? " fresh" : "");
  s.dataset.j = j;
  s.textContent = tok.vocab[S.ids[j]];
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
  const text = els.prompt.value;
  const ids = tok.encode(text);
  if (!ids.length) { status("Type a prompt first."); return false; }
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
  await animateStages();
  const j = S.ids.length;
  const rec = recordFor(j, S.pending, null, false, cfg);
  S.records[j] = rec;
  trimAttention();
  S.ids.push(rec.chosen);
  addTokenSpan(j, true);
  if (speed() === "slow") setStage(6);
  select(j);
  S.pending = model.step(rec.chosen);        // the KV cache slides once it is full
  markGone(model.windowStart());
  // A chat model ends its turn with <|endoftext|> (or by starting the next <|user|> turn);
  // older models separated documents with two blank lines.
  if (endIds.size ? endIds.has(rec.chosen) : /\n\n\n/.test(tok.decode(S.ids.slice(Math.max(S.promptLen, S.checkFrom))))) {
    const what = endIds.size ? `wrote ${tok.vocab[rec.chosen]}, which ends a reply or document` : "wrote two blank lines, which is how documents ended in its training data";
    status(`The model ${what}, so it stopped after ${S.ids.length - S.promptLen} tokens. Press Generate to make it carry on anyway.`);
    S.docEnded = true;
    return false;
  }
  return true;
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
  els.go.disabled = on;
  els.step.disabled = on;
  els.stop.disabled = !on;
  if (!on) setStage(0);
}

async function run(count) {
  if (S.running) return;
  setRunning(true);
  S.stopReq = false;
  const resumed = S.docEnded && S.primedFor === els.prompt.value;
  S.docEnded = false;
  try {
    if (S.primedFor !== els.prompt.value || !S.pending || owner !== "inspect") {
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

// ---------------------------------------------------------------- wiring
els.go.addEventListener("click", () => run());
els.step.addEventListener("click", () => run(1));
els.stop.addEventListener("click", () => { S.stopReq = true; });
for (const b of document.querySelectorAll("[data-preset]")) {
  b.addEventListener("click", () => { els.prompt.value = b.dataset.preset; renderPromptChips(); els.prompt.focus(); });
}
els.prompt.addEventListener("input", renderPromptChips);
const bindOut = (input, out, fmt) => { const f = () => (out.textContent = fmt(+input.value)); input.addEventListener("input", f); f(); };
bindOut(els.temp, els.tempOut, (v) => v.toFixed(2));
bindOut(els.topk, els.topkOut, (v) => (v === 0 ? "off" : v));
bindOut(els.topp, els.toppOut, (v) => (v >= 1 ? "off" : v.toFixed(2)));
bindOut(els.rep, els.repOut, (v) => (v === 1 ? "off" : v.toFixed(2)));
bindOut(els.len, els.lenOut, (v) => v);

// ---------------------------------------------------------------- chat
// The conversation is one token stream in the model's KV cache:
//   <|user|>\n{message}\n<|assistant|>\n{reply}\n<|user|>\n...
// Each new message feeds only its own tokens; the reply is sampled until the model
// writes <|endoftext|> or starts another turn. The end marker itself is not fed.
const C = {
  fed: [],          // token ids in the model's cache, oldest first
  pending: null,    // model output after the last fed token
  busy: false,
  stopReq: false,
};
const chatEls = {
  thread: $("thread"), welcome: $("welcome"), input: $("chat-input"), send: $("send"), stop: $("chat-stop"),
  composer: $("composer"), meter: $("ctx-meter"), newChat: $("new-chat"), toInspector: $("to-inspector"),
  temp: $("c-temp"), topk: $("c-topk"), topp: $("c-topp"), rep: $("c-rep"), len: $("c-len"),
};
const chatSettings = () => ({
  temperature: +chatEls.temp.value, topK: +chatEls.topk.value, topP: +chatEls.topp.value,
  repetitionPenalty: +chatEls.rep.value, maxNew: +chatEls.len.value,
});
const yieldUI = () => new Promise((r) => setTimeout(r, 0));

function bubble(role, text = "") {
  chatEls.welcome.hidden = true;
  const row = document.createElement("div");
  row.className = `msg ${role}`;
  const who = document.createElement("span");
  who.className = "who";
  who.textContent = role === "user" ? "You" : "v5 Chat";
  const b = document.createElement("div");
  b.className = "bubble";
  b.textContent = text;
  row.append(who, b);
  chatEls.thread.append(row);
  chatEls.thread.scrollTop = chatEls.thread.scrollHeight;
  return b;
}

function updateMeter() {
  const W = model.cfg.block_size, n = C.fed.length;
  chatEls.meter.textContent = n <= W
    ? `Context: ${n.toLocaleString()} of ${W.toLocaleString()} tokens`
    : `Context: ${n.toLocaleString()} tokens; the model sees the latest ${W.toLocaleString()}, so the oldest messages have slid out of view`;
  chatEls.meter.classList.toggle("full", n > W);
}

function setChatBusy(on) {
  C.busy = on;
  chatEls.send.disabled = on;
  chatEls.stop.hidden = !on;
  chatEls.newChat.disabled = on;
  chatEls.toInspector.disabled = on;
  for (const b of document.querySelectorAll("[data-starter]")) b.disabled = on;
}

async function feed(ids) {
  if (owner !== "chat") {            // the inspector used the model: rebuild the chat's cache
    model.reset();
    owner = "chat";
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
  text = text.trim().replace(/<\|/g, "< |");      // typed text can't fake a chat marker
  if (!text || C.busy || !model) return;
  setChatBusy(true);
  C.stopReq = false;
  bubble("user", text);
  const out = bubble("assistant");
  out.classList.add("thinking");
  try {
    const last = C.fed.length ? tok.vocab[C.fed[C.fed.length - 1]] : "\n";
    const seg = (last.endsWith("\n") ? "" : "\n") + `${model.meta.chat.user}\n${text}\n${model.meta.chat.assistant}\n`;
    await feed(tok.encode(seg));
    out.classList.remove("thinking");
    out.classList.add("typing");
    const cfg = chatSettings(), W = model.cfg.block_size, reply = [];
    let ended = false;
    for (let n = 0; n < cfg.maxNew && !C.stopReq; n++) {
      const s = sample(C.pending.logits, C.fed.slice(-W), cfg);
      if (endIds.has(s.id)) { ended = true; break; }
      reply.push(s.id);
      await feed([s.id]);
      out.textContent = tok.decode(reply).trim();
      if (n % 2 === 1) { chatEls.thread.scrollTop = chatEls.thread.scrollHeight; updateMeter(); await yieldUI(); }
    }
    out.textContent = tok.decode(reply).trim() || "(no reply; try asking again)";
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
    chatEls.input.focus();
  }
}

function newChat() {
  if (C.busy) return;
  Object.assign(C, { fed: [], pending: null });
  if (owner === "chat") { model.reset(); owner = null; }
  for (const m of chatEls.thread.querySelectorAll(".msg")) m.remove();
  chatEls.welcome.hidden = false;
  updateMeter();
  chatEls.input.focus();
}

chatEls.composer.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = chatEls.input.value;
  chatEls.input.value = "";
  autoGrow();
  sendMessage(text);
});
chatEls.input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); chatEls.composer.requestSubmit(); }
});
function autoGrow() {
  chatEls.input.style.height = "auto";
  chatEls.input.style.height = Math.min(chatEls.input.scrollHeight + 2, 200) + "px";
}
chatEls.input.addEventListener("input", autoGrow);
chatEls.stop.addEventListener("click", () => { C.stopReq = true; });
chatEls.newChat.addEventListener("click", newChat);
for (const b of document.querySelectorAll("[data-starter]")) b.addEventListener("click", () => sendMessage(b.dataset.starter));
chatEls.toInspector.addEventListener("click", () => {
  if (C.fed.length) {
    els.prompt.value = tok.decode(C.fed.slice(-model.cfg.block_size));
    renderPromptChips();
  }
  setMode("inspect");
});
bindOut(chatEls.temp, $("c-temp-out"), (v) => v.toFixed(2));
bindOut(chatEls.topk, $("c-topk-out"), (v) => (v === 0 ? "off" : v));
bindOut(chatEls.topp, $("c-topp-out"), (v) => (v >= 1 ? "off" : v.toFixed(2)));
bindOut(chatEls.rep, $("c-rep-out"), (v) => (v === 1 ? "off" : v.toFixed(2)));
bindOut(chatEls.len, $("c-len-out"), (v) => v);

// ---------------------------------------------------------------- views
function setMode(mode) {
  for (const t of document.querySelectorAll("[role=tab]")) t.setAttribute("aria-selected", t.dataset.mode === mode);
  $("chat-view").hidden = mode !== "chat";
  $("inspect-view").hidden = mode !== "inspect";
  if (mode === "chat") chatEls.input.focus();
}
for (const t of document.querySelectorAll("[role=tab]")) t.addEventListener("click", () => setMode(t.dataset.mode));

// ---------------------------------------------------------------- boot
if (matchMedia("(max-width: 1000px)").matches) $("chat-settings").open = false;   // phones: chat first
(async () => {
  const bar = $("load-bar");
  try {
    model = await GPT.load("web/", MODEL_PREFIX, (f) => { bar.style.width = (f * 100).toFixed(1) + "%"; });
    tok = model.tokenizer;
    const m = model.meta, c = model.cfg;
    $("load").hidden = true;
    if (m.title) { $("model-title").textContent = m.title; document.title = `mini-gpt ${m.title}`; }
    $("f-params").textContent = `${(model.numParams() / 1e6).toFixed(1)}M`;
    $("f-layers").textContent = `${c.n_layer} × ${c.n_head}`;
    $("f-ctx").textContent = `${c.block_size.toLocaleString()} tokens`;
    $("f-vocab").textContent = `${tok.vocab.length.toLocaleString()} tokens`;
    $("f-train").textContent = `${m.step.toLocaleString()} steps`;
    $("stage-dim").textContent = `Each token becomes a list of ${c.n_embd} numbers`;
    $("stage-layers").textContent = `Attention + MLP, ×${c.n_layer}`;
    els.stats.textContent = `${(model.numParams() / 1e6).toFixed(1)} million parameters in ${c.n_layer} layers with ${c.n_head} attention heads each, d_model ${c.n_embd}, a ${tok.vocab.length.toLocaleString()}-token vocabulary and a ${c.block_size.toLocaleString()}-token context window. Fine-tuned for chat for ${m.step.toLocaleString()} steps; validation perplexity ${Math.exp(m.val_loss).toFixed(1)} on assistant replies.`;
    if (m.chat) {
      endIds = new Set([m.chat.end, m.chat.user, m.chat.assistant].map((t) => tok.specialId(t)));
      chatEls.input.disabled = chatEls.send.disabled = false;
    } else {
      chatEls.welcome.querySelector("p").textContent = "This model was exported without chat markers, so only the token inspector is available.";
      setMode("inspect");
    }
    updateMeter();
    renderPromptChips();
    els.go.disabled = els.step.disabled = false;
  } catch (err) {
    $("load").hidden = true;
    els.stats.textContent = location.protocol === "file:"
      ? "The model files didn't load. Opening index.html straight from disk doesn't work: serve the folder instead (for example: python -m http.server) and open it from there."
      : `The v5 Chat weights (web/${MODEL_PREFIX}.json and .bin) didn't load. If they haven't been published yet, train and export them with the steps in colab_setup.md.`;
    chatEls.welcome.querySelector("p").textContent = "The model isn't available yet, so chat is switched off.";
    console.error(err);
  }
})();
