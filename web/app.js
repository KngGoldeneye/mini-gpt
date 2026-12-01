import { GPT, sample } from "./gpt.js";

const $ = (id) => document.getElementById(id);
const els = {
  stats: $("stats"), prompt: $("prompt"), chips: $("prompt-chips"), tokSummary: $("tok-summary"),
  temp: $("temp"), topk: $("topk"), len: $("len"), tempOut: $("temp-out"), topkOut: $("topk-out"), lenOut: $("len-out"),
  go: $("go"), step: $("step"), stop: $("stop"), status: $("status"),
  stream: $("stream"), bounds: $("bounds"), pipeline: $("pipeline"),
  inspIntro: $("insp-intro"), inspGrid: $("insp-grid"), choiceExplain: $("choice-explain"),
  bars: $("bars"), heads: $("heads"), attnCtx: $("attn-ctx"),
};
const TOP_N = 12;          // rows shown in the probability chart
const DELAY = { slow: 650, normal: 70, fast: 0 };

let model, tok;
const S = {
  ids: [],          // every token in the context, prompt first
  promptLen: 0,
  records: [],      // records[j] explains how token j was chosen (j >= 1)
  pending: null,    // model output after the last token: {logits, attention}
  primedFor: null,  // prompt text the context was built from
  running: false,
  stopReq: false,
  selected: -1,
  head: "avg",      // selected attention view: "avg" or "layer,head"
};

// ---------------------------------------------------------------- helpers
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const frame = () => new Promise((r) => requestAnimationFrame(() => r()));
const speed = () => document.querySelector("input[name=speed]:checked").value;
const settings = () => ({ temperature: +els.temp.value, topK: +els.topk.value, maxNew: +els.len.value });
const pct = (p) => (p >= 0.995 ? "100%" : p >= 0.001 ? (p * 100).toFixed(1) + "%" : "<0.1%");

// Show whitespace inside small labels so " return" and "\n    " are readable.
function visible(text, el) {
  el.textContent = "";
  const parts = text.split(/(\n| )/);
  for (const part of parts) {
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

els.stream.addEventListener("click", (e) => {
  const t = e.target.closest(".t");
  if (t) select(+t.dataset.j);
});
els.stream.addEventListener("keydown", (e) => {
  if (!S.ids.length) return;
  if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
    e.preventDefault();
    const j = Math.min(S.ids.length - 1, Math.max(1, (S.selected < 0 ? S.ids.length : S.selected) + (e.key === "ArrowLeft" ? -1 : 1)));
    select(j);
  }
});
els.bounds.addEventListener("change", () => els.stream.classList.toggle("bounds", els.bounds.checked));
els.stream.classList.toggle("bounds", els.bounds.checked);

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
  const name = (id) => JSON.stringify(tok.vocab[id]);
  const rank = r.rank + 1;
  const explain = els.choiceExplain;
  if (r.typed) {
    explain.innerHTML = `The model read the ${r.j} tokens before this one and gave a probability to all ${tok.vocab.length.toLocaleString()} tokens it knows. You typed <strong></strong>, which it ranked <strong>#${rank}</strong> at ${pct(r.rawP)}.`;
    explain.querySelector("strong").textContent = name(r.chosen);
  } else {
    explain.innerHTML = `The model read the ${r.j} tokens before this one and gave a probability to all ${tok.vocab.length.toLocaleString()} tokens it knows. It then picked <strong></strong>, ranked <strong>#${rank}</strong>, at random using the blue odds (temperature ${r.temperature}, top-k ${r.topK || "off"}).`;
    explain.querySelector("strong").textContent = name(r.chosen);
  }
  els.bars.textContent = "";
  const rows = r.top.slice();
  if (!rows.some((x) => x.id === r.chosen)) rows.push({ id: r.chosen, raw: r.rawP, fin: r.finP, rank: r.rank, extra: true });
  const max = Math.max(...rows.map((x) => Math.max(x.raw, x.fin)), 1e-9);
  rows.forEach((x, i) => {
    if (!r.typed && r.topK && r.topK < TOP_N && i === r.topK) {
      const c = document.createElement("div");
      c.className = "cutoff";
      c.textContent = `Top-k cut-off: tokens below this line can't be picked`;
      els.bars.append(c);
    }
    if (x.extra) {
      const gap = document.createElement("div");
      gap.className = "cutoff";
      gap.style.borderColor = "var(--rule)"; gap.style.color = "var(--slate)";
      gap.textContent = `… rank #${x.rank + 1}`;
      els.bars.append(gap);
    }
    const row = document.createElement("div");
    row.className = "bar" + (x.id === r.chosen ? " chosen" : "");
    const lab = visible(tok.vocab[x.id], document.createElement("span"));
    lab.className = "lab";
    const track = document.createElement("span");
    track.className = "track";
    const raw = document.createElement("span"); raw.className = "raw"; raw.style.width = (x.raw / max) * 100 + "%";
    track.append(raw);
    if (!r.typed) { const fin = document.createElement("span"); fin.className = "fin"; fin.style.width = (x.fin / max) * 100 + "%"; track.append(fin); }
    const num = document.createElement("span");
    num.className = "num";
    num.textContent = pct(r.typed ? x.raw : x.fin);
    num.title = `raw ${pct(x.raw)}, after temperature/top-k ${pct(x.fin)}`;
    row.append(lab, track, num);
    els.bars.append(row);
  });
}

function weightsFor(r) {
  if (S.head === "avg") {
    const L = r.attention.length, H = r.attention[0].length, n = r.attention[0][0].length;
    const out = new Float32Array(n);
    for (const layer of r.attention) for (const h of layer) for (let t = 0; t < n; t++) out[t] += h[t] / (L * H);
    return out;
  }
  const [l, h] = S.head.split(",").map(Number);
  return r.attention[l][h];
}

function renderHeads(r) {
  els.heads.textContent = "";
  const L = r.attention.length, H = r.attention[0].length;
  const corner = document.createElement("span");
  els.heads.append(corner);
  for (let h = 0; h < H; h++) {
    const c = document.createElement("span"); c.className = "rowlab"; c.textContent = `head ${h + 1}`;
    els.heads.append(c);
  }
  for (let l = 0; l < L; l++) {
    const lab = document.createElement("span"); lab.className = "rowlab"; lab.textContent = `layer ${l + 1}`;
    els.heads.append(lab);
    for (let h = 0; h < H; h++) {
      const w = r.attention[l][h];
      let best = 0;
      for (let t = 1; t < w.length; t++) if (w[t] > w[best]) best = t;
      const b = document.createElement("button");
      b.type = "button";
      b.setAttribute("aria-pressed", S.head === `${l},${h}`);
      b.title = `Layer ${l + 1}, head ${h + 1}: looked hardest at token ${best + 1} (${pct(w[best])})`;
      const strong = document.createElement("b"); strong.textContent = pct(w[best]);
      b.append(strong, visible(tok.vocab[S.ids[best]], document.createElement("span")));
      b.addEventListener("click", () => { S.head = `${l},${h}`; renderHeads(r); renderAttention(r); });
      els.heads.append(b);
    }
  }
  const avg = document.createElement("button");
  avg.type = "button"; avg.className = "avg";
  avg.setAttribute("aria-pressed", S.head === "avg");
  avg.textContent = "Average of all 16 heads";
  avg.addEventListener("click", () => { S.head = "avg"; renderHeads(r); renderAttention(r); });
  els.heads.append(avg);
}

function renderAttention(r) {
  const w = weightsFor(r);
  let max = 0;
  for (const v of w) max = Math.max(max, v);
  els.attnCtx.textContent = "";
  for (let t = 0; t < w.length; t++) {
    const s = document.createElement("span");
    s.className = "a" + (t === w.length - 1 ? " q" : "");
    s.textContent = tok.vocab[S.ids[t]];
    const a = Math.sqrt(w[t] / max);         // sqrt so faint attention is still visible
    s.style.background = `color-mix(in srgb, var(--cobalt) ${Math.round(a * 85)}%, transparent)`;
    if (a > 0.6) s.style.color = "var(--sheet)";
    s.title = `${pct(w[t])} of attention`;
    els.attnCtx.append(s);
  }
  const note = document.createElement("div");
  note.className = "hint";
  note.style.cssText = "font-family: var(--sans); margin-top: 8px; white-space: normal;";
  note.textContent = "The outlined token is the newest position, the one doing the looking. Hover any token for its exact share.";
  els.attnCtx.append(note);
}

// ---------------------------------------------------------------- generation
function recordFor(j, logits, attention, chosen, typed, cfg) {
  const s = sample(logits, typed ? { temperature: 1, topK: 0 } : cfg);
  const top = s.order.slice(0, TOP_N).map((id, k) => ({ id, raw: s.raw[id], fin: s.final[id], rank: k }));
  if (!typed) chosen = s.id;
  return {
    j, chosen, typed, attention,
    top, rank: s.order.indexOf(chosen), rawP: s.raw[chosen], finP: s.final[chosen],
    temperature: cfg.temperature, topK: cfg.topK,
  };
}

async function prime() {
  const text = els.prompt.value;
  const ids = tok.encode(text);
  if (!ids.length) { status("Type a prompt first."); return false; }
  if (ids.length >= model.cfg.block_size) { status(`That prompt is ${ids.length} tokens. This model can only see ${model.cfg.block_size - 1}, so shorten it.`); return false; }
  model.reset();
  Object.assign(S, { ids: [], records: [], checkFrom: 0, promptLen: ids.length, pending: null, primedFor: text, selected: -1 });
  els.inspGrid.hidden = true;
  els.inspIntro.textContent = "Click a token in the output to see how it was chosen.";
  setStage(1);
  status(`Reading your prompt: ${ids.length} tokens.`);
  await sleep(speed() === "slow" ? 500 : 0);
  setStage(3);
  for (let i = 0; i < ids.length; i++) {
    if (i > 0) S.records[i] = recordFor(i, S.pending.logits, S.pending.attention, ids[i], true, settings());
    S.ids.push(ids[i]);
    addTokenSpan(i, false);
    S.pending = model.step(ids[i]);
  }
  return true;
}

async function animateStages() {
  if (speed() !== "slow") { setStage(5); return; }
  for (const n of [2, 3, 4, 5]) { setStage(n); await sleep(DELAY.slow / 5); }
}

async function generateOne(cfg) {
  if (model.pos >= model.cfg.block_size) {
    status(`The context window is full (${model.cfg.block_size} tokens). The model can't see any more, so it stops here.`);
    return false;
  }
  await animateStages();
  const j = S.ids.length;
  const rec = recordFor(j, S.pending.logits, S.pending.attention, null, false, cfg);
  S.records[j] = rec;
  S.ids.push(rec.chosen);
  addTokenSpan(j, true);
  if (speed() === "slow") setStage(6);
  select(j);
  S.pending = model.pos < model.cfg.block_size ? model.step(rec.chosen) : null;
  if (!S.pending) model.pos = model.cfg.block_size;
  // Documents in the training data are separated by two blank lines.
  const written = tok.decode(S.ids.slice(Math.max(S.promptLen, S.checkFrom || 0)));
  if (/\n\n\n/.test(written)) {
    status(`The model wrote two blank lines, which is how documents ended in its training data, so it stopped after ${S.ids.length - S.promptLen} tokens. Press Generate to make it carry on anyway.`);
    S.docEnded = true;
    return false;
  }
  return true;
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
    if (S.primedFor !== els.prompt.value || !S.pending) {
      if (!(await prime())) return;
    }
    if (resumed) S.checkFrom = S.ids.length;
    const cfg = settings();
    const n = count ?? cfg.maxNew;
    let made = 0;
    for (; made < n && !S.stopReq; made++) {
      if (!(await generateOne(cfg))) break;
      status(`Wrote ${S.ids.length - S.promptLen} tokens. Context: ${S.ids.length} of ${model.cfg.block_size}.`);
      const d = DELAY[speed()];
      if (d) await sleep(d); else await frame();
    }
    if (S.stopReq && !S.docEnded) status(`Stopped after ${S.ids.length - S.promptLen} tokens. Press Generate or Next token to continue.`);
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
bindOut(els.len, els.lenOut, (v) => v);

// ---------------------------------------------------------------- boot
(async () => {
  try {
    model = await GPT.load("web/");
    tok = model.tokenizer;
    const m = model.meta, c = model.cfg;
    els.stats.textContent = `${(model.numParams() / 1e6).toFixed(1)} million parameters in ${c.n_layer} layers with ${c.n_head} attention heads each, a ${tok.vocab.length.toLocaleString()}-token vocabulary and a ${c.block_size}-token context window. Trained for ${m.step.toLocaleString()} steps.`;
    renderPromptChips();
    els.go.disabled = els.step.disabled = false;
  } catch (err) {
    els.stats.textContent = "The model files didn't load. If you opened index.html straight from disk, serve the folder instead (for example: python -m http.server) and open it from there.";
    console.error(err);
  }
})();
