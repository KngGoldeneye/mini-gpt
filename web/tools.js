// Tools for the chat models, run in the page (no server):
//   calculate(text)      arithmetic in the message ("what is 12 * 7?") -> { expr, value }, or null
//   SearchIndex          BM25 search over the bundled Simple Wikipedia passages (search_index.json)
//   searchPrompt(q, hits) the user turn the model sees when search is on; the same template the
//                        search training data uses (prepare_search_sft.py), so keep them in step.

const STOP = new Set((
  "a an and are as at be by can do does for from how i in is it me of on or tell that the this " +
  "to was what when where which who why with you your about").split(" "));

export const tokenize = (s) => (s.toLowerCase().match(/[a-z0-9]+/g) || []).filter((w) => !STOP.has(w));

// Only digits, spaces, parentheses, the decimal point and + - * / ** survive, so the
// expression can't contain anything but arithmetic before it is evaluated.
export function calculate(text) {
  let s = text.trim().toLowerCase()
    .replace(/^(what('?s| is)|calculate|compute|evaluate|solve|how much is)\b/, "")
    .replace(/[?=]+\s*$/, "")
    .replace(/×/g, "*").replace(/÷/g, "/").replace(/\^/g, "**")
    .replace(/(\d),(?=\d{3}\b)/g, "$1")     // 1,000 -> 1000
    .trim();
  if (s.length === 0 || s.length > 80) return null;
  if (!/^[\d\s+\-*/().]+$/.test(s) || !/\d/.test(s) || !/[+\-*/]/.test(s.replace(/^-\s*/, ""))) return null;
  let value;
  try {
    value = Function(`"use strict"; return (${s});`)();
  } catch {
    return null;
  }
  if (typeof value !== "number" || !Number.isFinite(value)) return null;
  return { expr: s, value: Number.isInteger(value) ? value : +value.toPrecision(12) };
}

export class SearchIndex {
  constructor(docs) {
    this.docs = docs;                        // [{ t: title, x: passage }]
    this.N = docs.length;
    this.len = new Array(this.N);
    this.post = new Map();                   // term -> [[doc, term frequency], ...]
    docs.forEach((d, i) => {
      // the title and the first sentence (which usually says what the article is about) count twice
      const first = d.x.split(/(?<=[.!?])\s+/)[0];
      const toks = tokenize(`${d.t} ${d.t} ${first} ${first} ${d.x}`);
      this.len[i] = toks.length;
      const tf = new Map();
      for (const w of toks) tf.set(w, (tf.get(w) || 0) + 1);
      for (const [w, c] of tf) {
        if (!this.post.has(w)) this.post.set(w, []);
        this.post.get(w).push([i, c]);
      }
    });
    this.avg = this.len.reduce((a, b) => a + b, 0) / Math.max(1, this.N);
  }

  search(query, k = 3) {
    const k1 = 1.2, b = 0.75, scores = new Map();
    for (const w of new Set(tokenize(query))) {
      const plist = this.post.get(w);
      if (!plist) continue;
      const idf = Math.log(1 + (this.N - plist.length + 0.5) / (plist.length + 0.5));
      for (const [i, c] of plist) {
        const s = idf * c * (k1 + 1) / (c + k1 * (1 - b + b * this.len[i] / this.avg));
        scores.set(i, (scores.get(i) || 0) + s);
      }
    }
    return [...scores.entries()]
      .sort((p, q) => q[1] - p[1]).slice(0, k)
      .map(([i, s]) => ({ title: this.docs[i].t, text: this.docs[i].x, score: s }));
  }
}

// A .gz index is gzip-compressed on the server and decompressed here, in the browser.
export async function loadSearchIndex(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`search index: HTTP ${r.status}`);
  let text;
  if (url.endsWith(".gz")) {
    const plain = r.body.pipeThrough(new DecompressionStream("gzip"));
    text = await new Response(plain).text();
  } else {
    text = await r.text();
  }
  return new SearchIndex(JSON.parse(text).docs);
}

export const SEARCH_PREFIX = "Use these sources to answer.";

export function searchPrompt(question, hits) {
  const list = hits.map((h, i) => `[${i + 1}] ${h.title}: ${h.text}`).join("\n");
  return `${SEARCH_PREFIX}\n${list}\n\nQuestion: ${question}`;
}

// ---- More tools, all worked out by the page -------------------------------------------
// route(text) answers a message directly when one of these tools fits it, and returns
// { label, value, sentence } or null. Each tool is exact and deterministic, so
// tests/tools_test.mjs can check it without a model.

// Lower case, degree signs and the word "degrees" removed, spaces collapsed, trailing ?!. removed.
const norm = (s) => s.trim().toLowerCase().replace(/°/g, " ").replace(/\bdegrees?\b/g, " ")
  .replace(/\s+/g, " ").replace(/[?!.]+$/, "").trim();

// Every unit name the page knows: name -> [kind, factor to the base unit (metre, gram, litre)].
const UNITS = {};
function addUnits(kind, factor, names) { for (const n of names) UNITS[n] = [kind, factor]; }
addUnits("length", 1, ["m", "meter", "meters", "metre", "metres"]);
addUnits("length", 1000, ["km", "kilometer", "kilometers", "kilometre", "kilometres"]);
addUnits("length", 0.01, ["cm", "centimeter", "centimeters", "centimetre", "centimetres"]);
addUnits("length", 0.001, ["mm", "millimeter", "millimeters", "millimetre", "millimetres"]);
addUnits("length", 1609.344, ["mile", "miles", "mi"]);
addUnits("length", 0.9144, ["yard", "yards", "yd", "yds"]);
addUnits("length", 0.3048, ["foot", "feet", "ft"]);
addUnits("length", 0.0254, ["inch", "inches"]);          // "in" is not a unit: it is the word in "3 miles in km"
addUnits("mass", 1, ["g", "gram", "grams", "gramme", "grammes"]);
addUnits("mass", 1000, ["kg", "kgs", "kilo", "kilos", "kilogram", "kilograms", "kilogramme", "kilogrammes"]);
addUnits("mass", 0.001, ["mg", "milligram", "milligrams"]);
addUnits("mass", 453.59237, ["lb", "lbs", "pound", "pounds"]);
addUnits("mass", 28.349523125, ["oz", "ounce", "ounces"]);
addUnits("volume", 1, ["l", "liter", "liters", "litre", "litres"]);
addUnits("volume", 0.001, ["ml", "milliliter", "milliliters", "millilitre", "millilitres"]);
addUnits("volume", 0.2365882365, ["cup", "cups"]);
addUnits("volume", 0.473176473, ["pint", "pints"]);
addUnits("volume", 0.946352946, ["quart", "quarts"]);
addUnits("volume", 3.785411784, ["gal", "gallon", "gallons"]);
const TEMP = { c: "C", celsius: "C", centigrade: "C", f: "F", fahrenheit: "F", k: "K", kelvin: "K" };
const BASES = { binary: 2, bin: 2, octal: 8, oct: 8, decimal: 10, dec: 10, hex: 16, hexadecimal: 16 };
const DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz";

// "3 miles in km", "convert 2.5 kg to lb", "what is 100 f in c"
const CONVERT_RE = /^(?:convert\s+|what(?:'s| is)\s+)?(-?\d+(?:\.\d+)?)\s*([a-z]+)\s+(?:to|in|into)\s+([a-z]+)$/;
// "how many pounds is 10 kg", "how many litres are in 2 gallons"
const HOW_MANY_RE = /^how (?:many|much) ([a-z]+) (?:is|are)(?: in)? (-?\d+(?:\.\d+)?)\s*([a-z]+)$/;

function toCelsius(x, u) { return u === "C" ? x : u === "F" ? (x - 32) * 5 / 9 : x - 273.15; }
function fromCelsius(c, u) { return u === "C" ? c : u === "F" ? c * 9 / 5 + 32 : c + 273.15; }

// x in unit a -> unit b, or null if the units don't measure the same thing
function convertPair(x, a, b) {
  if (TEMP[a] && TEMP[b]) return fromCelsius(toCelsius(x, TEMP[a]), TEMP[b]);
  const ua = UNITS[a], ub = UNITS[b];
  if (!ua || !ub || ua[0] !== ub[0]) return null;
  return x * ua[1] / ub[1];
}

export function convertUnits(q) {
  const s = norm(q);
  let x, a, b, m;
  if ((m = CONVERT_RE.exec(s))) { x = Number(m[1]); a = m[2]; b = m[3]; }
  else if ((m = HOW_MANY_RE.exec(s))) { b = m[1]; x = Number(m[2]); a = m[3]; }
  else return null;
  const v = convertPair(x, a, b);
  return v === null ? null : unitResult(x, a, v, b);
}

function unitResult(x, a, v, b) {
  const value = String(+v.toPrecision(6));
  return { label: "unit converter", value, sentence: `${x} ${a} = ${value} ${b}` };
}

// "ff hex to decimal", "convert 255 from decimal to binary", "what is 10 in hex"
const BASE_RE = /^(?:convert\s+|what(?:'s| is)\s+)?([0-9a-z]{1,15})\s+(?:(?:from\s+)?([a-z]+)\s+)?(?:to|in|into)\s+([a-z]+)$/;

export function baseConvert(q) {
  const m = BASE_RE.exec(norm(q));
  if (!m) return null;
  const from = BASES[m[2] || "decimal"], to = BASES[m[3]];
  if (!from || !to) return null;
  const digits = m[1], allowed = DIGITS.slice(0, from);
  if (![...digits].every((c) => allowed.includes(c))) return null;
  const n = parseInt(digits, from);
  if (!Number.isSafeInteger(n)) return null;
  const value = n.toString(to);
  return { label: "base converter", value, sentence: `${digits} (base ${from}) = ${value} (base ${to})` };
}

// Clock and calendar questions, matched as whole phrases.
const TIME_Q = new Set(["what time is it", "what time is it now", "what's the time", "what's the time now",
  "what is the time", "what is the time now", "what's the current time", "what is the current time",
  "current time", "tell me the time", "what time is it right now"]);
const DATE_Q = new Set(["what's the date", "what is the date", "what's the date today", "what is the date today",
  "what's today's date", "what is today's date", "what date is it", "what day is it", "what day is today",
  "what is today", "today's date", "current date", "tell me the date"]);

export function clockTool(text, now = new Date()) {
  const q = norm(text);
  if (TIME_Q.has(q)) {
    const value = `${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}`;
    return { label: "clock", value, sentence: `It is ${value}.` };
  }
  if (DATE_Q.has(q)) {
    const value = now.toLocaleDateString("en-US", { weekday: "long", year: "numeric", month: "long", day: "numeric" });
    return { label: "calendar", value, sentence: `Today is ${value}.` };
  }
  return null;
}

// Every tool in the order the page tries them. The calculator goes first, as it always did.
export function route(text, now = new Date()) {
  const calc = calculate(text);
  if (calc) {
    const value = String(calc.value);
    return { label: "calculator", value, sentence: `${calc.expr} = ${value}` };
  }
  return clockTool(text, now) || baseConvert(text) || convertUnits(text);
}

// ---- Tool calls written by the model -------------------------------------------------
// A model trained with tools writes  [[tool: 12 * 7]]  and stops. The page runs the query
// through route(), then feeds  [[result: 84]]  back into the context and the model goes on.
// Queries are plain text, so they reach route() unchanged and cannot run code.

const CALL_RE = /\[\[tool:\s*([^\[\]\n]{1,80}?)\s*\]\]/;

export function parseToolCall(text) {
  const m = CALL_RE.exec(text);
  return m ? { query: m[1], end: m.index + m[0].length } : null;
}

export const resultTag = (value) => `[[result: ${value}]]`;

// The value the model sees for a call: the tool's value, or "none" if no tool fits.
export function runToolCall(query, now = new Date()) {
  const r = route(query, now);
  return r ? r.value : "none";
}

// The next complete call in `text` at or after offset `from`, with the value the page works out:
// { query, value, end } (end is an offset into `text`), or null.
export function nextToolCall(text, from = 0, now = new Date()) {
  const call = parseToolCall(text.slice(from));
  if (!call) return null;
  return { query: call.query, value: runToolCall(call.query, now), end: from + call.end };
}

// ---- Live Wikipedia ----------------------------------------------------------------------
// The same search as the bundled copy, but on the live English Wikipedia: the best matches for
// the question, with the opening of each article as its passage. Needs internet access; the
// caller falls back to the bundled copy when this throws.
const WIKI_API = "https://en.wikipedia.org/w/api.php";

// The first sentences of `s`, up to about `max` characters, ending at a sentence boundary.
function openingSentences(s, max) {
  const flat = s.replace(/\s+/g, " ").trim();
  if (flat.length <= max) return flat;
  const cut = flat.slice(0, max);
  const end = Math.max(cut.lastIndexOf(". "), cut.lastIndexOf("! "), cut.lastIndexOf("? "));
  return end > 0 ? cut.slice(0, end + 1) : cut;
}

export async function liveWikipediaHits(question, k = 3, fetchFn = fetch) {
  const get = async (params) => {
    const r = await fetchFn(`${WIKI_API}?${new URLSearchParams({ format: "json", origin: "*", ...params })}`);
    if (!r.ok) throw new Error(`Wikipedia: HTTP ${r.status}`);
    return r.json();
  };
  const found = await get({ action: "query", list: "search", srsearch: question, srlimit: String(k) });
  const titles = (found.query?.search || []).map((x) => x.title);
  if (titles.length === 0) return [];
  const pages = await get({ action: "query", prop: "extracts", exintro: "1", explaintext: "1",
    exchars: "900", titles: titles.join("|") });
  const byTitle = new Map(Object.values(pages.query?.pages || {}).map((p) => [p.title, p.extract || ""]));
  return titles
    .map((t) => ({ title: t, text: openingSentences(byTitle.get(t) || "", 600) }))
    .filter((h) => h.text);
}
