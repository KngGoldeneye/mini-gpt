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
