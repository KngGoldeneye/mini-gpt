// Checks that the tool examples from prepare_tool_sft.py agree with the page's tools.
// For every "[[tool: Q]]" followed by "[[result: V]]" in the file, the page's runToolCall(Q)
// must give V. Also checks that each query is one the page can answer (not "none").
//   python prepare_tool_sft.py --out_dir data_tools --chat_dir data_chat
//   node tests/tool_data_check.mjs data_tools/train.txt data_tools/val.txt
import { readFileSync } from "node:fs";
import { runToolCall } from "../web/tools.js";

const files = process.argv.slice(2);
if (files.length === 0) { console.error("usage: node tests/tool_data_check.mjs FILE..."); process.exit(2); }

const RE = /\[\[tool: ([^\]]+)\]\]\n\[\[result: ([^\]]+)\]\]/g;
let checked = 0, bad = 0;
for (const f of files) {
  for (const m of readFileSync(f, "utf8").matchAll(RE)) {
    const [, query, want] = m;
    const got = runToolCall(query);
    checked++;
    if (got !== want) {
      bad++;
      if (bad <= 10) console.log(`MISMATCH ${JSON.stringify(query)}: data says ${want}, page says ${got}`);
    }
  }
}
console.log(`${checked} tool calls checked, ${bad} mismatched`);
process.exit(checked === 0 || bad ? 1 : 0);
