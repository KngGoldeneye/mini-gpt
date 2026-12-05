// Checks the page's tools (web/tools.js) without a browser or a model:
//   node tests/tools_test.mjs
// Exits with status 1 if any check fails.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { route, convertUnits, baseConvert, clockTool, parseToolCall, runToolCall, nextToolCall, resultTag,
  liveWikipediaHits }
  from "../web/tools.js";

let failed = 0, passed = 0;
function check(name, got, want) {
  const ok = JSON.stringify(got) === JSON.stringify(want);
  if (ok) passed++;
  else { failed++; console.log(`FAIL ${name}\n  got:  ${JSON.stringify(got)}\n  want: ${JSON.stringify(want)}`); }
}

// route(): the calculator keeps its old behaviour
check("calc sentence", route("what is 12 * 7?")?.sentence, "12 * 7 = 84");
check("calc value", route("1,000 + 24")?.value, "1024");
check("calc not a sum", route("tell me a joke"), null);

// units: short names, full names, plurals, degrees
check("miles to km", convertUnits("3 miles in km")?.value, "4.82803");
check("full names", convertUnits("3 miles to kilometres")?.value, "4.82803");
check("convert prefix", convertUnits("convert 2.5 kg to lb")?.value, "5.51156");
check("kilograms to pounds", convertUnits("convert 10 kilograms to pounds")?.value, "22.0462");
check("how many form", convertUnits("How many pounds is 10 kg?")?.value, "22.0462");
check("how many are in", convertUnits("How many litres are in 2 gallons?")?.value, "7.57082");
check("degrees fahrenheit", convertUnits("What is 100 degrees Fahrenheit in Celsius?")?.value, "37.7778");
check("degree sign", convertUnits("100°f to c")?.value, "37.7778");
check("fahrenheit freezing", convertUnits("0 c to f")?.value, "32");
check("celsius to fahrenheit words", convertUnits("0 celsius to fahrenheit")?.value, "32");
check("kelvin", convertUnits("0 c to k")?.value, "273.15");
check("cross-kind is null", convertUnits("3 miles to kg"), null);
check("unknown unit is null", convertUnits("3 bananas to kg"), null);
check("unit sentence", convertUnits("3 miles in km")?.sentence, "3 miles = 4.82803 km");

// bases
check("hex to decimal", baseConvert("ff hex to decimal")?.value, "255");
check("convert from", baseConvert("convert 255 from decimal to binary")?.value, "11111111");
check("default from decimal", baseConvert("what is 255 in hex")?.value, "ff");
check("to decimal word", baseConvert("255 in decimal")?.value, "255");
check("bad digit", baseConvert("102 binary to decimal"), null);
check("word is not a base", baseConvert("cafe to hex"), null);
check("unknown target", baseConvert("12 to kg"), null);

// clock and calendar (fixed time, so the tests are stable)
const now = new Date(2026, 11, 4, 14, 5);
check("time", clockTool("What time is it?", now)?.value, "14:05");
check("time now", clockTool("what time is it now", now)?.value, "14:05");
check("date", clockTool("what's the date", now)?.value, "Friday, December 4, 2026");
check("date not time", clockTool("what day is it", now)?.label, "calendar");
check("unrelated", clockTool("what time did the war end", now), null);
check("route clock", route("what time is it", now)?.label, "clock");

// the model's tool-call protocol
check("parse", parseToolCall("Let me work it out. [[tool: 12 * 7]]\nthen")?.query, "12 * 7");
check("parse end", parseToolCall("[[tool: 12 * 7]]").end, 16);
check("no call", parseToolCall("The answer is 84."), null);
check("open call not parsed", parseToolCall("[[tool: 12 * 7"), null);
check("result tag", resultTag("84"), "[[result: 84]]");
check("run calc", runToolCall("12 * 7"), "84");
check("run units", runToolCall("3 miles in km"), "4.82803");
check("run no tool", runToolCall("who wrote hamlet"), "none");
check("run never evaluates code", runToolCall("alert(1)"), "none");

// the page loop: finds each call once, from where it last looked
const reply = "Let me check. [[tool: 12 + 7]]\n[[result: 19]]\nYou have 19.";
const first = nextToolCall(reply, 0);
check("next call query", first?.query, "12 + 7");
check("next call value", first?.value, "19");
check("next call not repeated", nextToolCall(reply, first.end + 1), null);
check("next call none", nextToolCall("no call here", 0), null);
check("next call unknown tool", nextToolCall("[[tool: who is hamlet]]", 0)?.value, "none");

// live Wikipedia: takes the best matches and their openings, and reports HTTP errors
const fakeWiki = (routes) => async (url) => {
  const u = new URL(url);
  const body = routes(u.searchParams);
  if (body === null) return { ok: false, status: 503, json: async () => ({}) };
  return { ok: true, status: 200, json: async () => body };
};
const hits = await liveWikipediaHits("capital of australia", 2, fakeWiki((q) => q.get("list")
  ? { query: { search: [{ title: "Canberra" }, { title: "Australia" }] } }
  : { query: { pages: {
      1: { title: "Canberra", extract: "Canberra is the capital city of Australia. It is in the ACT. More detail follows here." },
      2: { title: "Australia", extract: "" } } } }));
check("live hits keep ranked titles", hits.map((h) => h.title), ["Canberra"]);
check("live hit opening", hits[0].text, "Canberra is the capital city of Australia. It is in the ACT. More detail follows here.");
check("live no matches", await liveWikipediaHits("zzqx", 2, fakeWiki(() => ({ query: { search: [] } }))), []);
let threw = false;
try { await liveWikipediaHits("x", 2, fakeWiki(() => null)); } catch (e) { threw = /HTTP 503/.test(e.message); }
check("live error is thrown", threw, true);

// every accepted call in tool_eval.json must give the item's expected value
const evalItems = JSON.parse(readFileSync(fileURLToPath(new URL("./tool_eval.json", import.meta.url)), "utf8")).items;
for (const item of evalItems.filter((i) => i.kind === "tool")) {
  for (const q of item.expect_query) check(`eval call ${q}`, runToolCall(q), item.expect_value);
}

console.log(`${passed} passed, ${failed} failed`);
process.exit(failed ? 1 : 0);
