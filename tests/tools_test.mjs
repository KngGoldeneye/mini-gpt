// Checks the page's tools (web/tools.js) without a browser or a model:
//   node tests/tools_test.mjs
// Exits with status 1 if any check fails.
import { route, convertUnits, baseConvert, clockTool, parseToolCall, runToolCall, resultTag, calculate }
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

// units
check("miles to km", convertUnits("3 miles in km")?.value, "4.82803");
check("convert prefix", convertUnits("convert 2.5 kg to lb")?.value, "5.51156");
check("what is form", convertUnits("what's 100 f in c")?.value, "37.7778");
check("fahrenheit freezing", convertUnits("0 c to f")?.value, "32");
check("kelvin", convertUnits("0 c to k")?.value, "273.15");
check("cross-kind is null", convertUnits("3 miles to kg"), null);
check("unknown unit is null", convertUnits("3 bananas to kg"), null);
check("unit sentence", convertUnits("3 miles in km")?.sentence, "3 miles = 4.82803 km");

// bases
check("hex to decimal", baseConvert("ff hex to decimal")?.value, "255");
check("convert from", baseConvert("convert 255 from decimal to binary")?.value, "11111111");
check("default from decimal", baseConvert("what is 255 in hex")?.value, "ff");
check("bad digit", baseConvert("102 binary to decimal"), null);
check("word is not a base", baseConvert("cafe to hex"), null);
check("unknown target", baseConvert("12 to kg"), null);

// clock and calendar (fixed time, so the tests are stable)
const now = new Date(2026, 11, 4, 14, 5);
check("time", clockTool("What time is it?", now)?.value, "14:05");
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

console.log(`${passed} passed, ${failed} failed`);
process.exit(failed ? 1 : 0);
