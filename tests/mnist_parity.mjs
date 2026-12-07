// Check the browser MNIST engine (web/mnist/engine.js) against PyTorch.
//
//   python -m mnist.export_web        # writes web/mnist/*.json, *.bin and ref.json
//   node tests/mnist_parity.mjs
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import { fromBuffer, unetForward, ddimSample, classifierProbs } from "../web/mnist/engine.js";

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const dir = path.join(root, "web", "mnist");
const readBin = (name) => { const b = fs.readFileSync(path.join(dir, name)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
const load = (base) => fromBuffer(JSON.parse(fs.readFileSync(path.join(dir, base + ".json"))), readBin(base + ".bin"));
const ref = JSON.parse(fs.readFileSync(path.join(dir, "ref.json")));
const maxDiff = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };
const TOL = 1e-3;
let ok = true;
const check = (label, d) => { const pass = d < TOL; ok &&= pass; console.log(`${pass ? "ok  " : "FAIL"} ${label}: max abs diff ${d.toExponential(2)}`); };

const U = load("diffusion");
const x = Float32Array.from(ref.unet_x);
const xs = x.subarray(0, 784);
const xs2 = x.subarray(784, 1568);
let t0 = performance.now();
const e0 = unetForward(U, xs, 28, ref.unet_t, ref.unet_y[0]);
const single = performance.now() - t0;
check("U-Net eps, label 3 (conditional)", maxDiff(e0, ref.unet_eps_cond.slice(0, 784)));
const e1 = unetForward(U, xs2, 28, ref.unet_t, ref.unet_y[1]);
check("U-Net eps, label 7 (conditional)", maxDiff(e1, ref.unet_eps_cond.slice(784)));
const en = unetForward(U, xs, 28, ref.unet_t, U.meta.model_cfg.num_classes);
check("U-Net eps, null label", maxDiff(en, ref.unet_eps_null.slice(0, 784)));
console.log(`one U-Net forward: ${single.toFixed(0)} ms`);

const sampled = [0, 1].map((n) => ddimSample(U, Float32Array.from(ref.sample_x).subarray(n * 784, (n + 1) * 784), ref.sample_labels[n], ref.sample_guidance, 50));
const samples = new Float32Array(1568);
sampled.forEach((a, n) => samples.set(a, n * 784));
check("full 50-step DDIM sample, 2 images", maxDiff(samples, Float32Array.from(ref.sample_out)));

const C = load("classifier");
const imgs = Float32Array.from(ref.clf_x);
let worst = 0;
for (let i = 0; i < 4; i++) {
  const p = classifierProbs(C, imgs.subarray(i * 784, (i + 1) * 784));
  worst = Math.max(worst, maxDiff(p, ref.clf_probs.slice(i * 10, (i + 1) * 10)));
}
check("classifier probabilities, 4 images", worst);

console.log(ok ? "all checks passed" : "FAILED");
process.exit(ok ? 0 : 1);
