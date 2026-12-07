// Runs the diffusion sampler and the classifier off the main thread, so the page stays responsive.
import { loadWeights, ddimSample, classifierProbs } from "./engine.js";

// Seeded random numbers (mulberry32) with Box-Muller for normal noise.
function rng(seed) {
  let a = seed >>> 0;
  const uniform = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return () => {
    const u = Math.max(uniform(), 1e-12), v = uniform();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
}

const ready = (async () => {
  const [U, C] = await Promise.all([loadWeights("./diffusion"), loadWeights("./classifier")]);
  return { U, C };
})();

self.onmessage = async (e) => {
  const { label, steps, guidance, seed } = e.data;
  try {
    const { U, C } = await ready;
    const t0 = performance.now();
    const normal = rng(seed);
    const noise = new Float32Array(784).map(() => normal());
    const out = ddimSample(U, noise, [label], guidance, steps, (_, i) => {
      self.postMessage({ type: "progress", done: i + 1, total: steps });
    });
    const img01 = out.map((v) => (v + 1) / 2);
    const probs = classifierProbs(C, img01);
    const pixels = new Uint8ClampedArray(784);
    for (let i = 0; i < 784; i++) pixels[i] = Math.round(img01[i] * 255);
    self.postMessage({ type: "result", label, pixels, probs, ms: performance.now() - t0 }, [pixels.buffer]);
  } catch (err) {
    self.postMessage({ type: "error", message: String(err && err.message || err) });
  }
};

ready.then(() => self.postMessage({ type: "ready" }), (err) => self.postMessage({ type: "error", message: String(err) }));
