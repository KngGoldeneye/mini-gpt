// Page-side sampler: runs the DDIM loop on the main thread and sends each U-Net pass to one of
// two workers (worker.js). The math is the same as ddimSample in engine.js; the tests check it.
import { schedule, ddimStep } from "./engine.js";

// Seeded random numbers (mulberry32) with Box-Muller for normal noise.
function normalSource(seed) {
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

export class Sampler {
  constructor(workerUrl = "./worker.js") {
    this.workers = [0, 1].map(() => new Worker(new URL(workerUrl, import.meta.url), { type: "module" }));
    this.pending = new Map();
    this.nextId = 1;
    this.meta = null;
    // listen for readiness from the start, so a worker that loads fast cannot be missed
    this.ready = Promise.all(this.workers.map((w) => new Promise((resolve, reject) => {
      w.addEventListener("message", function onInit(e) {
        if (e.data.type === "ready") { w.removeEventListener("message", onInit); resolve(); }
        else if (e.data.type === "error") { w.removeEventListener("message", onInit); reject(new Error(e.data.message)); }
      });
    })));
    this.workers.forEach((w) => (w.onmessage = (e) => this.onMessage(e.data)));
  }

  onMessage(m) {
    if (m.type === "ready") return;
    const p = this.pending.get(m.id);
    if (!p) return;
    this.pending.delete(m.id);
    if (m.type === "error") p.reject(new Error(m.message));
    else p.resolve(m);
  }

  call(worker, msg, transfer = []) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      worker.postMessage({ ...msg, id }, transfer);
    });
  }

  async init() {
    this.meta = await fetch("./diffusion.json").then((r) => r.json());
    this.M = { meta: this.meta };  // the shape engine.js expects
    await this.ready;
  }

  // Draws one digit. onStep(done, total) is called after each DDIM step.
  async generate(label, steps, guidance, seed, onStep) {
    const cfg = this.meta.model_cfg, size = cfg.in_ch * cfg.img_size * cfg.img_size;
    const ts = schedule(this.M, steps);
    const normal = normalSource(seed);
    let x = Float32Array.from({ length: size }, () => normal());
    const t0 = performance.now();
    for (let i = 0; i < steps; i++) {
      const [c, u] = await Promise.all([
        this.call(this.workers[0], { type: "eps", x: x.slice(), t: ts[i], label }),
        guidance !== 1.0
          ? this.call(this.workers[1], { type: "eps", x: x.slice(), t: ts[i], label: cfg.num_classes })
          : Promise.resolve(null),
      ]);
      x = ddimStep(this.M, x, c.eps, u ? u.eps : null, guidance, ts, i);
      if (onStep) onStep(i + 1, steps);
    }
    const img01 = Float32Array.from(x, (v) => (Math.min(1, Math.max(-1, v)) + 1) / 2);
    const { probs } = await this.call(this.workers[0], { type: "classify", img: img01.slice() });
    const pixels = Uint8ClampedArray.from(img01, (v) => Math.round(v * 255));
    return { pixels, probs, ms: performance.now() - t0 };
  }
}
