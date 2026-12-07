// One of two workers that run the U-Net. For each DDIM step, the page sends one worker the
// conditional pass and the other the unconditional pass, so a step takes about half as long.
// The classifier runs here too, on request.
import { loadWeights, unetForward, classifierProbs } from "./engine.js";

const ready = Promise.all([loadWeights("./diffusion"), loadWeights("./classifier")]);
ready.then(() => self.postMessage({ type: "ready" }), (err) => self.postMessage({ type: "error", message: String(err) }));

self.onmessage = async (e) => {
  const m = e.data;
  try {
    const [U, C] = await ready;
    if (m.type === "eps") {
      const eps = unetForward(U, m.x, U.meta.model_cfg.img_size, m.t, m.label);
      self.postMessage({ type: "eps", id: m.id, eps }, [eps.buffer]);
    } else if (m.type === "classify") {
      self.postMessage({ type: "probs", id: m.id, probs: classifierProbs(C, m.img) });
    }
  } catch (err) {
    self.postMessage({ type: "error", id: m.id, message: String(err && err.message || err) });
  }
};
