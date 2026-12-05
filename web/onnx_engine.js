// SmolLM2-360M-Instruct on the GPU, through ONNX Runtime Web (via Transformers.js).
//
// This file is loaded only when someone picks that model (app.js imports it lazily), so the other
// models never download it. It needs WebGPU: there is no slow CPU path here, because the CPU
// speed measured on the test machine was about 1.4 tokens a second, too slow for chat.
//
// The weights come from Hugging Face. Browser caching of those files is switched off, so
// nothing from this model is kept on the visitor's device between visits.
// The import map in index.html maps the bare module names the library uses to pinned CDN files.

const LIB_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.web.js";
const MODEL_ID = "onnx-community/SmolLM2-360M-Instruct-ONNX";
const WEIGHTS = "q4";                 // 4-bit weights with 32-bit math: q4f16 gave invalid output on one tested GPU
const MIN_DISTINCT = 3;               // a reply whose first tokens are all one or two ids is treated as broken

export class NeedsWebGPU extends Error {}
export class ReplyStopped extends Error {}

let lib = null, generator = null, loading = null;

export function webGPUPresent() {
  return !!navigator.gpu;
}

// Loads the library and the model once. onProgress(text) gets short status lines.
export async function loadSmolLM2(onProgress = () => {}) {
  if (generator) return generator;
  if (loading) return loading;
  loading = (async () => {
    if (!navigator.gpu) throw new NeedsWebGPU("This model needs WebGPU, which this browser doesn't have.");
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new NeedsWebGPU("This browser found no usable GPU for WebGPU.");
    lib ||= await import(LIB_URL);
    lib.env.useBrowserCache = false;   // do not keep model files in browser storage
    lib.env.allowLocalModels = false;
    let last = -10;
    generator = await lib.pipeline("text-generation", MODEL_ID, {
      device: "webgpu",
      dtype: WEIGHTS,
      progress_callback: (p) => {
        if (p.status === "progress" && p.progress - last >= 10) {
          last = p.progress;
          onProgress(`Downloading ${Math.round(p.progress)}%`);
        }
      },
    });
    return generator;
  })();
  try {
    return await loading;
  } catch (err) {
    loading = null;
    throw err;
  }
}

// Replies to the conversation so far. messages: [{role, content}, ...].
// onText(text) is called as the reply grows. shouldStop() is checked after each token.
// Returns {text, broken}; broken is true if the GPU output looked invalid.
export async function reply(messages, { temperature, topK, topP, repetitionPenalty, maxNew }, onText, shouldStop) {
  const gen = await loadSmolLM2();
  const ids = [];
  let text = "";
  const streamer = new lib.TextStreamer(gen.tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (s) => { text += s; onText(text.trim()); },
    token_callback_function: (tokenIds) => {
      for (const id of tokenIds) ids.push(Number(id));
      if (shouldStop()) throw new ReplyStopped("stopped");
    },
  });
  try {
    // Sampling settings from the page. Temperature 0 means greedy decoding.
    const sampling = temperature > 0
      ? { do_sample: true, temperature, top_k: topK, top_p: topP, repetition_penalty: repetitionPenalty }
      : { do_sample: false, repetition_penalty: repetitionPenalty };
    await gen(messages, { max_new_tokens: maxNew, ...sampling, streamer });
  } catch (err) {
    if (!(err instanceof ReplyStopped) && !shouldStop()) throw err;
  }
  const distinct = new Set(ids.slice(0, 16)).size;
  const broken = ids.length >= 8 && distinct < MIN_DISTINCT;
  return { text: text.trim(), broken, stopped: shouldStop() };
}
