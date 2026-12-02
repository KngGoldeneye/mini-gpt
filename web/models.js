// The models the page can run, and everything that changes when you switch between them.
//
// Sizes, step, validation loss and the download size are read from each model's
// <prefix>.json / .bin at load time, so they are always the real numbers. This
// registry adds what the files can't say: names, how and on what each model was
// trained, its preset prompts, sampling defaults and prompt format.
//
// A model whose <prefix>.json isn't on the server (e.g. v3 Pro before it has been
// trained and exported) is listed as "coming soon" and can't be selected.

export const MODELS = [
  {
    id: "v3_plus",
    prefix: "model",
    name: "v3 Plus",
    label: "v3 Plus — 15.8M Base",
    kind: "base",                      // raw text completion
    tagline: "A 15.8-million-parameter language model running in your browser. Give it the start of some Python code, a docstring or a PEP-style paragraph, then watch it write one token at a time. Click any token to see what the model was thinking when it chose it.",
    data: "36 MB of Python, half code and half prose (10.2M tokens): the CPython 3.14 standard library, TheAlgorithms and 39 MIT/BSD libraries, plus the Python docs, every PEP and those libraries’ documentation.",
    training: "Pre-trained from scratch on a free Colab T4 GPU: a 9,000-step schedule at batch 32 × 512 tokens (about 147M tokens), peak learning rate 6e-4 with cosine decay.",
    valNote: "on held-out pre-training text",
    mistakes: "It learned what code and essays look like, such as indentation, keywords, docstrings and sentence rhythm, much better than what they mean. Functions often don’t compute what their names say, and essays drift between topics.",
    presets: [
      { label: "Code: binary search", prompt: 'def binary_search(arr, target):\n    """' },
      { label: "Code: a stack class", prompt: "class Stack:\n    def __init__(self):\n" },
      { label: "Code: read a CSV", prompt: "import csv\n\n\ndef read_rows(path):\n    \"\"\"Return the rows of a CSV file as dictionaries.\"\"\"\n" },
      { label: "PEP: abstract", prompt: "Abstract\n========\n\nThis PEP proposes" },
      { label: "PEP: rationale", prompt: "Rationale\n\nPython has always" },
      { label: "Docs: an argument", prompt: "The main argument for this change is" },
    ],
    defaults: { temperature: 0.7, topK: 40, topP: 0.95, repetitionPenalty: 1.1, maxNew: 200 },
  },
  {
    id: "v3_pro",
    prefix: "model_v3_pro",
    name: "v3 Pro",
    label: "v3 Pro — 15.8M Python Q&A",
    kind: "qa",                        // wraps your text in the Q&A template below
    tagline: "v3 Plus after supervised fine-tuning on Python questions and answers. Ask it how to do something in Python, or to write a small function, and watch it answer one token at a time. It is still tiny: expect confident, plausible answers that are sometimes wrong.",
    data: "About 5,500 Python Q&A pairs (3.7 MB) built by prepare_sft.py from the CPython 3.14 FAQ, library reference, tutorial, HOWTOs and docstrings, and TheAlgorithms, on top of v3 Plus’s 36 MB of pre-training.",
    training: "Fine-tuned from v3 Plus’s weights: up to 1,500 steps at batch 16 × 512 tokens, learning rate 1e-4 (100 warmup steps, cosine decay), dropout 0.1, with early stopping on the Q&A validation set. A few minutes on a T4.",
    valNote: "on held-out Q&A pairs",
    mistakes: "Fine-tuning taught it the shape of an answer: restate the API, explain it, show code, then stop. It did not add knowledge, so with 15.8 million parameters it often names the right module but the wrong function, or writes code that looks right and isn’t. Always check its answers.",
    presets: [
      { label: "Reverse a list", prompt: "How do I reverse a list in Python?" },
      { label: "Read a file", prompt: "How do I read a file line by line?" },
      { label: "Sort a dict by value", prompt: "How do I sort a dictionary by its values?" },
      { label: "Palindrome function", prompt: "Write a Python function to check whether a string is a palindrome." },
      { label: "Factorial function", prompt: "Write a Python function to compute the factorial of a number." },
      { label: "What is enumerate()?", prompt: "What does `enumerate()` do in Python?" },
    ],
    defaults: { temperature: 0.5, topK: 40, topP: 0.9, repetitionPenalty: 1.1, maxNew: 300 },
    // Used if the exported JSON has no prompt_format (export_web.py writes the same one).
    promptFormat: { template: "### Question:\n{prompt}\n\n### Answer:\n", stop: ["### Question:"], eos: "<|endoftext|>" },
  },
  {
    id: "v3",
    prefix: "model_v3",
    name: "v3",
    label: "v3 — 15.8M Base",
    kind: "base",
    kindLabel: "base model",
    tagline: "The first 15.8-million-parameter model: the same architecture and data as v3 Plus, trained on a shorter, faster schedule. Compare it with v3 Plus on the same prompt to see what the longer training run bought.",
    data: "36 MB of Python, half code and half prose (10.2M tokens): the CPython 3.14 standard library, TheAlgorithms and 39 MIT/BSD libraries, plus the Python docs, every PEP and those libraries’ documentation.",
    training: "Pre-trained from scratch on a free Colab T4 GPU: 6,000 steps at batch 32 × 512 tokens (about 98M tokens), peak learning rate 1e-3 with cosine decay, in about 32 minutes.",
    valNote: "on held-out pre-training text",
    mistakes: "It learned what code and essays look like much better than what they mean. Functions often don’t compute what their names say, and essays drift between topics.",
    presets: [
      { label: "Code: binary search", prompt: 'def binary_search(arr, target):\n    """' },
      { label: "Code: a stack class", prompt: "class Stack:\n    def __init__(self):\n" },
      { label: "PEP: rationale", prompt: "Rationale\n\nPython has always" },
      { label: "Docs: an argument", prompt: "The main argument for this change is" },
    ],
    defaults: { temperature: 0.7, topK: 40, topP: 0.95, repetitionPenalty: 1.1, maxNew: 200 },
  },
  {
    id: "v2",
    prefix: "model_v2",
    name: "v2",
    label: "v2 — 5.9M Legacy",
    kind: "base",
    kindLabel: "legacy base model",
    tagline: "The previous generation: a 5.9-million-parameter model trained on a 6 MB slice of the same Python code and docs. Compare it with v3 Plus on the same prompt to see what 2.7× the parameters and 6× the data buy.",
    data: "6 MB of Python code and writing about Python: a subset of the standard library, TheAlgorithms and the Python docs.",
    training: "Pre-trained from scratch on a Colab T4 GPU; the best checkpoint is from step 2,900.",
    valNote: "on its own held-out text (a different tokenizer, so compare bits per character, not perplexity)",
    mistakes: "It gets indentation, keywords and docstring layout right but loses the thread quickly: names change mid-function and paragraphs wander after a sentence or two.",
    presets: [
      { label: "Code: binary search", prompt: 'def binary_search(arr, target):\n    """' },
      { label: "Code: a stack class", prompt: "class Stack:\n    def __init__(self):\n" },
      { label: "Essay: an argument", prompt: "The main argument for this change is" },
      { label: "Essay: a rationale", prompt: "Rationale\n\nPython has always" },
    ],
    defaults: { temperature: 0.7, topK: 40, topP: 0.95, repetitionPenalty: 1.1, maxNew: 200 },
  },
  {
    id: "v1",
    prefix: "model_v1",
    name: "v1",
    label: "v1 — 2.0M Legacy",
    kind: "base",
    kindLabel: "legacy base model",
    tagline: "The very first in-browser model: 2 million parameters trained on half a megabyte of text on a laptop-class CPU. It uses the original GPT-2-style design (learned position embeddings, LayerNorm, GELU), so it can only see 256 tokens and stops when its window is full.",
    data: "About 0.5 MB: a slice of TheAlgorithms/Python plus a few dozen PEPs.",
    training: "Pre-trained from scratch on 4 CPU cores in about 12 minutes; early stopping kept step 700. A 1,000-merge BPE tokenizer and float16 weights.",
    valNote: "on its own held-out text (a different tokenizer, so compare bits per character, not perplexity)",
    mistakes: "It knows the look of Python (indentation, def, docstrings) and of English sentences, but words and names fall apart within a line or two.",
    presets: [
      { label: "Code: binary search", prompt: 'def binary_search(arr, target):\n    """' },
      { label: "Code: a stack class", prompt: "class Stack:\n    def __init__(self):\n" },
      { label: "Essay: an argument", prompt: "The main argument for this change is" },
    ],
    defaults: { temperature: 0.7, topK: 30, topP: 1, repetitionPenalty: 1, maxNew: 150 },
  },
  // In development: listed but not selectable until their status line is removed.
  { id: "v3_pro_max", prefix: "model_v3_pro_max", name: "v3 Pro Max", label: "v3 Pro Max", status: "dev" },
  { id: "v4", prefix: "model_v4", name: "v4", label: "v4", status: "dev" },
  { id: "v5_chat", prefix: "model_v5_chat", name: "v5 Chat", label: "v5 Chat", status: "dev" },
];

export const DEFAULT_MODEL = "v3_plus";
