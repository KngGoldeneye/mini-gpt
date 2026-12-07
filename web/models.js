// The models the page can run, and everything that changes when you switch between them.
//
// Sizes, step, validation loss and the download size are read from each model's
// <prefix>.json / .bin at load time, so they are always the real numbers. This
// registry adds what the files can't say: names, how and on what each model was
// trained, its preset prompts, sampling defaults and prompt format.
//
// A model whose <prefix>.json isn't on the server (e.g. v4 before it has been
// trained and exported) is listed as "coming soon" and can't be selected; it becomes
// selectable as soon as web/<prefix>.json and web/<prefix>.bin are uploaded.
// kind: "base" (raw completion), "qa" (### Question / ### Answer template) or
// "chat" (multi-turn chat bubbles with <|user|> / <|assistant|> / <|endoftext|>).

export const MODELS = [
  {
    id: "chat_360m",
    engine: "onnx",                    // runs through onnx_engine.js on WebGPU, not gpt.js (no offline cache)
    kind: "chat",
    name: "Chat 360M",
    label: "Chat 360M — GPU",
    tagline: "A 360-million-parameter chat model from Hugging Face, about 23 times the size of v3 Plus, running on your computer’s GPU through ONNX Runtime Web. Ask it questions or for code and it replies in a chat. It needs an internet connection and a browser with WebGPU.",
    training: "Not trained here. The page runs the public 4-bit ONNX conversion (onnx-community/SmolLM2-360M-Instruct-ONNX) of Hugging Face’s SmolLM2-360M-Instruct, without changing its weights.",
    credit: "Based on SmolLM2-360M-Instruct by Hugging Face, licensed under Apache-2.0. ONNX conversion by the onnx-community project. Run with Transformers.js (Apache-2.0) and ONNX Runtime Web (MIT).",
    license: "Apache-2.0",
    welcome: "Ask a question or pick a starter below. I run on your GPU, so the first visit downloads about 300 MB and each visit downloads it again.",
    presets: [
      { label: "Code: reverse a list", prompt: "Write a Python function that reverses a list." },
      { label: "Explain", prompt: "Explain what a Python generator is, with a short example." },
      { label: "Compare", prompt: "What is the difference between a list and a tuple in Python?" },
    ],
    defaults: { temperature: 0.7, topK: 40, topP: 0.95, repetitionPenalty: 1.1, maxNew: 200 },
  },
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
  // Listed as "coming soon" (not selectable) until their <prefix>.json + .bin are uploaded to web/.
  {
    id: "v3_pro_max",
    prefix: "model_v3_pro_max",
    name: "v3 Pro Max",
    label: "v3 Pro Max — 15.8M Enhanced Q&A",
    kind: "qa",
    tagline: "v3 Pro’s recipe with a bigger, richer set of questions: the built-in Python Q&A pairs plus custom datasets made in miniGPT Studio, mixed in with prepare_sft.py --extra_dir. Ask it how to do something in Python, or to write a small function.",
    data: "The ~5,500 built-in Python Q&A pairs from prepare_sft.py, plus custom Python Q&A datasets exported from miniGPT Studio (Alpaca ### Instruction / ### Response or User / Assistant blocks, converted to the same ### Question / ### Answer format), on top of v3 Plus’s 36 MB of pre-training.",
    training: "Fine-tuned from v3 Plus’s weights on the combined Q&A set, with the same settings as v3 Pro (learning rate 1e-4, cosine decay, dropout 0.1, early stopping on held-out Q&A pairs).",
    valNote: "on held-out Q&A pairs",
    mistakes: "More and more varied questions teach it more answer shapes, but it is still 15.8 million parameters: it often names the right module but the wrong function, or writes code that looks right and isn’t. Always check its answers.",
    presets: [
      { label: "Reverse a list", prompt: "How do I reverse a list in Python?" },
      { label: "Read a JSON file", prompt: "How do I read a JSON file in Python?" },
      { label: "Count words", prompt: "Write a Python function that counts how often each word appears in a string." },
      { label: "Try / except", prompt: "How do I handle an exception in Python?" },
      { label: "List comprehension", prompt: "What is a list comprehension in Python?" },
      { label: "Fibonacci function", prompt: "Write a Python function to return the first n Fibonacci numbers." },
    ],
    defaults: { temperature: 0.5, topK: 40, topP: 0.9, repetitionPenalty: 1.1, maxNew: 300 },
    promptFormat: { template: "### Question:\n{prompt}\n\n### Answer:\n", stop: ["### Question:"], eos: "<|endoftext|>" },
  },
  {
    id: "v3_extra",
    prefix: "model_v3_extra",
    name: "v3 Extra",
    label: "v3 Extra — 15.8M Base",
    kind: "base",                      // raw text completion
    kindLabel: "base model",
    tagline: "A 15.8-million-parameter base model running in your browser. Give it the start of some text or code and watch it continue one token at a time.",
    data: "Not documented. It uses a different tokenizer from v3 Plus.",
    training: "Trained by LemHand: 8 layers, 8 heads, d_model 384, a 4,096-merge tokenizer (vocabulary 4,192), 512-token context, at step 3,800.",
    valNote: "on the author’s held-out text (a different tokenizer, so compare bits per character, not perplexity)",
    mistakes: "A small model: it can lose the thread quickly and make up details. Check anything important.",
    presets: [
      { label: "Who are you?", prompt: "Who are you and who made you?" },
      { label: "Capital of France", prompt: "What is the capital of France?" },
      { label: "Code: binary search", prompt: 'def binary_search(arr, target):\n    """' },
      { label: "Code: a stack class", prompt: "class Stack:\n    def __init__(self):\n" },
    ],
    defaults: { temperature: 0.5, topK: 40, topP: 0.92, repetitionPenalty: 1.15, maxNew: 140 },
    stop: ["\nUser:", "\nAssistant:"],  // a raw completion; stop before it writes a new chat turn
  },
  {
    id: "v4",
    prefix: "model_v4",
    name: "v4",
    label: "v4 — 35.6M Python Logic",
    kind: "base",
    tagline: "A 35.6-million-parameter base model, more than twice v3’s size, pre-trained on 85 MB of Python: more libraries, tests, algorithms and tutorial-style examples. Give it the start of some code or a docstring and watch it continue.",
    data: "85.3 MB from 86 pinned, permissively licensed sources (22.1M tokens), 51% code and 49% prose: CPython 3.14 Lib and Lib/test, TheAlgorithms and keon/algorithms, NumPy, SciPy, pandas, scikit-learn, Matplotlib and other libraries with their documentation, gallery examples and the Python docs and PEPs.",
    training: "Pre-trained from scratch: 10 layers, 8 heads, d_model 512, SwiGLU 1,360, an 8,192-merge tokenizer (vocabulary 8,288) and a 512-token context; peak learning rate 6e-4 with cosine decay, bfloat16 on Ampere+ GPUs or float16 on a T4.",
    valNote: "on held-out pre-training text (a different tokenizer from v3, so compare bits per character, not perplexity)",
    mistakes: "More parameters and data give it longer coherent functions and better use of library APIs than v3, but it is still a pattern-matcher: code can look right and still compute the wrong thing.",
    presets: [
      { label: "Code: binary search", prompt: 'def binary_search(arr, target):\n    """' },
      { label: "Code: a stack class", prompt: "class Stack:\n    def __init__(self):\n" },
      { label: "Code: NumPy", prompt: "import numpy as np\n\n\ndef normalize(x):\n    \"\"\"Scale each row of x to unit length.\"\"\"\n" },
      { label: "Code: a unit test", prompt: "import unittest\n\n\nclass TestSorting(unittest.TestCase):\n    def test_sorted(self):\n" },
      { label: "Docs: an argument", prompt: "The main argument for this change is" },
    ],
    defaults: { temperature: 0.7, topK: 40, topP: 0.95, repetitionPenalty: 1.1, maxNew: 200 },
  },
  {
    id: "v4_pro",
    prefix: "model_v4_pro",
    name: "v4 Pro",
    label: "v4 Pro — 41.7M Base",
    kind: "base",
    kindLabel: "base model",
    tagline: "A 41.7-million-parameter base model with a deeper 12-layer design, running in your browser. Larger than v3 Plus, it continues longer passages more coherently, though it can still invent facts.",
    data: "Not documented. It uses a different tokenizer from v3 Plus.",
    training: "Trained by LemHand: 12 layers, 8 heads, d_model 512, a 6,144-merge tokenizer (vocabulary 6,240), 512-token context, at step 8,675.",
    valNote: "on the author’s held-out text (a different tokenizer, so compare bits per character, not perplexity)",
    mistakes: "Still a small model: it can invent facts and lose the thread on long answers. Check anything important.",
    presets: [
      { label: "Who are you?", prompt: "Who are you and who made you?" },
      { label: "Capital of France", prompt: "What is the capital of France?" },
      { label: "Code: binary search", prompt: 'def binary_search(arr, target):\n    """' },
      { label: "Code: a stack class", prompt: "class Stack:\n    def __init__(self):\n" },
    ],
    defaults: { temperature: 0.5, topK: 40, topP: 0.92, repetitionPenalty: 1.15, maxNew: 140 },
    stop: ["\nUser:", "\nAssistant:"],  // a raw completion; stop before it writes a new chat turn
  },
  {
    id: "v5_chat",
    prefix: "model_v5_chat",
    name: "v5 Chat",
    label: "v5 Chat — 35.6M Everyday Chatbot",
    kind: "chat",                      // multi-turn chat bubbles; <|user|> / <|assistant|> / <|endoftext|>
    tagline: "A 35.6-million-parameter chatbot trained from scratch on everyday English, then taught to chat. Say hello, ask an everyday “how” or “why” question, or ask for ideas. Open the token inspector to see how it picks each word.",
    data: "Pre-training: 110.9 MB (29.5M tokens) of Simple English Wikipedia, Cosmopedia stories and explanations and SODA everyday dialogues. Chat fine-tuning: 13,931 conversations (3M tokens) from everyday conversations, OpenAssistant 2, Dolly and hand-written examples.",
    training: "Pre-trained from scratch (10 layers, 8 heads, d_model 512, 1,024-token context), then fine-tuned on multi-turn chats with the loss counted on the assistant’s replies only (learning rate 1e-4, early stopping after the best checkpoint at step 1,000).",
    valNote: "on held-out assistant replies",
    mistakes: "It learned how a friendly reply sounds much better than what is true. It makes up facts, loses track of long conversations and is not a source of advice: double-check anything important.",
    welcome: "Say hello, ask an everyday “how” or “why” question, or ask for ideas. I’m small, so I make mistakes — please double-check anything important.",
    presets: [
      { label: "Hi!", prompt: "Hi! What can we talk about?" },
      { label: "Rainbows", prompt: "How do rainbows form?" },
      { label: "Weekend ideas", prompt: "Give me 3 fun weekend ideas" },
      { label: "Why cats purr", prompt: "Why do cats purr?" },
      { label: "A short story", prompt: "Can you tell me a short story about a brave little turtle?" },
      { label: "Dinner tonight", prompt: "What should I cook for dinner tonight?" },
    ],
    defaults: { temperature: 0.7, topK: 40, topP: 0.9, repetitionPenalty: 1.1, maxNew: 300 },
    // Used if the exported JSON has no chat block (export_web.py on the v5 branch writes the same one).
    chat: { user: "<|user|>", assistant: "<|assistant|>", end: "<|endoftext|>" },
  },
  {
    id: "v5_chat_pro",
    prefix: "model_v5_chat_pro",
    name: "v5 Chat Pro",
    label: "v5 Chat Pro — 35.6M Search Chatbot",
    kind: "chat",                      // multi-turn chat bubbles; <|user|> / <|assistant|> / <|endoftext|>
    search: true,                      // the Search option appears: passages from Simple Wikipedia go to the model
    tagline: "The same 35.6-million-parameter chatbot, fine-tuned further on everyday chat and on questions answered from Simple Wikipedia passages. Turn on Search and it reads the closest passages before answering. Simple arithmetic is always worked out by the page.",
    data: "Continued from v5 Chat: 18,502 training conversations (OpenAssistant 2, Dolly and everyday conversations) and 3,736 search examples built from 12,000 Simple English Wikipedia openings (text from Simple English Wikipedia, CC BY-SA 3.0).",
    training: "Fine-tuned from the v5 Chat checkpoint (step 1,000) with the loss counted on the assistant’s replies only, learning rate 1e-4 decaying to 1e-5, early stopping. The best checkpoint is step 800.",
    valNote: "on held-out assistant replies (a different validation set from v5 Chat, so the numbers are not directly comparable)",
    mistakes: "Search only helps when the right passage is found, and the passages are short openings, so it can miss. It still makes up facts it hasn’t been given, and the page only works out simple arithmetic.",
    welcome: "Ask me something, or turn on Search for answers from Simple Wikipedia. I’m small, so double-check anything important.",
    presets: [
      { label: "Capital of Australia", prompt: "What is the capital of Australia?" },
      { label: "Mount Everest", prompt: "How high is Mount Everest?" },
      { label: "Photosynthesis", prompt: "What does photosynthesis do?" },
      { label: "12 × 7", prompt: "What is 12 * 7?" },
      { label: "Hi!", prompt: "Hi! What can we talk about?" },
    ],
    defaults: { temperature: 0.7, topK: 40, topP: 0.9, repetitionPenalty: 1.1, maxNew: 300 },
    chat: { user: "<|user|>", assistant: "<|assistant|>", end: "<|endoftext|>" },
  },
  {
    id: "v6_chat_search",
    prefix: "model_v6_chat_search",
    name: "v6 Chat Search",
    label: "v6 Chat Search — 35.6M Search Chatbot",
    kind: "chat",                      // multi-turn chat bubbles; <|user|> / <|assistant|> / <|endoftext|>
    search: true,                      // the Search option appears: passages from Simple Wikipedia go to the model
    searchPassages: 1,                 // the model is shown only the best-matching passage: picking among several was its weak point
    tagline: "A 35.6-million-parameter chatbot, trained from the v5 Chat checkpoint on everyday chat and on questions answered from Simple Wikipedia passages. Turn on Search and it reads the passages closest to your question before answering. Compare it with v5 Chat Pro on the same question.",
    data: "Continued from v5 Chat: everyday chat conversations and search examples built from Simple English Wikipedia openings. For each search example, the two other passages are the ones the page would retrieve for that question, so the model learns to pick the right one from a realistic list.",
    training: "Fine-tuned from the v5 Chat checkpoint (step 1,000) with the loss counted on the assistant’s replies only, for 1,500 steps, learning rate 1e-4 decaying to 1e-5. The best checkpoint is the last one.",
    valNote: "on held-out assistant replies (a different validation set from v5 Chat, so the numbers are not directly comparable)",
    mistakes: "Well-known facts from memory are still often wrong (the capital of Japan, the largest planet). Search helps a lot when it reads the right passage, but it can still copy a wrong one, and open-ended chat replies often ramble.",
    welcome: "Ask me something, or turn on Search for answers from Simple Wikipedia. I’m small, so double-check anything important.",
    presets: [
      { label: "Capital of Australia", prompt: "What is the capital of Australia?" },
      { label: "Mount Everest", prompt: "How high is Mount Everest?" },
      { label: "Photosynthesis", prompt: "What does photosynthesis do?" },
      { label: "12 × 7", prompt: "What is 12 * 7?" },
      { label: "Hi!", prompt: "Hi! What can we talk about?" },
    ],
    defaults: { temperature: 0.7, topK: 40, topP: 0.9, repetitionPenalty: 1.1, maxNew: 300 },
    chat: { user: "<|user|>", assistant: "<|assistant|>", end: "<|endoftext|>" },
  },
  {
    id: "v3",
    legacy: true,                      // listed under "Earlier models"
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
    legacy: true,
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
    legacy: true,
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
  // A demo page rather than a text model: picking it opens the page (web/mnist/) instead of loading weights.
  {
    id: "mnist_diffusion",
    link: "web/mnist/",                 // relative to the site root
    name: "MNIST Diffusion",
    label: "MNIST Diffusion — draw digits (demo page)",
    tagline: "A diffusion model that draws handwritten digits from noise, then a classifier reads them back. Type a number to draw each digit.",
  },
];

export const DEFAULT_MODEL = "v3_plus";
