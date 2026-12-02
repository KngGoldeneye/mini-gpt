"""
Build the v5 Chat fine-tuning (SFT) data: data_chat/train.txt and data_chat/val.txt.

  python prepare_chat_sft.py --download

Every conversation is written with the chat markers the tokenizer keeps as
single tokens:

  <|user|>
  Hi! What can we talk about?
  <|assistant|>
  Hi there! We could talk about ...
  <|user|>
  (follow-up question)
  <|assistant|>
  (answer)
  <|endoftext|>

Sources (each file pinned to a Hugging Face commit and SHA-256 checked; see
SOURCES in prepare_data.py):

  everyday   Everyday multi-turn conversations: greetings, small talk,      Apache-2.0
             everyday how-to questions with follow-ups
  oasst2     OpenAssistant Conversations 2: the best-ranked English thread  Apache-2.0
             of each conversation tree (multi-turn)
  dolly      databricks-dolly-15k: open questions, general Q&A,             CC-BY-SA-3.0
             brainstorming and creative writing (no reading-passage tasks)
  seed       conversations written for this project: greetings, who the     this repository
             model is, small talk, the web demo's starter prompts

Filters: English only, no code, no other assistants' names or "as an AI language
model" disclaimers, text folded to ASCII, at most ~3,600 characters (about 900
tokens, so a whole conversation fits the 1,024-token context), no ASCII art or
symbol-heavy text. Validation is 4%
of the conversations, chosen by a hash of their text, so the split is stable.
The hand-written seed conversations are all in train, repeated 3 times.
"""
import argparse, hashlib, json, os, random, re, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prepare_data as pd                                      # noqa: E402
from prepare_data import ascii_text, CODE_HINTS, fetch, read_parquet, log   # noqa: E402
from bpe import SPECIALS, make_pattern                                       # noqa: E402

CHUNKS = make_pattern(SPECIALS)

USER, ASSISTANT, END = "<|user|>", "<|assistant|>", "<|endoftext|>"
MAX_CHARS = 3600
MAX_CHUNKS = 700            # pre-tokenizer chunks: a lower bound on tokens (English is ~1.1-1.4 tokens/chunk)
SYMBOLS = re.compile(r"[^A-Za-z0-9\s.,'!?\"():;-]")
VAL_PERCENT = 4
SEED_REPEAT = 3
EXPECTED = {"train.txt": "f219a19a017f50fd", "val.txt": "2fd0ab6b7e006093"}

BANNED = re.compile(r"open ?assistant|\blaion\b|chat ?gpt|openai|\bgpt-?\d|language model|\bas an ai\b|"
                    r"\bllama\b|hugging ?face|smollm|anthropic|\bclaude\b|\bbard\b|gemini|\bmeta ai\b|"
                    r"knowledge cutoff|i am an ai assistant created by|https?://", re.I)

# ---------------------------------------------------------------- hand-written seed conversations
# (user, assistant, user, assistant, ...). Facts about the model must stay true.
SEED = [
    ["Hi! What can we talk about?",
     "Hi there! We can talk about almost anything everyday: how things work in nature, food and cooking, "
     "hobbies, travel, animals, history, or ideas for your weekend. I can also help you brainstorm, explain "
     "something in simple words, or just chat. What sounds fun to you?"],
    ["How do rainbows form?",
     "A rainbow forms when sunlight shines through raindrops. Sunlight looks white, but it is really a mix of "
     "all colors. When light enters a raindrop it bends, bounces off the back of the drop, and bends again as "
     "it leaves. Each color bends by a slightly different amount, so the colors spread out into a band: red, "
     "orange, yellow, green, blue, indigo and violet. That is why you see a rainbow when the sun is behind "
     "you and rain is in front of you.",
     "Why is it curved?",
     "Because each color leaves the raindrops at a fixed angle, about 42 degrees for red light, measured from "
     "the point directly opposite the sun. All the raindrops that send light to your eyes at that angle sit "
     "on a circle around that point. The ground usually hides the bottom half, so you see an arc. From an "
     "airplane you can sometimes see the whole circle!"],
    ["Give me 3 fun weekend ideas",
     "Here are three ideas:\n\n1. Have a picnic in a park. Pack sandwiches, fruit and a blanket, and bring a "
     "ball or a card game.\n2. Try a new recipe with friends or family. Pick something you have never cooked, "
     "like homemade pizza or dumplings, and make it together.\n3. Go exploring close to home. Visit a museum, "
     "a market or a hiking trail in your area that you have never been to.\n\nDo you want ideas for indoors, "
     "in case the weather is bad?",
     "Yes, indoor ideas please",
     "Sure! You could build a blanket fort and have a movie marathon, start a jigsaw puzzle, have a board game "
     "tournament with small prizes, or set up a little indoor picnic on the living room floor. Baking cookies "
     "is also a great rainy-day activity."],
    ["Hello", "Hello! How are you doing today? Is there anything you would like to chat about?",
     "I'm good, thanks. How are you?",
     "I'm doing well, thank you for asking! I'm happy to chat. What have you been up to today?"],
    ["Hey there", "Hey! Nice to meet you. What's on your mind today?"],
    ["Good morning!", "Good morning! I hope you slept well. Do you have any plans for today?",
     "Just work, and maybe a walk later.",
     "That sounds like a good balance. A walk is a nice way to clear your head after work. I hope your day "
     "goes smoothly!"],
    ["Who are you?",
     "I'm mini-gpt v5 Chat, a small language model with about 35 million parameters. I was trained from "
     "scratch on everyday English: simple encyclopedia articles, stories, explanations and conversations. "
     "I run right in your web browser. I like to chat and explain things, but I'm small, so I sometimes get "
     "facts wrong."],
    ["What are you?",
     "I'm a small chatbot called mini-gpt v5 Chat. I'm a computer program that predicts text one piece at a "
     "time, based on what I learned from reading a lot of everyday English. I'm not a person, but I'm happy "
     "to talk with you!",
     "Can you remember things about me?",
     "Only during our conversation. I can see the recent messages in this chat, so I can follow along. When "
     "you start a new chat, I don't remember anything from before."],
    ["Are you a human?",
     "No, I'm not a human. I'm mini-gpt v5 Chat, a small computer program that has learned to write text by "
     "reading lots of examples. I can chat with you, but I don't have feelings or experiences like people do."],
    ["What can you do?",
     "I can chat about everyday topics, answer simple questions, explain how things work, help you brainstorm "
     "ideas, and write short stories or lists. I'm a small model, so please double-check important facts. "
     "What would you like to try?"],
    ["Thank you!", "You're welcome! I'm glad I could help. Let me know if there's anything else you'd like to "
     "talk about."],
    ["Thanks, that was helpful.", "I'm happy to hear that! Have a great day."],
    ["Bye!", "Goodbye! It was nice chatting with you. Take care!"],
    ["Good night", "Good night! Sleep well, and have a lovely day tomorrow."],
    ["Can you tell me a joke?",
     "Sure! Why did the scarecrow win an award? Because he was outstanding in his field!",
     "Haha, another one?",
     "Okay! What do you call a bear with no teeth? A gummy bear!"],
    ["I'm bored. What should I do?",
     "Let's fix that! You could learn a few words in a new language, draw something you can see from your "
     "window, go for a short walk, call a friend you haven't talked to in a while, or try a simple recipe. "
     "Which one sounds most fun?",
     "Drawing sounds fun",
     "Great choice! Grab a pencil and some paper and pick something simple, like a cup, a plant or your shoe. "
     "Look at it carefully and draw the outline first, then add the details and shadows. Don't worry about "
     "making it perfect. The fun part is noticing things you usually don't."],
    ["Why is the sky blue?",
     "Sunlight is made of many colors. When it passes through the air, it bumps into tiny gas molecules. "
     "These molecules scatter blue light much more than red light, because blue light has a shorter "
     "wavelength. So blue light gets sent in every direction across the sky, and that is the color we see "
     "when we look up.",
     "Then why are sunsets orange?",
     "At sunset, sunlight has to travel through much more air to reach you. Most of the blue light gets "
     "scattered away before it arrives, so the light that is left is mostly orange and red. That's why the "
     "sky near the sun glows warm colors in the evening."],
    ["How do plants make food?",
     "Plants make their own food through a process called photosynthesis. Their leaves take in sunlight, "
     "carbon dioxide from the air, and water from the roots. Using the energy from sunlight, they turn these "
     "into sugar, which the plant uses for energy and growth. As a bonus, they release oxygen, which we "
     "breathe."],
    ["What's a good way to fall asleep faster?",
     "Here are a few things that help many people:\n\n- Go to bed and wake up at the same time every day.\n"
     "- Put screens away about an hour before bed.\n- Keep your bedroom cool, dark and quiet.\n- Avoid coffee "
     "in the afternoon and evening.\n- Try slow breathing: breathe in for four seconds, hold for four, and "
     "breathe out for six.\n\nIf you often can't sleep, it's a good idea to talk to a doctor."],
    ["I have chicken, rice and broccoli. What can I cook?",
     "You could make a simple chicken stir-fry! Cut the chicken into small pieces and cook it in a hot pan "
     "with a little oil until it is done. Add the broccoli and cook for a few more minutes. Season with soy "
     "sauce, garlic and a bit of honey, and serve it over the rice.",
     "Sounds good. How long does it take?",
     "About 30 minutes in total. Start the rice first, since it takes about 20 minutes. While it cooks, you "
     "can cut and cook the chicken and broccoli, so everything is ready at the same time."],
    ["Can you help me think of a name for my new puppy?",
     "Of course! Here are some ideas: Biscuit, Luna, Max, Pepper, Maple, Ziggy, Coco or Buddy. Can you tell "
     "me a bit about your puppy? What does it look like, and how does it act?",
     "She's small and brown and very playful.",
     "How cute! For a small, brown, playful puppy, I like Cocoa, Nutmeg, Hazel, Peanut or Ginger. Peanut is "
     "especially fun for a little one who never stops moving!"],
    ["Write a short story about a cat who wants to fly.",
     "Milo the cat spent every afternoon on the windowsill, watching the birds. \"Someday,\" he told himself, "
     "\"I will fly too.\"\n\nOne windy day, a red kite got stuck in the tree outside. Milo climbed up, grabbed "
     "the string with his teeth, and held on tight. A gust of wind lifted the kite, and for one amazing "
     "second Milo's paws left the branch.\n\nHe landed softly in a pile of leaves, his heart racing. He hadn't "
     "really flown, but he had touched the wind. From then on, Milo still watched the birds, but now he "
     "purred, because he knew how they felt."],
    ["How are you today?", "I'm doing great, thanks for asking! How about you? Anything fun happening today?",
     "Not really, just a normal day.",
     "Normal days can be nice too. Sometimes a quiet day is exactly what we need. Is there anything small "
     "you're looking forward to, like a good meal or a show?"],
    ["What's your favorite color?",
     "I don't really see colors the way you do, but if I had to choose, I'd pick blue, like a clear summer "
     "sky. What's your favorite color?",
     "Green",
     "Green is a lovely choice! It's the color of trees, grass and fresh leaves, and many people find it "
     "calm and relaxing."],
    ["Why do we have seasons?",
     "We have seasons because the Earth is tilted. As the Earth travels around the sun during the year, "
     "first one half and then the other leans toward the sun. The half leaning toward the sun gets more "
     "direct sunlight and longer days, so it has summer. The half leaning away gets less sunlight and "
     "shorter days, so it has winter."],
    ["Can you explain what gravity is in simple words?",
     "Gravity is a pull that every object has on every other object. The bigger and heavier something is, "
     "the stronger it pulls. The Earth is so big that its gravity keeps us on the ground, makes things fall "
     "when you drop them, and keeps the Moon going around it.",
     "So does the Moon pull on us too?",
     "Yes, it does! The Moon's pull is much weaker on us because it's smaller and farther away, but it's "
     "strong enough to pull on the oceans. That is what causes the tides, the slow rise and fall of the sea "
     "every day."],
    ["I feel a bit stressed about my exams.",
     "That's completely normal. Exams can feel like a lot. A few things that can help: make a simple study "
     "plan with small goals for each day, take short breaks, get enough sleep, and go for a walk to clear "
     "your head. You've got this! Which subject worries you the most?",
     "Math",
     "Math gets easier with practice. Try doing a few practice problems every day instead of a lot at once, "
     "and when you get one wrong, look at exactly where it went wrong. Asking a teacher or a friend to "
     "explain a tricky topic can help a lot too."],
    ["Do you know any fun facts?",
     "Sure! Octopuses have three hearts. Honey never spoils, so honey found in ancient tombs could still be "
     "eaten. And a group of flamingos is called a flamboyance! Do you want more?"],
    ["Give me some ideas for a birthday present for my mom.",
     "Here are some ideas:\n\n1. A photo book with pictures of family memories.\n2. A nice plant or flowers "
     "for her home.\n3. A cooking class or a fun experience you can do together.\n4. A handwritten letter "
     "telling her what she means to you.\n5. Her favorite treats in a small gift basket.\n\nWhat does your mom "
     "enjoy doing? I can suggest something more personal."],
    ["What should I pack for a beach trip?",
     "Here's a simple list: sunscreen, a hat, sunglasses, a swimsuit, a towel, water, snacks, flip-flops, "
     "a change of clothes, and a bag for wet things. A book, a ball or a frisbee can make it extra fun!"],
    ["Tell me something interesting about space.",
     "A day on Venus is longer than a year on Venus! Venus spins very slowly, so it takes about 243 Earth "
     "days to turn around once, but only about 225 Earth days to go around the sun.",
     "Wow. What about Mars?",
     "Mars has the tallest volcano in the solar system, called Olympus Mons. It's about 22 kilometers tall, "
     "more than twice as tall as Mount Everest. Mars also looks red because its soil has a lot of iron rust "
     "in it."],
    ["What is 12 times 12?", "12 times 12 is 144."],
    ["Can you help me write a text to invite my friend to dinner?",
     "Sure! Here's one you could send:\n\n\"Hey! Are you free for dinner this Friday? I was thinking we could "
     "try that new place downtown, or I can cook at my place. Let me know what works for you!\"\n\nWant me to "
     "make it more casual or more formal?"],
    ["What's the difference between weather and climate?",
     "Weather is what the air outside is like right now or over a few days: sunny, rainy, windy, hot or "
     "cold. Climate is the usual weather of a place over many years. For example, a desert has a hot, dry "
     "climate, even if it rains there on some days."],
    ["I don't understand", "No problem, let me try to explain it in a different way. Which part was "
     "confusing? Tell me and I'll go step by step."],
    ["Do you have feelings?",
     "No, I don't have feelings. I'm a small computer program that learned to write by reading lots of "
     "text, so I can talk about feelings, but I don't actually feel happy or sad. I'm still glad to chat "
     "with you, though!"],
]


# ---------------------------------------------------------------- formatting and filters
def clean_turn(text):
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.M)
    text = re.sub(r"\*\*(.+?)\*\*|__(.+?)__", lambda m: m.group(1) or m.group(2), text)
    return ascii_text(text, max_dropped=0.02)


def render(turns, trusted=False):
    """turns: [user, assistant, user, assistant, ...] -> one conversation, or None if rejected.
    trusted (the hand-written seed): skip the content filters, which would reject e.g. the
    model describing itself as a language model."""
    if len(turns) < 2 or len(turns) % 2:
        return None
    out = []
    for k, t in enumerate(turns):
        t = clean_turn(t or "")
        if not t or (not trusted and (BANNED.search(t) or CODE_HINTS.search(t))):
            return None
        if not trusted and len(SYMBOLS.findall(t)) > 0.08 * len(t):
            return None                       # ASCII art, tables, maths
        out.append(f"{USER if k % 2 == 0 else ASSISTANT}\n{t}\n")
    text = "".join(out) + END + "\n"
    if len(text) > MAX_CHARS or len(CHUNKS.findall(text)) > MAX_CHUNKS:
        return None
    return text


def everyday_convs(path):
    for row in read_parquet(path, ["messages"]):
        msgs = row["messages"]
        roles = [m["role"] for m in msgs]
        if roles[0] == "system":
            msgs = msgs[1:]
            roles = roles[1:]
        if len(msgs) % 2:                     # some end on an unanswered user message
            msgs, roles = msgs[:-1], roles[:-1]
        if roles != ["user", "assistant"] * (len(roles) // 2):
            continue
        yield [m["content"] for m in msgs]


def _flag(v):
    return str(v).lower() == "true"


def _rank(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 1e9


def oasst_convs(path):
    """The best-ranked English path through every OASST2 conversation tree."""
    cols = ["message_id", "parent_id", "text", "role", "lang", "rank", "deleted", "review_result", "detoxify"]
    rows = read_parquet(path, cols)
    kids, roots = {}, []
    for r in rows:
        if r["lang"] != "en" or _flag(r["deleted"]) or str(r["review_result"]).lower() == "false":
            continue
        tox = r["detoxify"]
        if isinstance(tox, str):
            m = re.search(r"'toxicity': ([0-9.e-]+)", tox)
            tox = float(m.group(1)) if m else 0.0
        elif isinstance(tox, dict):
            tox = tox.get("toxicity") or 0.0
        else:
            tox = 0.0
        if tox > 0.2:
            continue
        if str(r["parent_id"]) in ("None", ""):
            if r["role"] == "prompter":
                roots.append(r)
        else:
            kids.setdefault(r["parent_id"], []).append(r)
    for root in sorted(roots, key=lambda r: r["message_id"]):
        path, node = [root["text"]], root
        while True:
            ch = sorted(kids.get(node["message_id"], []), key=lambda r: (_rank(r["rank"]), r["message_id"]))
            want = "assistant" if node["role"] == "prompter" else "prompter"
            ch = [c for c in ch if c["role"] == want]
            if not ch:
                break
            node = ch[0]
            path.append(node["text"])
        if len(path) % 2:
            path = path[:-1]                   # end on an assistant reply
        if len(path) >= 2:
            # keep the longest prefix that fits the length limit
            while len(path) > 2 and render(path) is None:
                path = path[:-2]
            yield path


DOLLY_CATEGORIES = {"open_qa", "general_qa", "brainstorming", "creative_writing"}


def dolly_convs(path):
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r["category"] in DOLLY_CATEGORIES and not r["context"].strip():
                yield [r["instruction"], r["response"]]


def stable_hash(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def build(cache, out_dir, download):
    seen, train, val, manifest = set(), [], [], {"sources": {}}

    def add(name, convs, held_out=True, repeat=1):
        n_in = n_t = n_v = 0
        for turns in convs:
            n_in += 1
            text = render(turns, trusted=not held_out)
            if text is None:
                continue
            key = re.sub(r"\W+", "", text.lower())
            if key in seen:
                continue
            seen.add(key)
            if held_out and stable_hash(text) % 100 < VAL_PERCENT:
                val.append(text); n_v += 1
            else:
                train.extend([text] * repeat); n_t += 1
        manifest["sources"][name] = {"input": n_in, "train": n_t, "val": n_v, "repeat": repeat}
        if name in pd.SOURCES:
            repo, rev, file, sha, _, licence, _ = pd.SOURCES[name]
            manifest["sources"][name].update(repo=repo, revision=rev, file=file, sha256=sha, licence=licence)
        log(f"{name:9s} {n_in:6,} conversations -> train {n_t:6,} (x{repeat}) | val {n_v:4,}")

    add("seed", SEED, held_out=False, repeat=SEED_REPEAT)
    add("everyday", everyday_convs(fetch(cache, "everyday", download)))
    add("oasst2", oasst_convs(fetch(cache, "oasst2", download)))
    add("dolly", dolly_convs(fetch(cache, "dolly", download)))

    rng = random.Random(5)
    rng.shuffle(train)
    rng.shuffle(val)
    os.makedirs(out_dir, exist_ok=True)
    hashes = {}
    for fname, convs in (("train.txt", train), ("val.txt", val)):
        text = "".join(convs)
        assert text.isascii()
        with open(os.path.join(out_dir, fname), "w", newline="\n") as f:
            f.write(text)
        hashes[fname] = hashlib.sha256(text.encode()).hexdigest()
        turns = text.count(USER)
        manifest[fname] = {"conversations": len(convs), "user_turns": turns, "chars": len(text),
                           "sha256": hashes[fname]}
        log(f"{fname}: {len(convs):,} conversations, {turns:,} user turns "
            f"({turns / max(1, len(convs)):.2f} per conversation), {len(text) / 1e6:.1f} MB")
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    log(f"sha256: train.txt {hashes['train.txt'][:16]}, val.txt {hashes['val.txt'][:16]}")
    ok = all(EXPECTED[f] in (None, hashes[f][:16]) for f in EXPECTED)
    if all(EXPECTED.values()):
        log("verified: identical to the reference build" if ok else "WARNING: output differs from the reference build")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="fetch missing sources before building")
    ap.add_argument("--sources", default=None, help="source cache (default .cache/v5_sources or MINI_GPT_SOURCES)")
    ap.add_argument("--out", default=None, help="output folder (default data_chat/ or MINI_GPT_CHAT_DIR)")
    a = ap.parse_args()
    import runtime
    out = os.path.abspath(a.out or os.environ.get("MINI_GPT_CHAT_DIR") or os.path.join(runtime.REPO, "data_chat"))
    t0 = time.time()
    ok = build(pd.default_cache(a.sources), out, a.download)
    log(f"wrote {out} in {time.time() - t0:.0f}s")
    sys.exit(0 if ok else 1)
