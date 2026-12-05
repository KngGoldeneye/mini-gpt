"""
Score a chat checkpoint on tests/chat_eval.json (40 prompts: facts, chat, search).

  python tests/chat_eval.py --out_dir /content/drive/MyDrive/mini_gpt_v5_chat --name v5_chat
  python tests/chat_eval.py --out_dir /content/drive/MyDrive/mini_gpt_v5_pro --name v5_pro
  python tests/chat_eval.py --out_dir /content/drive/MyDrive/mini_gpt_v6_tools --name v6_tools \
      --eval tests/tool_eval.json      # tool use: [[tool: ...]] calls and no-tool replies

A reply passes when it contains one of the item's expected words (case-insensitive). Search
items show the model the gold passage in the same template the page uses (web/tools.js,
searchPrompt), so they measure reading the passage, not retrieval. Every item is sampled
with the same seed, so two checkpoints are compared on equal terms. Writes
<name>_eval.json next to this script's working directory.
"""
import argparse, json, os, re, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import generate                                         # noqa: E402

SEARCH_PREFIX = "Use these sources to answer."
TOOL_CALL = re.compile(r"\[\[tool:\s*([^\[\]\n]{1,80}?)\s*\]\]")


def norm_query(q):
    return " ".join(q.lower().split()).rstrip("?!.").strip()


def user_text(item):
    if item["kind"] != "search":
        return item["question"]
    sources = "\n".join(f"[{i + 1}] {p['title']}: {p['text']}" for i, p in enumerate(item["passages"]))
    return f"{SEARCH_PREFIX}\n{sources}\n\nQuestion: {item['question']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--eval", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat_eval.json"))
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--max_tokens", type=int, default=120)
    a = ap.parse_args()

    model, tok, _ = generate.load(out_dir=a.out_dir)
    items = json.load(open(a.eval, encoding="utf-8"))["items"]
    rows, passed = [], {}
    for n, item in enumerate(items):
        torch.manual_seed(n)
        reply, _ = generate.chat_reply(model, tok, "", user_text(item), max_tokens=a.max_tokens,
                                       temperature=a.temperature, top_k=40, top_p=0.9,
                                       repetition_penalty=1.1)
        if item["kind"] == "tool":
            # the call must be one of the accepted queries; the page works out the value, so the
            # model's own result text is not scored
            m = TOOL_CALL.search(reply)
            ok = bool(m) and norm_query(m.group(1)) in {norm_query(q) for q in item["expect_query"]}
        else:
            # expect: at least one of these must appear (empty = no requirement); avoid: none may appear
            ok = (not item["expect"] or any(w.lower() in reply.lower() for w in item["expect"])) \
                and not any(w.lower() in reply.lower() for w in item.get("avoid", []))
        passed.setdefault(item["kind"], []).append(ok)
        rows.append({"kind": item["kind"], "question": item["question"], "reply": reply, "pass": ok})
        print(f"{'PASS' if ok else 'fail'} [{item['kind']}] {item['question']}\n      {reply[:160]!r}", flush=True)

    summary = {k: f"{sum(v)}/{len(v)}" for k, v in passed.items()}
    total = sum(sum(v) for v in passed.values())
    print(f"\n{a.name}: " + ", ".join(f"{k} {s}" for k, s in summary.items()) +
          f" | total {total}/{len(items)}")
    with open(f"{a.name}_eval.json", "w", encoding="utf-8") as f:
        json.dump({"name": a.name, "summary": summary, "total": total, "rows": rows},
                  f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
