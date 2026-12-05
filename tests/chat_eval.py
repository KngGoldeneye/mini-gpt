"""
Score a chat checkpoint on tests/chat_eval.json (40 prompts: facts, chat, search).

Search items use the passages the page would retrieve for the question (the same BM25 ranking as
web/tools.js, over web/search_index.json.gz), so they test picking the right passage from the list,
not just reading a passage that was handed over. --gold gives them their own passages instead.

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
import argparse, gzip, json, os, re, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import generate                                         # noqa: E402
from prepare_search_sft import BM25                     # noqa: E402  the page's ranking

SEARCH_PREFIX = "Use these sources to answer."
TOOL_CALL = re.compile(r"\[\[tool:\s*([^\[\]\n]{1,80}?)\s*\]\]")


def norm_query(q):
    return " ".join(q.lower().split()).rstrip("?!.").strip()


def user_text(item, passages=None):
    if item["kind"] != "search":
        return item["question"]
    passages = item["passages"] if passages is None else passages
    sources = "\n".join(f"[{i + 1}] {p['title']}: {p['text']}" for i, p in enumerate(passages))
    return f"{SEARCH_PREFIX}\n{sources}\n\nQuestion: {item['question']}"


def page_passages(bm25, docs, question, k=3):
    """The passages the page would show for this question: the same ranking as web/tools.js."""
    return [{"title": docs[i]["t"], "text": docs[i]["x"]} for i in bm25.top(question, k)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--eval", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat_eval.json"))
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--max_tokens", type=int, default=120)
    ap.add_argument("--index", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web", "search_index.json.gz"),
                    help="the bundled search index, the same one the page searches")
    ap.add_argument("--passages", type=int, default=3,
                    help="how many retrieved passages to show the model (3 is what the page shows; 1 tests picking)")
    ap.add_argument("--gold", action="store_true",
                    help="give the search items their own passages instead of what the page would retrieve (old behaviour)")
    a = ap.parse_args()

    model, tok, _ = generate.load(out_dir=a.out_dir)
    items = json.load(open(a.eval, encoding="utf-8"))["items"]
    docs, bm25 = None, None
    if not a.gold and any(i["kind"] == "search" for i in items):
        raw = open(a.index, "rb").read()
        if a.index.endswith(".gz"):
            raw = gzip.decompress(raw)
        docs = json.loads(raw.decode("utf-8"))["docs"]
        bm25 = BM25(docs)
    rows, passed = [], {}
    for n, item in enumerate(items):
        passages = None
        if item["kind"] == "search" and bm25 is not None:
            passages = page_passages(bm25, docs, item["question"], a.passages)
        torch.manual_seed(n)
        reply, _ = generate.chat_reply(model, tok, "", user_text(item, passages), max_tokens=a.max_tokens,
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
        rows.append({"kind": item["kind"], "question": item["question"], "reply": reply, "pass": ok,
                     **({"sources": [p["title"] for p in passages]} if passages else {})})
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
