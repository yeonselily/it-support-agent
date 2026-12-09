"""Measure retrieval quality on the test questions.

    python scripts/eval_retrieval.py

Metrics:
  top-1 accuracy: the right article ranked first
  top-3 accuracy: the right article is in the 3 results the agent sees
  MRR (mean reciprocal rank): 1/rank of the right article, averaged (1.0 is perfect)
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "agent"))
from app import Agent  # noqa: E402
from gemini import GeminiClient  # noqa: E402
from store import KnowledgeBase  # noqa: E402


def evaluate(agent, questions, k=3):
    rows, hit1, hit3, rr = [], 0, 0, 0.0
    for q in questions:
        ranked = [h["doc_id"] for h in agent.search(q["question"], k=10)]
        rank = ranked.index(q["expected_doc_id"]) + 1 if q["expected_doc_id"] in ranked else None
        hit1 += rank == 1
        hit3 += rank is not None and rank <= k
        rr += 1 / rank if rank else 0
        rows.append({**q, "rank": rank, "top3": ranked[:k]})
    n = len(questions)
    return {"n": n, "top1": hit1 / n, "top3": hit3 / n, "mrr": rr / n, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="eval/questions.jsonl")
    ap.add_argument("--out", default="eval/results.json")
    a = ap.parse_args()
    with open(a.questions, encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    agent = Agent(GeminiClient(), KnowledgeBase(bucket=os.environ.get("KB_BUCKET", "unused")), tickets=None)
    res = evaluate(agent, questions)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    for r in res["rows"]:
        mark = "OK  " if r["rank"] and r["rank"] <= 3 else "MISS"
        print(f"{mark} rank={r['rank']}  {r['question'][:70]}")
    print(f"\nTop-1: {res['top1']:.0%}  Top-3: {res['top3']:.0%}  MRR: {res['mrr']:.2f}  (n={res['n']})")


if __name__ == "__main__":
    main()
