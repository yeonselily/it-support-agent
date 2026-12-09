"""Draft 20 test questions, one per randomly chosen article.

    python scripts/make_eval_set.py --n 20

Gemini writes a question a real employee might ask that the article answers,
WITHOUT copying the article title. The answer key is the article's doc_id.

IMPORTANT: open eval/questions.jsonl afterwards and read every question.
Rewrite any that are too easy (copy the title) or unanswerable. Reviewing the
set yourself is what makes the accuracy number trustworthy.

Design: this script is RESUMABLE (checkpointing). It keeps questions already in
the output file and only writes the missing ones, so a crash or rate-limit error
never wastes finished work or API quota. Running it again when the file is full
does nothing (idempotent). To start over, run with --fresh.
"""
import argparse   # reads command-line options like --n 20
import json       # each line of the output file is one JSON object
import os         # file paths, environment variables, "does this file exist?"
import random     # shuffle articles to pick a random sample
import sys        # lets us import our own modules from src/agent
import time       # sleep between calls to respect the free-tier rate limit

# Make the agent's modules (gemini.py, etc.) importable from this script folder.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "agent"))
import boto3  # noqa: E402  - AWS SDK for Python (talks to DynamoDB)

from gemini import GeminiClient  # noqa: E402  - our small Gemini REST client

# Instructions sent to Gemini for each article. {title} and {text} get filled in.
# Asking for "everyday words" and "do not reuse the title" keeps questions realistic,
# so the test measures real search ability instead of simple word matching.
PROMPT = """Here is an IT knowledge-base article.

TITLE: {title}
TEXT: {text}

Write ONE short question (under 25 words) that an employee with this problem would type
into a helpdesk chat. Describe the symptom in everyday words. Do not reuse the title's
wording. Reply with the question only."""


def main():
    # ---- 1. Read options --------------------------------------------------------
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)                      # how many questions in total
    ap.add_argument("--seed", type=int, default=7)                    # same seed = same random articles
    ap.add_argument("--table", default=os.environ.get("KB_TABLE"))    # DynamoDB knowledge-base table
    ap.add_argument("--out", default="eval/questions.jsonl")          # where questions are saved
    ap.add_argument("--fresh", action="store_true")                   # back up saved questions and start over
    a = ap.parse_args()

    # ---- 2. Load articles and shuffle them reproducibly ------------------------
    # Only fetch the fields we need (not the embeddings) to keep the scan small.
    items = boto3.resource("dynamodb").Table(a.table).scan(ProjectionExpression="doc_id, title, snippet")["Items"]
    # DynamoDB doesn't promise an order, so sort first; then the seeded shuffle
    # gives the same random order every run.
    items.sort(key=lambda it: it["doc_id"])
    random.Random(a.seed).shuffle(items)

    # ---- 3. Checkpointing: keep what's already done ----------------------------
    if a.fresh and os.path.exists(a.out):
        os.replace(a.out, a.out + ".bak")  # --fresh: keep a backup copy, then start a new file
        print(f"--fresh: moved old questions to {a.out}.bak")
    existing = []
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as f:
            existing = [json.loads(line) for line in f if line.strip()]
    # Article IDs that already have a question.
    done = {q["expected_doc_id"] for q in existing}
    # Skip finished articles, then take only as many as still needed (e.g. 20 - 12 = 8).
    # max(0, ...) means "never negative": if the file is already full, write nothing.
    todo = [it for it in items if it["doc_id"] not in done][:max(0, a.n - len(existing))]
    print(f"{len(existing)} questions already saved; writing {len(todo)} more")

    # ---- 4. Ask Gemini for one question per article ----------------------------
    gemini = GeminiClient()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)  # create eval/ if missing
    # "a" = append: add to the end of the file instead of erasing it ("w" would erase).
    with open(a.out, "a", encoding="utf-8") as f:
        for it in todo:
            time.sleep(5)  # free tier: ~15 requests/minute on lite models, so pace the calls
            content = gemini.generate(
                [{"role": "user", "parts": [{"text": PROMPT.format(title=it["title"], text=it["snippet"])}]}],
                "You write realistic test questions for a search system.",
                [],  # no tools needed here, just plain text
            )
            # The reply can come in several text parts; join them into one string.
            q = "".join(p.get("text", "") for p in content.get("parts", [])).strip()
            # Save the question with its answer key (the article it came from).
            f.write(json.dumps({"question": q, "expected_doc_id": it["doc_id"]}) + "\n")
            f.flush()  # write to disk now, so a crash keeps every finished question
            print(f"{it['doc_id']}: {q}")
    print(f"\nWrote {a.out}. Now review and edit the questions by hand.")


if __name__ == "__main__":
    main()  # run only when executed directly, not when imported by tests