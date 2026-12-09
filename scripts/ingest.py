"""Load knowledge-base articles into S3 + DynamoDB with embeddings.

Run on your own computer after `sam deploy`:

    python scripts/ingest.py data/kb.jsonl --limit 200

Input: a .jsonl or .csv file. By default each row needs "id", "title", "text".
Different column names? Map them, e.g.:
    python scripts/ingest.py tickets.csv --id-col ticket_id --title-col subject --text-cols body,resolution
"""
import argparse
import csv
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "agent"))
import boto3  # noqa: E402

from gemini import GeminiClient  # noqa: E402
from retrieval import normalize, pack  # noqa: E402

SNIPPET_CHARS = 1500   # what search_kb returns to the model
EMBED_CHARS = 6000     # embedding model input limit is ~2k tokens


def read_rows(path):
    if path.endswith(".jsonl"):
        rows, bad = [], 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    bad += 1  # skip malformed lines instead of crashing
        if bad:
            print(f"Skipped {bad} malformed lines")
        return rows
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def norm(text):
    """Lowercase + collapse spaces/punctuation so near-identical rows match."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--id-col", default="id")
    ap.add_argument("--title-col", default="title")
    ap.add_argument("--text-cols", default="text", help="comma-separated; joined with blank lines")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42, help="random sample seed (same seed = same articles)")
    ap.add_argument("--table", default=os.environ.get("KB_TABLE"))
    ap.add_argument("--bucket", default=os.environ.get("KB_BUCKET"))
    a = ap.parse_args()
    if not (a.table and a.bucket):
        sys.exit("Set KB_TABLE and KB_BUCKET (values from the sam deploy Outputs).")

    rows = read_rows(a.path)
    cols = a.text_cols.split(",")
    docs, seen = [], set()
    for i, row in enumerate(rows):
        text = "\n\n".join(str(row.get(c, "")).strip() for c in cols if row.get(c))
        if not text:
            continue
        # No title column? Use the start of the first text field (e.g. the problem description).
        title = str(row.get(a.title_col) or row.get(cols[0]) or "").strip()[:120]
        key = norm(title)
        if key in seen:  # drop duplicate problems so each question has one right answer
            continue
        seen.add(key)
        raw_id = str(row.get(a.id_col) or f"{i:05d}")
        docs.append({"doc_id": f"kb-{raw_id}", "title": title, "text": text})
    print(f"{len(rows)} rows -> {len(docs)} unique articles")
    random.Random(a.seed).shuffle(docs)  # random sample, not just the first rows of the file
    docs = docs[:a.limit]
    print(f"Embedding {len(docs)} articles...")

    gemini = GeminiClient()
    # Free tier: 100 embedding requests per minute, so send 90 at a time and wait a minute between batches.
    vectors = gemini.embed([f"{d['title']}\n{d['text'][:EMBED_CHARS]}" for d in docs], "RETRIEVAL_DOCUMENT",
                           batch_size=90, pause=65)
    
    s3 = boto3.client("s3")
    table = boto3.resource("dynamodb").Table(a.table)
    with table.batch_writer() as batch:
        for d, vec in zip(docs, vectors):
            s3.put_object(Bucket=a.bucket, Key=f"kb/{d['doc_id']}.json",
                          Body=json.dumps(d).encode(), ContentType="application/json")
            batch.put_item(Item={
                "doc_id": d["doc_id"],
                "title": d["title"],
                "snippet": d["text"][:SNIPPET_CHARS],
                "embedding": pack(normalize(vec)),  # 768 floats -> 3 KB of binary
            })
    print(f"Done: {len(docs)} articles in s3://{a.bucket}/kb/ and DynamoDB table {a.table}")


if __name__ == "__main__":
    main()