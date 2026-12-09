"""Data access: knowledge base (DynamoDB + S3) and tickets (DynamoDB)."""
import json
import os
import uuid
from datetime import datetime, timezone

import boto3

from retrieval import unpack


class KnowledgeBase:
    """Article metadata + embeddings live in DynamoDB; full article text lives in S3."""

    def __init__(self, table_name=None, bucket=None, dynamodb=None, s3=None):
        dynamodb = dynamodb or boto3.resource("dynamodb")
        self.table = dynamodb.Table(table_name or os.environ["KB_TABLE"])
        self.bucket = bucket or os.environ["KB_BUCKET"]
        self.s3 = s3 or boto3.client("s3")
        self._cache = None

    def all_docs(self):
        """Scan every article once and keep it in memory.

        Lambda reuses the same container between requests ("warm starts"), so
        only the first request after a cold start pays for the scan.
        """
        if self._cache is None:
            items, kwargs = [], {}
            while True:
                page = self.table.scan(**kwargs)
                items.extend(page["Items"])
                if "LastEvaluatedKey" not in page:
                    break
                kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]
            self._cache = [
                {
                    "doc_id": it["doc_id"],
                    "title": it.get("title", ""),
                    "snippet": it.get("snippet", ""),
                    "embedding": unpack(it["embedding"].value if hasattr(it["embedding"], "value") else it["embedding"]),
                }
                for it in items
            ]
        return self._cache

    def get_article(self, doc_id):
        try:
            obj = self.s3.get_object(Bucket=self.bucket, Key=f"kb/{doc_id}.json")
        except self.s3.exceptions.NoSuchKey:
            return None
        return json.loads(obj["Body"].read())


class TicketStore:
    def __init__(self, table_name=None, dynamodb=None):
        dynamodb = dynamodb or boto3.resource("dynamodb")
        self.table = dynamodb.Table(table_name or os.environ["TICKETS_TABLE"])

    def create(self, summary, category="general", priority="medium"):
        ticket = {
            "ticket_id": "TCK-" + uuid.uuid4().hex[:8].upper(),
            "summary": summary[:1000],
            "category": category,
            "priority": priority if priority in ("low", "medium", "high") else "medium",
            "status": "open",
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        self.table.put_item(Item=ticket)
        return ticket

    def get(self, ticket_id):
        return self.table.get_item(Key={"ticket_id": ticket_id}).get("Item")
