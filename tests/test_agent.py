"""Offline tests: fake Gemini + moto (in-memory AWS). No network or AWS account needed.

    pip install -r requirements-dev.txt && pytest -q
"""
import json
import os
import sys

import boto3
import pytest
from moto import mock_aws

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "agent"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import app  # noqa: E402
from eval_retrieval import evaluate  # noqa: E402
from retrieval import normalize, pack, top_k, unpack  # noqa: E402
from store import KnowledgeBase, TicketStore  # noqa: E402

VOCAB = ["password", "wifi", "vpn", "printer", "outlook", "slow"]


def fake_vec(text):
    """Bag-of-words 'embedding' so similar texts get similar vectors."""
    t = text.lower().replace("-", "")
    return [float(t.count(w)) + 0.01 for w in VOCAB]


class FakeGemini:
    """Scripted model: first turn calls a tool, second turn answers."""
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def embed(self, texts, task_type, **kwargs):
        return [fake_vec(t) for t in texts]

    def generate(self, contents, system, tools):
        self.calls.append(contents[:])
        return self.script.pop(0)


@pytest.fixture
def aws():
    with mock_aws():
        os.environ["AWS_DEFAULT_REGION"] = "us-west-2"
        ddb = boto3.resource("dynamodb")
        for name, key in (("kb", "doc_id"), ("tickets", "ticket_id")):
            ddb.create_table(TableName=name, BillingMode="PAY_PER_REQUEST",
                             AttributeDefinitions=[{"AttributeName": key, "AttributeType": "S"}],
                             KeySchema=[{"AttributeName": key, "KeyType": "HASH"}])
        s3 = boto3.client("s3")
        s3.create_bucket(Bucket="kb-bucket", CreateBucketConfiguration={"LocationConstraint": "us-west-2"})
        docs = [("kb-1", "Reset password", "forgot password reset password"),
                ("kb-2", "Wi-Fi", "wifi will not connect wifi"),
                ("kb-3", "Printer", "printer offline printer queue")]
        for doc_id, title, text in docs:
            ddb.Table("kb").put_item(Item={"doc_id": doc_id, "title": title, "snippet": text,
                                           "embedding": pack(normalize(fake_vec(text)))})
            s3.put_object(Bucket="kb-bucket", Key=f"kb/{doc_id}.json",
                          Body=json.dumps({"doc_id": doc_id, "title": title, "text": text}))
        yield KnowledgeBase("kb", "kb-bucket", ddb, s3), TicketStore("tickets", ddb)


def test_pack_roundtrip_and_ranking():
    v = normalize([3.0, 4.0])
    assert unpack(pack(v)) == pytest.approx(v, rel=1e-6)
    docs = [{"doc_id": "a", "embedding": normalize([1, 0])}, {"doc_id": "b", "embedding": normalize([0, 1])}]
    assert [d["doc_id"] for d in top_k(normalize([0.1, 1]), docs, 2)] == ["b", "a"]


def test_search_finds_right_article(aws):
    kb, tickets = aws
    agent = app.Agent(FakeGemini([]), kb, tickets)
    assert agent.search("my wifi keeps dropping")[0]["doc_id"] == "kb-2"


def test_agent_tool_loop_and_sources(aws):
    kb, tickets = aws
    gem = FakeGemini([
        {"role": "model", "parts": [{"functionCall": {"name": "search_kb", "args": {"query": "printer offline"}},
                                     "thoughtSignature": "sig123"}]},
        {"role": "model", "parts": [{"text": "Restart the printer [kb-3]."}]},
    ])
    out = app.Agent(gem, kb, tickets).ask("printer says offline")
    assert out["answer"] == "Restart the printer [kb-3]."
    assert out["sources"][0] == "kb-3"
    assert out["tool_calls"] == [{"tool": "search_kb", "args": {"query": "printer offline"}}]
    second_turn = gem.calls[1]
    assert second_turn[1]["parts"][0]["thoughtSignature"] == "sig123"  # model turn sent back unchanged
    assert second_turn[2]["parts"][0]["functionResponse"]["name"] == "search_kb"


def test_create_then_get_ticket(aws):
    kb, tickets = aws
    agent = app.Agent(FakeGemini([]), kb, tickets)
    t = agent.run_tool("create_ticket", {"summary": "VPN error 809", "priority": "urgent"})
    assert t["ticket_id"].startswith("TCK-") and t["priority"] == "medium"  # invalid priority falls back
    assert agent.run_tool("get_ticket", {"ticket_id": t["ticket_id"]})["summary"] == "VPN error 809"
    assert agent.run_tool("get_article", {"doc_id": "kb-1"})["title"] == "Reset password"
    assert "error" in agent.run_tool("get_article", {"doc_id": "nope"})


def test_eval_metrics(aws):
    kb, tickets = aws
    agent = app.Agent(FakeGemini([]), kb, tickets)
    res = evaluate(agent, [{"question": "forgot my password", "expected_doc_id": "kb-1"},
                           {"question": "printer queue stuck", "expected_doc_id": "kb-3"},
                           {"question": "printer offline", "expected_doc_id": "kb-1"}])  # deliberate miss
    assert res["top1"] == pytest.approx(2 / 3) and res["n"] == 3


def test_handler_validates_input(monkeypatch):
    assert app.handler({"body": "not json"}, None)["statusCode"] == 400
    assert app.handler({"body": json.dumps({"question": ""})}, None)["statusCode"] == 400


def test_ingest_sample_file(aws, monkeypatch):
    import ingest
    monkeypatch.setattr(ingest, "GeminiClient", lambda: FakeGemini([]))
    monkeypatch.setattr(sys, "argv", ["ingest.py", os.path.join(os.path.dirname(__file__), "..", "data", "sample_kb.jsonl"),
                                      "--table", "kb", "--bucket", "kb-bucket"])
    ingest.main()
    kb = KnowledgeBase("kb", "kb-bucket", boto3.resource("dynamodb"), boto3.client("s3"))
    ids = {d["doc_id"] for d in kb.all_docs()}
    assert {"kb-0001", "kb-0008"} <= ids and len(ids) == 3 + 8
    assert kb.get_article("kb-0003")["title"] == "VPN will not connect"
