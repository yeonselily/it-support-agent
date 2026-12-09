"""Lambda entry point: an IT support agent with 4 tools.

Flow for one request (POST /ask {"question": "..."}):
  1. Send the question + tool descriptions to Gemini.
  2. If Gemini asks to call a tool, run it and send the result back.
  3. Repeat until Gemini answers in plain text (max 5 rounds).
"""
import json

from gemini import GeminiClient
from retrieval import normalize, top_k
from store import KnowledgeBase, TicketStore

MAX_STEPS = 5

SYSTEM_PROMPT = """You are an IT support agent for a company helpdesk.
Rules:
- For any technical question, call search_kb first. Answer ONLY from the articles it returns.
- Cite the articles you used by id in square brackets, e.g. [kb-0042].
- If no article is relevant, say so plainly. Do not invent steps.
- Use get_article when a snippet is too short to answer fully.
- Only call create_ticket if the user explicitly asks for a ticket or says the problem is still not fixed.
- After create_ticket, always tell the user the new ticket id and its priority.
- Use get_ticket when the user gives a ticket id like TCK-1A2B3C4D.
- Keep answers short: a one-line diagnosis, then numbered steps."""

# Tool descriptions Gemini reads to decide which function to call.
TOOLS = [
    {
        "name": "search_kb",
        "description": "Search the IT knowledge base. Returns the 3 most relevant articles with snippets.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What to search for, in plain words."}},
            "required": ["query"]},
    },
    {
        "name": "get_article",
        "description": "Get the full text of one knowledge-base article by id.",
        "parameters": {"type": "object", "properties": {
            "doc_id": {"type": "string"}}, "required": ["doc_id"]},
    },
    {
        "name": "get_ticket",
        "description": "Look up an existing support ticket by id.",
        "parameters": {"type": "object", "properties": {
            "ticket_id": {"type": "string"}}, "required": ["ticket_id"]},
    },
    {
        "name": "create_ticket",
        "description": "Open a new support ticket for a human technician.",
        "parameters": {"type": "object", "properties": {
            "summary": {"type": "string", "description": "One or two sentences describing the problem."},
            "category": {"type": "string", "description": "e.g. network, email, hardware, account, software"},
            "priority": {"type": "string", "enum": ["low", "medium", "high"]}},
            "required": ["summary"]},
    },
]


class Agent:
    def __init__(self, gemini, kb, tickets):
        self.gemini, self.kb, self.tickets = gemini, kb, tickets

    def search(self, query, k=3):
        qvec = normalize(self.gemini.embed([query], "RETRIEVAL_QUERY")[0])
        return top_k(qvec, self.kb.all_docs(), k)

    def run_tool(self, name, args):
        if name == "search_kb":
            hits = self.search(args["query"])
            return [{k: h[k] for k in ("doc_id", "title", "snippet", "score")} for h in hits]
        if name == "get_article":
            return self.kb.get_article(args["doc_id"]) or {"error": "article not found"}
        if name == "get_ticket":
            return self.tickets.get(args["ticket_id"]) or {"error": "ticket not found"}
        if name == "create_ticket":
            return self.tickets.create(args["summary"], args.get("category", "general"), args.get("priority", "medium"))
        return {"error": f"unknown tool {name}"}

    def ask(self, question):
        contents = [{"role": "user", "parts": [{"text": question}]}]
        trace, sources = [], []
        for _ in range(MAX_STEPS):
            reply = self.gemini.generate(contents, SYSTEM_PROMPT, TOOLS)
            # Send the model's reply back unchanged on the next turn (newer Gemini
            # models attach "thought signatures" to function calls that must be kept).
            contents.append(reply)
            calls = [p["functionCall"] for p in reply.get("parts", []) if "functionCall" in p]
            if not calls:
                answer = "".join(p.get("text", "") for p in reply.get("parts", [])).strip()
                return {"answer": answer, "sources": sources, "tool_calls": trace}
            results = []
            for call in calls:
                args = call.get("args", {}) or {}
                result = self.run_tool(call["name"], args)
                trace.append({"tool": call["name"], "args": args})
                if call["name"] == "search_kb":
                    sources += [r["doc_id"] for r in result if r["doc_id"] not in sources]
                fr = {"name": call["name"], "response": {"result": result}}
                if "id" in call:
                    fr["id"] = call["id"]
                results.append({"functionResponse": fr})
            contents.append({"role": "user", "parts": results})
        return {"answer": "Sorry, I couldn't finish that request. Please try rephrasing or ask me to open a ticket.",
                "sources": sources, "tool_calls": trace}


_agent = None  # created once per Lambda container and reused on warm starts


def handler(event, context):
    global _agent
    try:
        body = json.loads(event.get("body") or "{}")
    except json.JSONDecodeError:
        return _response(400, {"error": "body must be JSON"})
    question = (body.get("question") or "").strip()
    if not question or len(question) > 2000:
        return _response(400, {"error": "question is required (max 2000 characters)"})
    if _agent is None:
        _agent = Agent(GeminiClient(), KnowledgeBase(), TicketStore())
    try:
        return _response(200, _agent.ask(question))
    except Exception as e:  # keep internals out of the client response; details go to CloudWatch logs
        print(f"ERROR: {e!r}")
        return _response(502, {"error": "upstream failure, try again"})


def _response(status, payload):
    return {"statusCode": status, "headers": {"Content-Type": "application/json"},
            "body": json.dumps(payload, default=str)}
