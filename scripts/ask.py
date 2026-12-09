"""Ask the deployed agent a question from the command line.

    export API_URL=...   # ApiUrl from the sam deploy Outputs
    export API_KEY=...   # see README, "Get your API key"
    python scripts/ask.py "My laptop won't connect to the office Wi-Fi"
"""
import json
import os
import sys
import urllib.request

question = " ".join(sys.argv[1:]) or "How do I reset my password?"
req = urllib.request.Request(
    os.environ["API_URL"],
    data=json.dumps({"question": question}).encode(),
    headers={"Content-Type": "application/json", "x-api-key": os.environ["API_KEY"]},
)
with urllib.request.urlopen(req, timeout=30) as resp:
    out = json.loads(resp.read())
print(out.get("answer", out))
print("\nsources:", out.get("sources"))
print("tools used:", [t["tool"] for t in out.get("tool_calls", [])])
