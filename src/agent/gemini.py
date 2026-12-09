"""Tiny Gemini REST client using only the standard library.

No third-party packages means the Lambda deploys as plain source code with no
build step or layers.
"""
import json
import os
import time
import urllib.error
import urllib.request

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"


class GeminiError(Exception):
    pass


class GeminiClient:
    def __init__(self, api_key=None, chat_model=None, embed_model=None, dims=None):
        self.api_key = api_key or os.environ["GEMINI_API_KEY"]
        # Model names change over time, so they are configurable.
        self.chat_model = chat_model or os.environ.get("GEMINI_CHAT_MODEL", "gemini-3.5-flash")
        self.embed_model = embed_model or os.environ.get("GEMINI_EMBED_MODEL", "gemini-embedding-001")
        self.dims = int(dims or os.environ.get("EMBED_DIMS", "768"))

    def _post(self, path, body, retries=4):
        """POST JSON to Gemini, retrying on rate limits (429) and server errors."""
        req = urllib.request.Request(
            f"{BASE_URL}/{path}",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
        )
        for attempt in range(retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=25) as resp:
                    return json.loads(resp.read())
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 503) and attempt < retries:
                    time.sleep(2 ** attempt)  # exponential backoff: 1, 2, 4, 8 s
                    continue
                raise GeminiError(f"Gemini {e.code}: {e.read().decode()[:500]}") from e

    def generate(self, contents, system_instruction, tools):
        """One model turn. Returns the model's content dict (text and/or function calls)."""
        body = {
            "system_instruction": {"parts": [{"text": system_instruction}]},
            "contents": contents,
        }
        if tools:
            body["tools"] = [{"function_declarations": tools}]
        data = self._post(f"{self.chat_model}:generateContent", body)
        try:
            return data["candidates"][0]["content"]
        except (KeyError, IndexError) as e:
            raise GeminiError(f"Unexpected response: {json.dumps(data)[:500]}") from e

    def embed(self, texts, task_type, batch_size=100, pause=0):
        """Embed a list of texts.

        task_type is RETRIEVAL_DOCUMENT for knowledge-base articles and
        RETRIEVAL_QUERY for user questions; the model tunes each side differently.

        pause: seconds to wait between batches. The free tier counts every text
        in a batch as one request (limit 100 per minute), so bulk loads must pace.
        """
        vectors = []
        for i in range(0, len(texts), batch_size):
            if i and pause:
                print(f"  embedded {i}/{len(texts)}; waiting {pause}s for the per-minute quota...")
                time.sleep(pause)
            batch = texts[i:i + batch_size]
            body = {"requests": [
                {
                    "model": f"models/{self.embed_model}",
                    "content": {"parts": [{"text": t}]},
                    "taskType": task_type,
                    "outputDimensionality": self.dims,
                }
                for t in batch
            ]}
            data = self._post(f"{self.embed_model}:batchEmbedContents", body)
            vectors.extend(e["values"] for e in data["embeddings"])
        return vectors