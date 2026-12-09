"""Vector math for retrieval.

We store each document's embedding in DynamoDB as raw float32 bytes and do
the similarity search in plain Python. For a few hundred documents this is
fast (well under 50 ms) and avoids running a separate vector database.
"""
import math
from array import array


def normalize(vec):
    """Scale a vector to length 1, so a dot product equals cosine similarity."""
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def pack(vec):
    """List of floats -> compact float32 bytes (4 bytes per number)."""
    return array("f", vec).tobytes()


def unpack(blob):
    """float32 bytes from DynamoDB -> list of floats."""
    a = array("f")
    a.frombytes(bytes(blob))
    return a.tolist()


def top_k(query_vec, docs, k=3):
    """Return the k docs most similar to the query.

    query_vec: normalized list of floats
    docs: list of dicts with an "embedding" key (normalized list of floats)
    """
    scored = []
    for d in docs:
        score = sum(q * x for q, x in zip(query_vec, d["embedding"]))
        scored.append((score, d))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [dict(d, score=round(s, 4)) for s, d in scored[:k]]
