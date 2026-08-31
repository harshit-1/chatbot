"""
retrieval.py
------------
The "R" in RAG. Given a user question, find the most relevant documents
from the knowledge base (schema descriptions, business terms, and few-shot
examples) so they can be stuffed into the LLM prompt.

In production this project almost certainly used real embeddings (Bedrock
embedding models + a vector store) and cosine similarity over dense
vectors. To keep this runnable with zero external dependencies/API keys,
we implement the SAME core idea — turn text into vectors, measure
similarity, return the closest matches — using simple bag-of-words vectors
instead of learned embeddings.

Swap point: replace `_vectorize` and `_cosine_similarity` with calls to a
real embedding model (e.g. Bedrock Titan Embeddings) and a real vector
store (FAISS / OpenSearch) and everything downstream stays the same,
because the function signature of `retrieve()` doesn't change.
"""

import math
import re
from collections import Counter

from knowledge_base import all_documents

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Bag-of-words similarity has a well-known weakness: generic question words
# ("what", "is", "the") overlap across totally unrelated questions and can
# inflate the similarity score enough to fool a naive threshold. A real
# embedding model handles this because it encodes *meaning*, not just
# surface word overlap — but since we're using plain word counts here, we
# filter obvious stopwords out so the comparison is driven by content
# words instead. This is exactly the kind of failure mode a guardrail in
# production needs to be tested against.
_STOPWORDS = {
    "what", "is", "are", "the", "a", "an", "of", "in", "for", "to", "on",
    "like", "today", "does", "do", "did", "was", "were", "be", "been",
}


def _tokenize(text: str):
    tokens = _TOKEN_RE.findall(text.lower())
    return [t for t in tokens if t not in _STOPWORDS]


def _vectorize(text: str) -> Counter:
    return Counter(_tokenize(text))


def _cosine_similarity(a: Counter, b: Counter) -> float:
    common = set(a) & set(b)
    dot = sum(a[t] * b[t] for t in common)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class Retriever:
    def __init__(self):
        self.documents = all_documents()
        self._vectors = [_vectorize(d["text"]) for d in self.documents]

    def retrieve(self, query: str, top_k: int = 4):
        """Return the top_k documents most similar to the query."""
        q_vec = _vectorize(query)
        scored = [
            (doc, _cosine_similarity(q_vec, vec))
            for doc, vec in zip(self.documents, self._vectors)
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [doc for doc, score in scored[:top_k] if score > 0]

    def best_few_shot_match(self, query: str):
        """Retrieve, then narrow to the single best-matching few-shot example.

        This doubles as the signal the guardrail uses: if nothing scores
        above a minimum threshold, the question is treated as out of scope.
        """
        q_vec = _vectorize(query)
        best_doc, best_score = None, 0.0
        for doc, vec in zip(self.documents, self._vectors):
            if doc["kind"] != "few_shot":
                continue
            score = _cosine_similarity(q_vec, vec)
            if score > best_score:
                best_doc, best_score = doc, score
        return best_doc, best_score
