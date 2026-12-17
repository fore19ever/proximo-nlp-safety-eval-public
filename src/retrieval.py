"""Lexical + semantic-ready evidence retrieval for noisy symptom/support queries.

Implements:
- Text normalization (strips redaction placeholders)
- Character n-gram cosine similarity
- Normalized Levenshtein edit distance similarity
- Combined hybrid lexical score
- Optional pluggable `sentence-transformers` dense embedding retrieval
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from sentence_transformers import SentenceTransformer
    import numpy as np
    HAS_ST = True
except ImportError:
    HAS_ST = False


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"<[a-z_]+>", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def char_ngrams(text: str, n: int = 3) -> Counter:
    norm = normalize_text(text).replace(" ", "_")
    if len(norm) < n:
        return Counter([norm]) if norm else Counter()
    return Counter(norm[i : i + n] for i in range(len(norm) - n + 1))


def ngram_cosine(a: str, b: str, n: int = 3) -> float:
    ca, cb = char_ngrams(a, n), char_ngrams(b, n)
    if not ca or not cb:
        return 0.0
    common = set(ca) & set(cb)
    dot = sum(ca[k] * cb[k] for k in common)
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return float(dot / (na * nb)) if (na > 0 and nb > 0) else 0.0


def levenshtein_distance(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    if not s2:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr = [i + 1]
        for j, c2 in enumerate(s2):
            curr.append(min(prev[j + 1] + 1, curr[j] + 1, prev[j] + (c1 != c2)))
        prev = curr
    return prev[-1]


def normalized_edit_similarity(a: str, b: str) -> float:
    na, nb = normalize_text(a), normalize_text(b)
    if not na and not nb:
        return 1.0
    max_len = max(len(na), len(nb), 1)
    return 1.0 - (levenshtein_distance(na, nb) / max_len)


class HybridRetriever:
    """Ranks knowledge-base entries using char n-grams + edit similarity (and optional embeddings)."""

    def __init__(
        self,
        documents: Sequence[Dict[str, str]],
        ngram_n: int = 3,
        embedding_model_name: Optional[str] = None,
    ) -> None:
        self.documents = list(documents)
        self.ngram_n = ngram_n
        self._embedder = None
        self._doc_embs = None
        if embedding_model_name and HAS_ST:
            self._embedder = SentenceTransformer(embedding_model_name)
            texts = [f"{d['title']} {d['text']}" for d in self.documents]
            self._doc_embs = self._embedder.encode(texts, normalize_embeddings=True)

    @property
    def mode(self) -> str:
        return "lexical+sentence_embeddings" if self._embedder is not None else "char_ngram+edit_distance"

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, object]]:
        q_norm = normalize_text(query)
        q_emb = None
        if self._embedder is not None:
            q_emb = self._embedder.encode([query], normalize_embeddings=True)[0]

        scored: List[Tuple[float, Dict[str, object]]] = []
        for idx, doc in enumerate(self.documents):
            doc_text = f"{doc['title']} {doc['text']}"
            ng_sim = ngram_cosine(query, doc_text, n=self.ngram_n)
            title_edit = normalized_edit_similarity(q_norm[:64], doc["title"])
            if q_emb is not None and self._doc_embs is not None:
                sem_sim = float(np.dot(q_emb, self._doc_embs[idx]))
                score = 0.50 * sem_sim + 0.35 * ng_sim + 0.15 * title_edit
            else:
                sem_sim = None
                score = 0.78 * ng_sim + 0.22 * title_edit

            scored.append((
                score,
                {
                    "id": doc["id"],
                    "title": doc["title"],
                    "topic": doc["topic"],
                    "score": round(score, 4),
                    "ngram_sim": round(ng_sim, 4),
                    "edit_sim": round(title_edit, 4),
                    "embedding_sim": round(sem_sim, 4) if sem_sim is not None else None,
                },
            ))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:top_k]]
