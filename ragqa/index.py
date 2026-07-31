"""A from-scratch TF-IDF vector index with cosine-similarity search.

Kept dependency-free (pure Python) so the retriever runs anywhere without numpy,
scikit-learn, or a vector database. The interface (``add`` / ``search``) mirrors
what you'd swap in a dense-embedding or FAISS backend for later.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Tuple

_WORD_RE = re.compile(r"[a-z0-9']+")

_STOPWORDS = frozenset(
    """a an the and or but if then else of to in on at for with without by from
    is are was were be been being this that these those it its as into over under
    do does did has have had will would can could should what which who whom""".split()
)


def tokenize(text: str) -> List[str]:
    return [t for t in _WORD_RE.findall((text or "").lower()) if t not in _STOPWORDS]


class TfidfIndex:
    """In-memory TF-IDF index.

    Documents are added with an id and text; ``search`` returns the ids and
    cosine-similarity scores of the best matches for a query.
    """

    def __init__(self) -> None:
        self._doc_tokens: Dict[str, Counter] = {}
        self._df: Counter = Counter()
        self._idf: Dict[str, float] = {}
        self._vectors: Dict[str, Dict[str, float]] = {}
        self._norms: Dict[str, float] = {}
        self._dirty = False

    def __len__(self) -> int:
        return len(self._doc_tokens)

    def add(self, doc_id: str, text: str) -> None:
        tokens = tokenize(text)
        counts = Counter(tokens)
        self._doc_tokens[doc_id] = counts
        for term in counts:
            self._df[term] += 1
        self._dirty = True

    def _recompute(self) -> None:
        n = len(self._doc_tokens)
        # Smoothed idf keeps weights positive and finite for all terms.
        self._idf = {t: math.log((1 + n) / (1 + df)) + 1.0 for t, df in self._df.items()}
        self._vectors.clear()
        self._norms.clear()
        for doc_id, counts in self._doc_tokens.items():
            total = sum(counts.values()) or 1
            vec = {t: (c / total) * self._idf[t] for t, c in counts.items()}
            self._vectors[doc_id] = vec
            self._norms[doc_id] = math.sqrt(sum(w * w for w in vec.values())) or 1e-9
        self._dirty = False

    def _query_vector(self, query: str) -> Tuple[Dict[str, float], float]:
        counts = Counter(tokenize(query))
        total = sum(counts.values()) or 1
        vec = {
            t: (c / total) * self._idf.get(t, math.log(1 + len(self._doc_tokens)) + 1.0)
            for t, c in counts.items()
        }
        norm = math.sqrt(sum(w * w for w in vec.values())) or 1e-9
        return vec, norm

    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        if not self._doc_tokens:
            return []
        if self._dirty:
            self._recompute()
        q_vec, q_norm = self._query_vector(query)
        if not q_vec:
            return []
        scored: List[Tuple[str, float]] = []
        for doc_id, vec in self._vectors.items():
            # Dot product over the smaller vector's terms.
            small, large = (q_vec, vec) if len(q_vec) <= len(vec) else (vec, q_vec)
            dot = sum(w * large.get(t, 0.0) for t, w in small.items())
            if dot <= 0:
                continue
            score = dot / (q_norm * self._norms[doc_id])
            scored.append((doc_id, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
