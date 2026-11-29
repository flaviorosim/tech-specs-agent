"""Opt-in, document-scoped cross-encoder reranking over existing retrievers.

First stage: existing BM25/Vector/Hybrid (and EvidenceFocusedRetriever for
imported docs). Second stage: locally score query-passage pairs with FastEmbed.
No training, gold labels, Ollama calls, index writes or hidden fallbacks.
"""
from __future__ import annotations

import math
from typing import Any

DEFAULT_RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"  # Apache-2.0, ~80 MB ONNX


class FastEmbedReranker:
    """Lazy local ONNX cross-encoder; download occurs only when enabled."""

    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL) -> None:
        self.model_name = model_name
        self._encoder = None

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        if self._encoder is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            self._encoder = TextCrossEncoder(model_name=self.model_name)
        scores = [float(value) for value in self._encoder.rerank(query, passages)]
        if len(scores) != len(passages) or not all(math.isfinite(x) for x in scores):
            raise RuntimeError("Cross-encoder returned invalid relevance scores; no reranked answer produced")
        return scores


class RerankingRetriever:
    """Drop-in .search() wrapper preserving the original hit/metadata shape."""

    def __init__(self, base: Any, scorer: Any, *, pool_k: int = 20,
                 max_passage_chars: int = 1300) -> None:
        if pool_k < 2 or max_passage_chars < 200:
            raise ValueError("pool_k >= 2 and max_passage_chars >= 200 required")
        self.base = base
        self.scorer = scorer
        self.pool_k = pool_k
        self.max_passage_chars = max_passage_chars
        self.last_diagnostics: dict = {}

    def search(self, query: str, top_k: int = 5, document: str | None = None) -> list[dict]:
        if not isinstance(query, str) or not query.strip() or top_k < 1:
            raise ValueError("Nonempty query and top_k >= 1 required")
        candidates = self.base.search(query, top_k=max(top_k, self.pool_k), document=document)
        unique: list[dict] = []
        seen: set[str] = set()
        for hit in candidates:
            chunk = hit["chunk"]
            if document is not None and chunk.get("document") != document:
                continue
            cid = str(chunk["chunk_id"])
            if cid not in seen:
                seen.add(cid)
                unique.append(hit)
        if not unique:
            self.last_diagnostics = {"mode": "rerank", "pool": 0, "reranked": 0}
            return []
        # Technical datasheets can be long; cap the context per pair. The
        # original full text remains in hits/citations, not overwritten.
        passages = [str(hit["chunk"].get("content", ""))[:self.max_passage_chars]
                    for hit in unique]
        scores = self.scorer.score(query, passages)
        if len(scores) != len(unique) or any(not math.isfinite(float(s)) for s in scores):
            raise RuntimeError("Reranker failed: invalid number or value of scores")
        order = sorted(range(len(unique)), key=lambda index: (-float(scores[index]), index))
        result = []
        for rank, index in enumerate(order[:top_k], 1):
            hit = dict(unique[index])
            hit["rank"] = rank
            hit["score"] = float(scores[index])
            hit["first_stage_rank"] = index + 1
            result.append(hit)
        self.last_diagnostics = {
            "mode": "rerank", "pool": len(unique),
            "reranked": len(result),
            "model": getattr(self.scorer, "model_name", type(self.scorer).__name__),
            "top": [{"chunk_id": h["chunk"]["chunk_id"],
                     "cross_encoder_score": round(h["score"], 5),
                     "first_stage_rank": h["first_stage_rank"]} for h in result],
        }
        return result
