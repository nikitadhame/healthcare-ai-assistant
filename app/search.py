"""
Hybrid search: dense vector retrieval (ChromaDB) + BM25 keyword search.

Neither approach is perfect on its own:
- Pure vector search can miss exact keyword matches (e.g. drug names, codes)
- Pure BM25 misses semantic paraphrasing (e.g. "renew" vs "refill")

Combining them with a weighted score catches both.
"""

import logging
import math
from typing import Any

from rank_bm25 import BM25Okapi

from app.embeddings import embed_texts, get_collection

logger = logging.getLogger(__name__)

# Weight split between the two signals.
# Tune these based on your RAGAS evaluation results.
VECTOR_WEIGHT = 0.6
BM25_WEIGHT   = 0.4

_bm25_index: BM25Okapi | None = None
_bm25_corpus: list[dict]      = []   # [{text, document, chunk_index}, ...]


def _build_bm25_index():
    """Pull all stored chunks out of ChromaDB and build a BM25 index over them."""
    global _bm25_index, _bm25_corpus

    collection = get_collection()
    if collection.count() == 0:
        return

    results = collection.get(include=["documents", "metadatas"])
    docs  = results["documents"]
    metas = results["metadatas"]

    _bm25_corpus = [
        {"text": d, "document": m.get("source", "unknown"), "chunk_index": m.get("chunk_index", "?")}
        for d, m in zip(docs, metas)
    ]

    tokenised = [entry["text"].lower().split() for entry in _bm25_corpus]
    _bm25_index = BM25Okapi(tokenised)
    logger.info("BM25 index built over %d chunks", len(_bm25_corpus))


def rebuild_bm25():
    """Call this after ingestion so the BM25 index stays in sync."""
    global _bm25_index, _bm25_corpus
    _bm25_index = None
    _bm25_corpus = []
    _build_bm25_index()


def hybrid_search(question: str, n_results: int = 5) -> list[dict[str, Any]]:
    """
    Return top-n chunks ranked by a weighted combination of:
      - cosine similarity from ChromaDB (vector score)
      - BM25 term-frequency score (keyword score)
    """
    collection = get_collection()
    if collection.count() == 0:
        return []

    # ── 1. Vector retrieval ───────────────────────────────────────────────────
    k = min(n_results * 3, collection.count())   # over-fetch for re-ranking
    query_emb = embed_texts([question])[0]
    vec_results = collection.query(
        query_embeddings=[query_emb],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    vec_docs   = vec_results["documents"][0]
    vec_metas  = vec_results["metadatas"][0]
    vec_dists  = vec_results["distances"][0]

    # Convert cosine distance → similarity score in [0, 1]
    vec_scores = [max(0.0, 1.0 - d) for d in vec_dists]

    # ── 2. BM25 retrieval ─────────────────────────────────────────────────────
    if _bm25_index is None:
        _build_bm25_index()

    bm25_scores_raw: list[float] = []
    if _bm25_index is not None:
        bm25_scores_raw = _bm25_index.get_scores(question.lower().split()).tolist()

        # Normalise BM25 scores to [0, 1]
        max_bm25 = max(bm25_scores_raw) if bm25_scores_raw else 1.0
        if max_bm25 == 0:
            max_bm25 = 1.0
        bm25_scores_norm = [s / max_bm25 for s in bm25_scores_raw]
    else:
        bm25_scores_norm = [0.0] * len(_bm25_corpus)

    # ── 3. Build a merged score for every candidate chunk ────────────────────
    candidates: dict[str, dict] = {}

    for doc, meta, v_score in zip(vec_docs, vec_metas, vec_scores):
        key = doc[:120]   # use first 120 chars as dedup key
        candidates[key] = {
            "text":       doc,
            "document":   meta.get("source", "unknown"),
            "vec_score":  v_score,
            "bm25_score": 0.0,
        }

    for entry, b_score in zip(_bm25_corpus, bm25_scores_norm):
        key = entry["text"][:120]
        if key in candidates:
            candidates[key]["bm25_score"] = b_score
        else:
            # chunk was not in top-k vector results but BM25 thinks it's relevant
            if b_score > 0.15:      # only include if meaningfully relevant
                candidates[key] = {
                    "text":       entry["text"],
                    "document":   entry["document"],
                    "vec_score":  0.0,
                    "bm25_score": b_score,
                }

    # ── 4. Final weighted score ───────────────────────────────────────────────
    ranked = sorted(
        candidates.values(),
        key=lambda x: VECTOR_WEIGHT * x["vec_score"] + BM25_WEIGHT * x["bm25_score"],
        reverse=True,
    )

    return [
        {
            "document": c["document"],
            "chunk":    c["text"],
            "distance": round(1.0 - c["vec_score"], 4),   # back to distance for confidence calc
        }
        for c in ranked[:n_results]
    ]
