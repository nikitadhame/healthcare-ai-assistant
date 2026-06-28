"""
Offline-safe embeddings module.

Priority:
  1. Load sentence-transformers model from HF_HOME baked path (if set and exists)
  2. Fall back to Feature-Hashing embedding (fully offline, numpy only)
     — deterministic, 384-dim, compatible with ChromaDB cosine search
"""

import logging
import hashlib
import os
from typing import List, Optional

import numpy as np
import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import settings

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 384  # matches all-MiniLM-L6-v2 for potential future swap

# ---------------------------------------------------------------------------
# Embedding backend
# ---------------------------------------------------------------------------

_use_sentence_transformers = False
_embedding_model = None


def _try_load_sentence_transformers():
    """Try to load sentence-transformers from a local baked-in path."""
    global _embedding_model, _use_sentence_transformers
    hf_home = os.environ.get("HF_HOME", "")
    model_name = settings.embedding_model
    slug = "models--" + model_name.replace("/", "--")
    local_path = os.path.join(hf_home, "hub", slug, "snapshots", "main") if hf_home else ""

    if local_path and os.path.isdir(local_path):
        # Check that the model weights file actually exists (not just config)
        has_weights = any(
            f in os.listdir(local_path)
            for f in ["model.safetensors", "pytorch_model.bin"]
        )
        if has_weights:
            try:
                from sentence_transformers import SentenceTransformer
                logger.info("Loading sentence-transformers model from: %s", local_path)
                _embedding_model = SentenceTransformer(local_path)
                _use_sentence_transformers = True
                logger.info("sentence-transformers model loaded successfully")
                return True
            except Exception as e:
                logger.warning("Failed to load sentence-transformers: %s", e)
    return False


def _hash_embed(text: str) -> np.ndarray:
    """
    Deterministic feature-hashing embedding (no model required).
    Uses MD5 of each token to scatter weights into a fixed-dim vector.
    """
    vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    tokens = text.lower().split()
    if not tokens:
        return vec
    for token in tokens:
        digest = hashlib.md5(token.encode()).digest()
        for i in range(0, len(digest) - 1, 2):
            idx = int.from_bytes(digest[i:i+2], "big") % EMBEDDING_DIM
            sign = 1 if digest[i] & 1 else -1
            vec[idx] += sign
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Return embedding vectors for a list of texts."""
    global _use_sentence_transformers, _embedding_model

    # One-time init
    if _embedding_model is None and not _use_sentence_transformers:
        loaded = _try_load_sentence_transformers()
        if not loaded:
            logger.warning(
                "sentence-transformers model not available — using feature-hashing "
                "embeddings (BM25 will provide primary retrieval quality)"
            )

    if _use_sentence_transformers and _embedding_model is not None:
        return _embedding_model.encode(texts, show_progress_bar=False).tolist()

    # Offline fallback: hash-based embeddings
    return [_hash_embed(t).tolist() for t in texts]


# ---------------------------------------------------------------------------
# ChromaDB client
# ---------------------------------------------------------------------------

_chroma_client: Optional[chromadb.PersistentClient] = None
_chroma_collection: Optional[object] = None


def get_chroma_client() -> chromadb.PersistentClient:
    global _chroma_client
    if _chroma_client is None:
        logger.info("Connecting to ChromaDB at: %s", settings.chroma_persist_dir)
        _chroma_client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
    return _chroma_client


def get_collection():
    global _chroma_collection
    if _chroma_collection is None:
        client = get_chroma_client()
        _chroma_collection = client.get_or_create_collection(
            name=settings.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )
    return _chroma_collection


def collection_count() -> int:
    return get_collection().count()
