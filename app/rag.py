"""
RAG pipeline: ingest → retrieve (hybrid) → generate.

Changes from v1:
  - retrieve_chunks() now calls hybrid_search() instead of pure vector search
  - answer_with_rag() pulls conversation history from memory and prepends it
  - ingest_documents() calls rebuild_bm25() so the keyword index stays in sync
"""

import logging
import os
import uuid
from typing import Any

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

from app.config import settings
from app.embeddings import embed_texts, get_collection, collection_count
from app.llm import generate_answer
from app.search import hybrid_search, rebuild_bm25
from app.memory import get_session

logger = logging.getLogger(__name__)

NOT_FOUND_PHRASE = "I could not find this information in the provided documents."

SYSTEM_PROMPT = """\
You are a professional healthcare AI assistant. Answer questions strictly from the \
document context provided below.

Rules:
1. Use ONLY the provided context — no outside knowledge.
2. If the answer is not in the context, respond with exactly:
   "I could not find this information in the provided documents."
3. Do not provide medical diagnoses or prescribe treatments.
4. Be clear, factual, and professional.
5. Never guess or speculate.
6. If context partially covers the question, share what is available and note the gap.

{history_block}\
Context:
{retrieved_chunks}

Question: {user_question}

Answer:\
"""


# ── Ingestion ─────────────────────────────────────────────────────────────────

def ingest_documents() -> dict[str, Any]:
    loader = DirectoryLoader(
        settings.data_dir,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=False,
    )
    docs = loader.load()
    if not docs:
        return {"status": "no_documents_found", "documents_ingested": 0, "chunks_created": 0}

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    logger.info("Loaded %d docs → %d chunks", len(docs), len(chunks))

    collection = get_collection()

    if collection.count() > 0:
        collection.delete(where={"source": {"$ne": "__none__"}})

    texts     = [c.page_content for c in chunks]
    metadatas = [
        {"source": os.path.basename(c.metadata.get("source", "unknown")), "chunk_index": str(i)}
        for i, c in enumerate(chunks)
    ]
    ids        = [str(uuid.uuid4()) for _ in chunks]
    embeddings = embed_texts(texts)

    for start in range(0, len(texts), 100):
        end = start + 100
        collection.upsert(
            ids=ids[start:end],
            embeddings=embeddings[start:end],
            documents=texts[start:end],
            metadatas=metadatas[start:end],
        )

    # Keep BM25 index in sync with ChromaDB
    rebuild_bm25()

    logger.info("Ingestion done — %d chunks stored", len(chunks))
    return {"status": "success", "documents_ingested": len(docs), "chunks_created": len(chunks)}


# ── Confidence ────────────────────────────────────────────────────────────────

def _estimate_confidence(chunks: list[dict], answer: str) -> str:
    if not chunks or NOT_FOUND_PHRASE in answer:
        return "none"
    d = chunks[0]["distance"]
    if d <= 0.25:
        return "high"
    if d <= 0.45:
        return "medium"
    return "low"


# ── RAG pipeline ──────────────────────────────────────────────────────────────

def answer_with_rag(question: str, session_id: str = "default") -> dict[str, Any]:
    if collection_count() == 0:
        logger.warning("Vector store empty — auto-ingesting")
        ingest_documents()

    chunks = hybrid_search(question)

    if not chunks:
        return {"answer": NOT_FOUND_PHRASE, "sources": [], "confidence": "none"}

    context = "\n\n---\n\n".join(
        f"[Source: {c['document']}]\n{c['chunk']}" for c in chunks
    )

    # Conversation history
    memory = get_session(session_id)
    history_text = memory.as_text()
    history_block = (
        f"Previous conversation:\n{history_text}\n\n"
        if history_text else ""
    )

    prompt = SYSTEM_PROMPT.format(
        history_block=history_block,
        retrieved_chunks=context,
        user_question=question,
    )

    answer = generate_answer_raw(prompt)

    # Save turn to memory
    memory.add(question, answer)

    sources    = [{"document": c["document"], "chunk": c["chunk"]} for c in chunks]
    confidence = _estimate_confidence(chunks, answer)

    return {"answer": answer, "sources": sources, "confidence": confidence}


def generate_answer_raw(prompt: str) -> str:
    """Call the LLM with a pre-built prompt string."""
    from app.llm import _call_ollama, _call_openai
    if settings.llm_provider == "ollama":
        return _call_ollama(prompt)
    return _call_openai(prompt)
