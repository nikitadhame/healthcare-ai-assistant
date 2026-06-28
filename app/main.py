"""
FastAPI application entry-point.

What changed from v1:
  - Auth endpoints: POST /auth/token
  - /ask and /ingest now require a valid JWT
  - /ask accepts optional session_id for multi-turn memory
  - /session/{id} DELETE to clear a conversation
  - Structured JSON logging with per-request tracing
  - DB seeded on startup alongside auto-ingestion
"""

import logging
import uuid
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config import settings
from app.logging_config import setup_logging, set_request_id
from app.embeddings import collection_count
from app.llm import check_llm_health
from app.auth import authenticate_user, create_access_token, get_current_user
from app.memory import clear_session, session_count
from app.database import seed_db

setup_logging(settings.log_level)
logger = logging.getLogger(__name__)


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Seed appointment DB
    seed_db()

    # Auto-ingest documents if the vector store is empty
    if collection_count() == 0:
        logger.info("Vector store empty — running initial ingestion")
        from app.rag import ingest_documents
        result = ingest_documents()
        logger.info("Auto-ingestion: %s", result)
    yield


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Healthcare AI Assistant",
    description=(
        "RAG-powered Q&A over synthetic healthcare documents. "
        "Includes JWT auth, multi-turn memory, hybrid search, and a real appointment DB."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request ID middleware ─────────────────────────────────────────────────────

@app.middleware("http")
async def attach_request_id(request: Request, call_next):
    rid = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    set_request_id(rid)
    response = await call_next(request)
    response.headers["X-Request-ID"] = rid
    return response


# ── Schemas ───────────────────────────────────────────────────────────────────

class TokenRequest(BaseModel):
    username: str
    password: str

class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"

class AskRequest(BaseModel):
    question: str   = Field(..., min_length=1, max_length=2000)
    session_id: str = Field(default="default", description="Pass the same ID across turns for memory")

class SourceItem(BaseModel):
    document: str
    chunk: str

class AskResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    confidence: str
    tool_used: Optional[str] = None
    tool_output: Optional[dict[str, Any]] = None
    session_id: str

class IngestResponse(BaseModel):
    status: str
    documents_ingested: int
    chunks_created: int

class HealthResponse(BaseModel):
    status: str
    vector_store: str
    llm: str
    active_sessions: int


# ── Auth endpoints ────────────────────────────────────────────────────────────

@app.post("/auth/token", response_model=TokenResponse, tags=["Auth"])
def login(body: TokenRequest):
    """
    Exchange username + password for a JWT access token.

    Demo credentials (change in production):
    - admin / admin123
    - doctor / doctor123
    - patient / patient123
    """
    user = authenticate_user(body.username, body.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    token = create_access_token({"sub": user["username"], "role": user["role"]})
    logger.info("login user=%s role=%s", user["username"], user["role"])
    return TokenResponse(access_token=token)


# ── Utility endpoints ─────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Utility"])
def health():
    return HealthResponse(
        status="ok",
        vector_store="ready" if collection_count() > 0 else "empty",
        llm="connected" if check_llm_health() else "unreachable",
        active_sessions=session_count(),
    )


# ── Document endpoints ────────────────────────────────────────────────────────

@app.post("/ingest", response_model=IngestResponse, tags=["Documents"])
def ingest(current_user: dict = Depends(get_current_user)):
    """Re-ingest all documents from DATA_DIR. Requires admin role."""
    if current_user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Only admins can trigger ingestion")
    from app.rag import ingest_documents
    try:
        result = ingest_documents()
        logger.info("ingest triggered_by=%s result=%s", current_user["username"], result)
        return IngestResponse(**result)
    except Exception as exc:
        logger.exception("Ingestion failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ── Q&A endpoint ──────────────────────────────────────────────────────────────

@app.post("/ask", response_model=AskResponse, tags=["Q&A"])
def ask(body: AskRequest, current_user: dict = Depends(get_current_user)):
    """
    Ask a healthcare question.

    - Pass the same `session_id` across requests to enable multi-turn memory.
    - Appointment queries are routed to the real SQLite scheduling tool.
    - All other queries use hybrid (vector + BM25) RAG.
    """
    from app.agent import handle_query
    try:
        result = handle_query(
            body.question,
            session_id=body.session_id,
            patient_id=current_user["username"],
        )
        logger.info(
            "ask user=%s session=%s confidence=%s",
            current_user["username"], body.session_id, result["confidence"]
        )
        sources = [SourceItem(document=s["document"], chunk=s["chunk"])
                   for s in result.get("sources", [])]
        return AskResponse(
            answer=result["answer"],
            sources=sources,
            confidence=result["confidence"],
            tool_used=result.get("tool_used"),
            tool_output=result.get("tool_output"),
            session_id=body.session_id,
        )
    except Exception as exc:
        logger.exception("Error in /ask")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ── Session management ────────────────────────────────────────────────────────

@app.delete("/session/{session_id}", tags=["Memory"])
def delete_session(session_id: str, current_user: dict = Depends(get_current_user)):
    """Clear the conversation memory for a given session."""
    clear_session(session_id)
    logger.info("session_cleared id=%s by=%s", session_id, current_user["username"])
    return {"status": "cleared", "session_id": session_id}
