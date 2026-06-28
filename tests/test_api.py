"""
Tests for the Healthcare AI Assistant v2.

Run:  pytest tests/test_api.py -v

All external dependencies (LLM, ChromaDB, SQLite) are mocked so tests
run instantly with no infrastructure.
"""

import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

# A valid JWT for tests — generate via /auth/token in the real app
# For tests we bypass auth by patching get_current_user
MOCK_ADMIN  = {"username": "admin",  "role": "admin"}
MOCK_DOCTOR = {"username": "doctor", "role": "clinician"}


# ── Health ────────────────────────────────────────────────────────────────────

class TestHealth:
    def test_health_all_ok(self):
        with (
            patch("app.main.collection_count", return_value=84),
            patch("app.main.check_llm_health",  return_value=True),
            patch("app.main.session_count",      return_value=3),
        ):
            r = client.get("/health")
        assert r.status_code == 200
        b = r.json()
        assert b["status"] == "ok"
        assert b["vector_store"] == "ready"
        assert b["llm"] == "connected"
        assert b["active_sessions"] == 3

    def test_health_empty_store(self):
        with (
            patch("app.main.collection_count", return_value=0),
            patch("app.main.check_llm_health",  return_value=True),
            patch("app.main.session_count",      return_value=0),
        ):
            r = client.get("/health")
        assert r.json()["vector_store"] == "empty"


# ── Auth ──────────────────────────────────────────────────────────────────────

class TestAuth:
    def test_valid_login_returns_token(self):
        r = client.post("/auth/token", json={"username": "admin", "password": "admin123"})
        assert r.status_code == 200
        assert "access_token" in r.json()
        assert r.json()["token_type"] == "bearer"

    def test_invalid_credentials_rejected(self):
        r = client.post("/auth/token", json={"username": "admin", "password": "wrong"})
        assert r.status_code == 401

    def test_ask_without_token_rejected(self):
        r = client.post("/ask", json={"question": "What is HIPAA?"})
        assert r.status_code == 401

    def test_ingest_without_token_rejected(self):
        r = client.post("/ingest")
        assert r.status_code == 401


# ── Ingest ────────────────────────────────────────────────────────────────────

class TestIngest:
    def test_ingest_success_as_admin(self):
        mock_result = {"status": "success", "documents_ingested": 6, "chunks_created": 84}
        with (
            patch("app.main.get_current_user", return_value=MOCK_ADMIN),
            patch("app.main.ingest_documents",  return_value=mock_result),
        ):
            r = client.post("/ingest", headers={"Authorization": "Bearer fake"})
        assert r.status_code == 200
        assert r.json()["documents_ingested"] == 6

    def test_ingest_blocked_for_non_admin(self):
        with patch("app.main.get_current_user", return_value=MOCK_DOCTOR):
            r = client.post("/ingest", headers={"Authorization": "Bearer fake"})
        assert r.status_code == 403


# ── /ask — RAG path ───────────────────────────────────────────────────────────

class TestAskRAG:
    RAG_RESP = {
        "answer": "Medication refills may be reviewed during telehealth visits.",
        "sources": [{"document": "telehealth_consultation_guidelines.txt", "chunk": "..."}],
        "confidence": "high",
    }

    def test_ask_returns_structured_response(self):
        with (
            patch("app.main.get_current_user", return_value=MOCK_DOCTOR),
            patch("app.main.handle_query",      return_value=self.RAG_RESP),
        ):
            r = client.post("/ask",
                json={"question": "Can I refill via telehealth?", "session_id": "s1"},
                headers={"Authorization": "Bearer fake"},
            )
        assert r.status_code == 200
        b = r.json()
        assert b["answer"] == self.RAG_RESP["answer"]
        assert b["confidence"] == "high"
        assert b["session_id"] == "s1"

    def test_ask_not_found_returns_standard_phrase(self):
        not_found = {"answer": "I could not find this information in the provided documents.",
                     "sources": [], "confidence": "none"}
        with (
            patch("app.main.get_current_user", return_value=MOCK_DOCTOR),
            patch("app.main.handle_query",      return_value=not_found),
        ):
            r = client.post("/ask",
                json={"question": "Capital of France?", "session_id": "s2"},
                headers={"Authorization": "Bearer fake"},
            )
        assert r.status_code == 200
        assert r.json()["confidence"] == "none"
        assert "could not find" in r.json()["answer"]

    def test_ask_empty_question_rejected(self):
        with patch("app.main.get_current_user", return_value=MOCK_DOCTOR):
            r = client.post("/ask",
                json={"question": "", "session_id": "s3"},
                headers={"Authorization": "Bearer fake"},
            )
        assert r.status_code == 422


# ── /ask — appointment tool path ──────────────────────────────────────────────

class TestAskAppointment:
    TOOL_RESP = {
        "answer": "Available slots for Cardiology on Monday: 09:00 AM, 10:00 AM.",
        "sources": [],
        "confidence": "tool",
        "tool_used": "check_available_slots",
        "tool_output": {
            "department": "Cardiology",
            "date": "2024-07-01",
            "friendly_date": "Monday, 01 July 2024",
            "available_slots": ["09:00 AM", "10:00 AM"],
            "total_available": 2,
        },
    }

    def test_appointment_query_returns_tool_output(self):
        with (
            patch("app.main.get_current_user", return_value=MOCK_DOCTOR),
            patch("app.main.handle_query",      return_value=self.TOOL_RESP),
        ):
            r = client.post("/ask",
                json={"question": "Book cardiology for Monday", "session_id": "s4"},
                headers={"Authorization": "Bearer fake"},
            )
        assert r.status_code == 200
        b = r.json()
        assert b["tool_used"] == "check_available_slots"
        assert b["confidence"] == "tool"
        assert b["tool_output"]["department"] == "Cardiology"


# ── Session management ────────────────────────────────────────────────────────

class TestSession:
    def test_delete_session(self):
        with patch("app.main.get_current_user", return_value=MOCK_DOCTOR):
            r = client.delete("/session/my-session",
                headers={"Authorization": "Bearer fake"})
        assert r.status_code == 200
        assert r.json()["status"] == "cleared"
        assert r.json()["session_id"] == "my-session"


# ── Unit: router ──────────────────────────────────────────────────────────────

class TestRouter:
    def test_appointment_keywords_route_to_tool(self):
        from app.agent import route_query
        for q in ["Book a slot Monday", "schedule appointment", "available slots cardiology",
                  "reschedule my visit", "cancel booking"]:
            assert route_query(q) == "appointment_tool", q

    def test_general_questions_route_to_rag(self):
        from app.agent import route_query
        for q in ["What is HIPAA?", "How do I request a refill?",
                  "What is my deductible?", "Capital of France?"]:
            assert route_query(q) == "rag", q


# ── Unit: confidence ──────────────────────────────────────────────────────────

class TestConfidence:
    def test_high(self):
        from app.rag import _estimate_confidence, NOT_FOUND_PHRASE
        assert _estimate_confidence([{"distance": 0.10}], "answer") == "high"

    def test_medium(self):
        from app.rag import _estimate_confidence
        assert _estimate_confidence([{"distance": 0.35}], "answer") == "medium"

    def test_low(self):
        from app.rag import _estimate_confidence
        assert _estimate_confidence([{"distance": 0.60}], "answer") == "low"

    def test_not_found_phrase_forces_none(self):
        from app.rag import _estimate_confidence, NOT_FOUND_PHRASE
        assert _estimate_confidence([{"distance": 0.05}], NOT_FOUND_PHRASE) == "none"

    def test_empty_chunks(self):
        from app.rag import _estimate_confidence
        assert _estimate_confidence([], "anything") == "none"


# ── Unit: memory ──────────────────────────────────────────────────────────────

class TestMemory:
    def test_memory_stores_and_retrieves(self):
        from app.memory import ConversationMemory
        m = ConversationMemory(max_turns=3)
        m.add("What is HIPAA?", "HIPAA protects patient data.")
        m.add("What are my rights?", "You can access your records.")
        assert len(m) == 2
        text = m.as_text()
        assert "HIPAA" in text
        assert "rights" in text

    def test_memory_sliding_window(self):
        from app.memory import ConversationMemory
        m = ConversationMemory(max_turns=2)
        m.add("Q1", "A1")
        m.add("Q2", "A2")
        m.add("Q3", "A3")   # should evict Q1/A1
        assert len(m) == 2
        assert "Q1" not in m.as_text()
        assert "Q3" in m.as_text()

    def test_clear_memory(self):
        from app.memory import ConversationMemory
        m = ConversationMemory()
        m.add("Q", "A")
        m.clear()
        assert len(m) == 0
        assert m.as_text() == ""
