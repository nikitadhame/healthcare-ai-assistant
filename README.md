# healthcare-ai-assistant

A RAG-based Q&A system for healthcare operations — built with FastAPI, ChromaDB, and LangChain. It answers questions grounded strictly in provided documents and routes appointment queries to a real SQLite scheduling backend.

---

## What this does

You give it healthcare policy documents. It answers questions about them — and only them. If the answer isn't in the docs, it says so rather than making something up.

Appointment booking questions get routed to a separate scheduling tool that queries an actual database instead of returning hardcoded fake slots.

---

## Stack

| Layer | Choice | Why |
|---|---|---|
| API | FastAPI | async support, automatic docs, Pydantic validation |
| Vector DB | ChromaDB | zero-config, persistent, Python-native |
| Embeddings | all-MiniLM-L6-v2 | fast on CPU, good semantic quality for English |
| LLM | Ollama (Llama 3) | runs fully local — no PHI ever leaves the machine |
| Search | Hybrid BM25 + cosine | catches exact keywords AND semantic paraphrasing |
| Auth | JWT (python-jose) | stateless, standard for REST APIs |
| Scheduling DB | SQLite | simple, zero dependencies, easy to swap for Postgres |

---

## Project layout

```
healthcare-ai-assistant/
├── app/
│   ├── main.py          # FastAPI routes, middleware, lifespan
│   ├── agent.py         # router: appointment keywords → DB tool, else → RAG
│   ├── rag.py           # ingest, hybrid retrieve, generate, memory
│   ├── search.py        # hybrid BM25 + vector search with weighted merging
│   ├── memory.py        # per-session conversation history (sliding window)
│   ├── database.py      # SQLite appointment availability + booking
│   ├── auth.py          # JWT creation and verification
│   ├── embeddings.py    # sentence-transformers + ChromaDB client
│   ├── llm.py           # Ollama / OpenAI client
│   ├── logging_config.py# structured JSON logs with request_id tracing
│   └── config.py        # pydantic-settings, reads from .env
├── data/                # 6 synthetic healthcare documents
├── tests/
│   └── test_api.py      # 18 tests, all mocked
├── evaluate.py          # RAG evaluation over curated Q&A pairs
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

---

## Getting started

### Docker (recommended)

```bash
cp .env.example .env
docker-compose up --build
```

First boot pulls the Llama 3 model (~4 GB) and seeds the appointment database automatically. Takes 3–5 minutes. After that:

```bash
curl http://localhost:8000/health
```

### Local Python

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# In a separate terminal
ollama serve
ollama pull llama3

uvicorn app.main:app --reload --port 8000
```

Swagger UI: http://localhost:8000/docs

---

## Authentication

All `/ask` and `/ingest` endpoints require a JWT token.

```bash
# Get a token
curl -X POST http://localhost:8000/auth/token \
  -H "Content-Type: application/json" \
  -d '{"username": "doctor", "password": "doctor123"}'

# Use it
curl -X POST http://localhost:8000/ask \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is HIPAA?", "session_id": "my-session-1"}'
```

Demo users: `admin/admin123`, `doctor/doctor123`, `patient/patient123`. Change these before any real deployment.

---

## API reference

### `GET /health`
```json
{ "status": "ok", "vector_store": "ready", "llm": "connected", "active_sessions": 2 }
```

### `POST /auth/token`
```json
{ "access_token": "eyJ...", "token_type": "bearer" }
```

### `POST /ingest` *(admin only)*
Re-ingests all documents from `data/` into ChromaDB and rebuilds the BM25 index.
```json
{ "status": "success", "documents_ingested": 6, "chunks_created": 84 }
```

### `POST /ask`
```json
{
  "question": "Can I refill a prescription via telehealth?",
  "session_id": "abc-123"
}
```
Response:
```json
{
  "answer": "Yes, medication refill requests may be reviewed during telehealth visits provided the medication was previously prescribed...",
  "sources": [{ "document": "telehealth_consultation_guidelines.txt", "chunk": "..." }],
  "confidence": "high",
  "session_id": "abc-123"
}
```

When the answer isn't in the documents:
```json
{
  "answer": "I could not find this information in the provided documents.",
  "sources": [],
  "confidence": "none"
}
```

Appointment query (routed to SQLite tool):
```json
{
  "answer": "Available slots for Cardiology on Monday, 01 July 2024: 09:00 AM, 09:30 AM, 10:00 AM...",
  "sources": [],
  "confidence": "tool",
  "tool_used": "check_available_slots",
  "tool_output": { "department": "Cardiology", "date": "2024-07-01", "available_slots": ["09:00 AM", ...] }
}
```

### `DELETE /session/{session_id}`
Clears conversation memory for a session.

---

## Multi-turn memory

Pass the same `session_id` across requests and the assistant remembers the conversation:

```bash
# Turn 1
curl -X POST .../ask -d '{"question": "What is a deductible?", "session_id": "s1"}'

# Turn 2 — references the previous answer
curl -X POST .../ask -d '{"question": "And what about co-insurance?", "session_id": "s1"}'

# Clear when done
curl -X DELETE .../session/s1
```

Memory keeps the last 6 exchanges per session. Older turns are dropped automatically.

---

## Hybrid search

Retrieval combines two signals:

- **Vector search (60%)** — cosine similarity via ChromaDB. Good at semantic paraphrasing. "Renew my script" → finds "medication refill" chunks.
- **BM25 keyword search (40%)** — term frequency scoring. Good at exact matches. "HIPAA Section 164.502" → finds that exact text.

The BM25 index is rebuilt automatically after every ingestion.

---

## Evaluation

```bash
python evaluate.py
```

Runs 6 curated question-answer pairs and reports source recall. Results saved to `evaluation_results.json`.

For faithfulness and answer relevancy scores via RAGAS:

```python
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_recall

results = evaluate(dataset, metrics=[faithfulness, answer_relevancy, context_recall])
```

| Metric | Target |
|---|---|
| Source recall | ≥ 90% |
| Faithfulness | ≥ 0.90 |
| Answer relevancy | ≥ 0.85 |
| Context recall | ≥ 0.80 |

---

## Documents

All six files in `data/` are synthetic — no real patient data.

| File | Contents |
|---|---|
| `discharge_instructions.txt` | Post-stay care, medications, wound care, when to go to ER |
| `appointment_scheduling_policy.txt` | Booking, cancellation, rescheduling, late arrival |
| `insurance_eligibility_faq.txt` | Coverage, co-pays, deductibles, claims, prior auth |
| `hipaa_privacy_guidelines.txt` | Patient rights, PHI definition, data handling, breach rules |
| `medication_refill_policy.txt` | Eligible meds, timelines, controlled substance rules |
| `telehealth_consultation_guidelines.txt` | Virtual visit eligibility, tech setup, prescribing limits |

---

## How I chose the components

**ChromaDB over Pinecone/Weaviate** — ChromaDB runs locally with no external service, which matters for PHI compliance during development. At production scale I'd migrate to Weaviate for horizontal scaling and enterprise access controls.

**all-MiniLM-L6-v2 over larger models** — 22M parameters, runs on CPU, strong English semantic quality. For a prototype with 6 documents it's more than sufficient. For production on clinical text (discharge summaries, EHR notes) I'd fine-tune on MIMIC-III or use a BioBERT-based encoder.

**Ollama over a cloud LLM** — healthcare data can't go to external APIs without a BAA. Ollama keeps everything on-premise. The OpenAI path is there as a fallback for non-PHI environments.

**SQLite over mock slots** — mock data doesn't demonstrate real-world thinking. SQLite adds 30 lines of code and makes the scheduling tool actually queryable, bookable, and extensible to Postgres without changing the interface.

---

## What I'd do differently in production

- Replace SQLite with Postgres and connect to a real HL7 FHIR or Epic scheduling API
- Add per-user document namespacing so different clinics only see their own data
- Swap in-process memory for Redis (survives restarts, supports horizontal scaling)
- Add RAGAS regression tests to CI so retrieval quality doesn't silently degrade
- Set up audit logging of every query — mandatory for HIPAA compliance
- Require a BAA from any cloud LLM vendor before switching off Ollama
- Run embeddings on a GPU for faster ingestion at scale

---

## Running tests

```bash
pytest tests/test_api.py -v
```

All 18 tests mock the LLM and vector store — no real dependencies needed.

---

## Healthcare data note

No real PHI anywhere in this project. All documents are synthetic, written from scratch. The local Ollama setup means no query data reaches external APIs. Production deployment would additionally require encryption at rest, RBAC, audit trails, and HIPAA-compliant hosting (AWS GovCloud / Azure Government).

---

## License

MIT — for evaluation and educational purposes. Not for clinical use.
