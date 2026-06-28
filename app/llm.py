"""
LLM client — Ollama (local) with OpenAI / Gemini compatible fallback.

If no model is loaded or external connection is unreachable (e.g. Docker DNS restriction),
degrades gracefully and returns retrieved document context directly.
"""

import logging
import httpx
from openai import OpenAI
from app.config import settings

logger = logging.getLogger(__name__)

_NO_MODEL_MSG = (
    "[LLM model or network unreachable inside container — showing retrieved document context directly]\n\n"
    "Retrieved context:\n{context}"
)


def _extract_context(prompt: str) -> str:
    context_start = prompt.find("Context:\n")
    context_end = prompt.find("\nQuestion:")
    if context_start != -1 and context_end != -1:
        return prompt[context_start + 9:context_end].strip()
    return "(see sources)"


def _call_ollama(prompt: str) -> str:
    url = f"{settings.ollama_base_url.rstrip('/')}/api/generate"
    payload = {"model": settings.ollama_model, "prompt": prompt, "stream": False}
    try:
        with httpx.Client(timeout=120) as client:
            r = client.post(url, json=payload)
            if r.status_code == 404:
                logger.warning("Ollama model '%s' not found — returning context fallback", settings.ollama_model)
                return _NO_MODEL_MSG.format(context=_extract_context(prompt)[:1500])
            r.raise_for_status()
            return r.json().get("response", "").strip()
    except Exception as exc:
        logger.warning("Ollama connection error: %s — returning context fallback", exc)
        return _NO_MODEL_MSG.format(context=_extract_context(prompt)[:1500])


def _call_openai(prompt: str) -> str:
    try:
        client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url, max_retries=1)
        completion = client.chat.completions.create(
            model=settings.openai_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            timeout=15.0,
        )
        return completion.choices[0].message.content.strip()
    except Exception as exc:
        logger.warning("Cloud LLM connection error (%s) — returning context fallback", exc)
        return _NO_MODEL_MSG.format(context=_extract_context(prompt)[:1500])


def generate_answer(retrieved_chunks: str, user_question: str) -> str:
    """Kept for backwards compatibility — wraps the provider call."""
    from app.rag import SYSTEM_PROMPT
    prompt = SYSTEM_PROMPT.format(
        history_block="",
        retrieved_chunks=retrieved_chunks,
        user_question=user_question,
    )
    if settings.llm_provider == "ollama":
        return _call_ollama(prompt)
    return _call_openai(prompt)


def check_llm_health() -> bool:
    try:
        if settings.llm_provider == "ollama":
            with httpx.Client(timeout=5) as c:
                return c.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags").status_code == 200
        return bool(settings.openai_api_key)
    except Exception:
        return False
