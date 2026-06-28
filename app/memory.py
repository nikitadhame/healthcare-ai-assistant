"""
Per-session conversation memory.

Keeps a rolling window of the last N turns so the LLM has context
for follow-up questions. Stored in-process (dict keyed by session_id).
For production, swap the dict for Redis or a DB-backed store.
"""

import logging
from collections import deque
from typing import Optional

logger = logging.getLogger(__name__)

MAX_TURNS = 6   # keep last 6 exchanges (~12 messages) to stay within context limits


class ConversationMemory:
    def __init__(self, max_turns: int = MAX_TURNS):
        self._max = max_turns
        self._turns: deque[tuple[str, str]] = deque(maxlen=max_turns)

    def add(self, user_msg: str, assistant_msg: str):
        self._turns.append((user_msg, assistant_msg))

    def as_text(self) -> str:
        if not self._turns:
            return ""
        lines = []
        for human, ai in self._turns:
            lines.append(f"Patient: {human}")
            lines.append(f"Assistant: {ai}")
        return "\n".join(lines)

    def clear(self):
        self._turns.clear()

    def __len__(self):
        return len(self._turns)


# ---------------------------------------------------------------------------
# Session store
# ---------------------------------------------------------------------------

_sessions: dict[str, ConversationMemory] = {}


def get_session(session_id: str) -> ConversationMemory:
    if session_id not in _sessions:
        _sessions[session_id] = ConversationMemory()
        logger.debug("New session created: %s", session_id)
    return _sessions[session_id]


def clear_session(session_id: str):
    if session_id in _sessions:
        del _sessions[session_id]
        logger.debug("Session cleared: %s", session_id)


def session_count() -> int:
    return len(_sessions)
