"""
Query router + scheduling tool.

Routes appointment-related questions to the SQLite-backed scheduling tool.
Everything else goes through the RAG pipeline.
"""

import logging
import re
from datetime import datetime, timedelta
from typing import Any

from app.database import get_available_slots, book_slot

logger = logging.getLogger(__name__)

APPOINTMENT_KEYWORDS = {
    "book", "appointment", "schedule", "slot", "available",
    "availability", "reschedule", "cancel", "booking", "reserve",
    "visit", "consultation", "walk-in",
}

DEPARTMENTS = [
    "Cardiology", "Dermatology", "General Practice",
    "Neurology", "Orthopedics", "Pediatrics", "Radiology",
]

DAY_MAP = {
    "monday": 0, "tuesday": 1, "wednesday": 2,
    "thursday": 3, "friday": 4,
}


# ── Router ────────────────────────────────────────────────────────────────────

def route_query(question: str) -> str:
    tokens = set(question.lower().split())
    if tokens & APPOINTMENT_KEYWORDS:
        return "appointment_tool"
    return "rag"


# ── Date / department detection ───────────────────────────────────────────────

def _detect_department(question: str) -> str:
    q_lower = question.lower()
    for dept in DEPARTMENTS:
        if dept.lower() in q_lower or dept.lower().split()[0] in q_lower:
            return dept
    return "General Practice"


def _detect_date(question: str) -> str:
    q_lower = question.lower()

    # "next Monday", "this Friday" etc.
    for day_name, day_num in DAY_MAP.items():
        if day_name in q_lower:
            today = datetime.today()
            days_ahead = (day_num - today.weekday() + 7) % 7 or 7
            return (today + timedelta(days=days_ahead)).strftime("%Y-%m-%d")

    # "tomorrow"
    if "tomorrow" in q_lower:
        return (datetime.today() + timedelta(days=1)).strftime("%Y-%m-%d")

    # ISO date in question e.g. "2024-07-15"
    match = re.search(r"\d{4}-\d{2}-\d{2}", question)
    if match:
        return match.group(0)

    # Default: next working day
    d = datetime.today() + timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d.strftime("%Y-%m-%d")


# ── Scheduling tool ───────────────────────────────────────────────────────────

def check_available_slots(question: str, patient_id: str = "guest") -> dict[str, Any]:
    department = _detect_department(question)
    date_str   = _detect_date(question)

    slots = get_available_slots(department, date_str)

    # Show at most 5 slots to keep the answer readable
    display_slots = slots[:5]

    try:
        friendly_date = datetime.strptime(date_str, "%Y-%m-%d").strftime("%A, %d %B %Y")
    except ValueError:
        friendly_date = date_str

    if display_slots:
        slot_list = ", ".join(display_slots)
        more = f" (and {len(slots) - 5} more)" if len(slots) > 5 else ""
        answer = (
            f"Available slots for {department} on {friendly_date}: "
            f"{slot_list}{more}. "
            f"Contact the front desk or use the patient portal to confirm your booking."
        )
    else:
        answer = (
            f"No available slots found for {department} on {friendly_date}. "
            f"Please call the scheduling line or check the patient portal for other dates."
        )

    return {
        "answer": answer,
        "sources": [],
        "confidence": "tool",
        "tool_used": "check_available_slots",
        "tool_output": {
            "department":      department,
            "date":            date_str,
            "friendly_date":   friendly_date,
            "available_slots": display_slots,
            "total_available": len(slots),
        },
    }


# ── Agent entry-point ─────────────────────────────────────────────────────────

def handle_query(question: str, session_id: str = "default", patient_id: str = "guest") -> dict[str, Any]:
    from app.rag import answer_with_rag   # local import avoids circular dep

    route = route_query(question)
    logger.info("route=%s question=%.80s", route, question)

    if route == "appointment_tool":
        return check_available_slots(question, patient_id)
    return answer_with_rag(question, session_id=session_id)
