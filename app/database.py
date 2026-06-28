"""
SQLite-backed appointment availability store.

Replaces the hardcoded mock slots. On first run, seed_db() populates
a week's worth of slots so the app works out of the box.
"""

import sqlite3
import logging
from datetime import datetime, timedelta
from contextlib import contextmanager

from app.config import settings

logger = logging.getLogger(__name__)

DEPARTMENTS = [
    "Cardiology",
    "Dermatology",
    "General Practice",
    "Neurology",
    "Orthopedics",
    "Pediatrics",
    "Radiology",
]

SLOT_TIMES = [
    "09:00 AM", "09:30 AM", "10:00 AM", "10:30 AM",
    "11:00 AM", "11:30 AM", "01:00 PM", "01:30 PM",
    "02:00 PM", "02:30 PM", "03:00 PM", "03:30 PM",
    "04:00 PM",
]


@contextmanager
def get_conn():
    conn = sqlite3.connect(settings.appointments_db)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS slots (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                department TEXT NOT NULL,
                date       TEXT NOT NULL,
                time       TEXT NOT NULL,
                booked     INTEGER NOT NULL DEFAULT 0,
                patient_id TEXT
            )
        """)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_dept_date ON slots (department, date, booked)"
        )
    logger.info("Appointment DB initialised at %s", settings.appointments_db)


def seed_db():
    """Populate the next 14 days with slots for every department."""
    init_db()
    with get_conn() as conn:
        existing = conn.execute("SELECT COUNT(*) FROM slots").fetchone()[0]
        if existing > 0:
            logger.info("Appointment DB already seeded (%d slots)", existing)
            return

        today = datetime.today().date()
        rows = []
        for day_offset in range(1, 15):       # tomorrow → 14 days out
            day = today + timedelta(days=day_offset)
            if day.weekday() >= 5:             # skip weekends
                continue
            date_str = day.strftime("%Y-%m-%d")
            for dept in DEPARTMENTS:
                for time_str in SLOT_TIMES:
                    rows.append((dept, date_str, time_str))

        conn.executemany(
            "INSERT INTO slots (department, date, time) VALUES (?, ?, ?)", rows
        )
        logger.info("Seeded %d appointment slots", len(rows))


def get_available_slots(department: str, date: str) -> list[str]:
    """Return available (unbooked) times for a department on a date."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT time FROM slots WHERE department=? AND date=? AND booked=0 ORDER BY time",
            (department, date),
        ).fetchall()
    return [r["time"] for r in rows]


def book_slot(department: str, date: str, time: str, patient_id: str = "guest") -> bool:
    """Mark a slot as booked. Returns True on success, False if already taken."""
    with get_conn() as conn:
        cur = conn.execute(
            """UPDATE slots SET booked=1, patient_id=?
               WHERE department=? AND date=? AND time=? AND booked=0""",
            (patient_id, department, date, time),
        )
        return cur.rowcount == 1
