"""Small SQLite persistence layer for monitoring sessions and alert events."""

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import uuid


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = ROOT / "data" / "driveguard.db"


def _connect(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Create the session and event tables if they do not already exist."""
    with _connect(db_path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                duration_seconds REAL,
                alert_count INTEGER NOT NULL DEFAULT 0,
                yawn_count INTEGER NOT NULL DEFAULT 0,
                frame_count INTEGER NOT NULL DEFAULT 0,
                average_ear REAL,
                minimum_ear REAL
            );
            CREATE TABLE IF NOT EXISTS events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(session_id),
                occurred_at TEXT NOT NULL,
                event_type TEXT NOT NULL,
                value REAL,
                details TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_events_session_time
                ON events(session_id, occurred_at);
            """
        )


def start_session(db_path: Path = DEFAULT_DB_PATH) -> str:
    """Create a session row and return its unique identifier."""
    session_id = uuid.uuid4().hex[:12]
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _connect(db_path) as connection:
        connection.execute(
            "INSERT INTO sessions(session_id, started_at) VALUES (?, ?)",
            (session_id, started_at),
        )
    return session_id


def record_event(
    session_id: str,
    event_type: str,
    value: float | None = None,
    details: str = "",
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Insert an event and update its session's event counter atomically."""
    occurred_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    counter = "alert_count" if event_type == "drowsiness" else "yawn_count" if event_type == "yawn" else None
    with _connect(db_path) as connection:
        connection.execute(
            "INSERT INTO events(session_id, occurred_at, event_type, value, details) VALUES (?, ?, ?, ?, ?)",
            (session_id, occurred_at, event_type, value, details),
        )
        if counter:
            connection.execute(f"UPDATE sessions SET {counter} = {counter} + 1 WHERE session_id = ?", (session_id,))


def finish_session(
    session_id: str,
    frame_count: int,
    average_ear: float | None,
    minimum_ear: float | None,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Store end time, duration, and final frame-level statistics."""
    ended = datetime.now(timezone.utc)
    with _connect(db_path) as connection:
        row = connection.execute(
            "SELECT started_at FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        if row is None:
            return
        started = datetime.fromisoformat(row["started_at"])
        duration = max(0.0, (ended - started).total_seconds())
        connection.execute(
            """UPDATE sessions
               SET ended_at = ?, duration_seconds = ?, frame_count = ?, average_ear = ?, minimum_ear = ?
               WHERE session_id = ?""",
            (ended.isoformat(timespec="seconds"), duration, frame_count, average_ear, minimum_ear, session_id),
        )


def list_sessions(limit: int = 50, db_path: Path = DEFAULT_DB_PATH) -> list[dict]:
    """Return recent sessions, newest first."""
    with _connect(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM sessions ORDER BY started_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(row) for row in rows]


def list_events(limit: int = 100, db_path: Path = DEFAULT_DB_PATH) -> list[dict]:
    """Return recent alert and yawn events, newest first."""
    with _connect(db_path) as connection:
        rows = connection.execute(
            """SELECT event_id, session_id, occurred_at, event_type, value, details
               FROM events ORDER BY occurred_at DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]
