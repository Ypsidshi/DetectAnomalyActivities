"""SQLite storage layer: schema, writes and reads.

SQLite keeps the project runnable with zero infrastructure; everything below is
plain SQL, so swapping in Postgres means changing the connection factory only.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id      TEXT PRIMARY KEY,
    department   TEXT NOT NULL,
    home_ip      TEXT NOT NULL,
    profile      TEXT NOT NULL,
    is_anomalous INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS file_actions (
    event_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     TEXT NOT NULL,
    action_type TEXT NOT NULL,
    file_id     TEXT NOT NULL,
    timestamp   TEXT NOT NULL,
    ip          TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users (user_id)
);

CREATE INDEX IF NOT EXISTS idx_file_actions_user_ts
    ON file_actions (user_id, timestamp);

CREATE INDEX IF NOT EXISTS idx_file_actions_ts
    ON file_actions (timestamp);
"""

EVENTS_QUERY = """
SELECT user_id, action_type, file_id, timestamp, ip
FROM file_actions
ORDER BY timestamp
"""

LABELS_QUERY = """
SELECT user_id, department, profile, is_anomalous
FROM users
ORDER BY user_id
"""


@contextmanager
def connect(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with foreign keys enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_schema(conn: sqlite3.Connection) -> None:
    """Create tables and indexes if they do not exist yet."""
    conn.executescript(SCHEMA)


def reset(conn: sqlite3.Connection) -> None:
    """Drop the data so a regenerated dataset never mixes with an old one."""
    conn.executescript("DROP TABLE IF EXISTS file_actions; DROP TABLE IF EXISTS users;")
    init_schema(conn)


def write_users(conn: sqlite3.Connection, users: pd.DataFrame) -> int:
    """Persist the user directory (including the ground-truth label)."""
    users.to_sql("users", conn, if_exists="append", index=False)
    return len(users)


def write_events(conn: sqlite3.Connection, events: pd.DataFrame) -> int:
    """Persist file-access events."""
    events.to_sql("file_actions", conn, if_exists="append", index=False)
    return len(events)


def read_events(conn: sqlite3.Connection) -> pd.DataFrame:
    """Load all events with ``timestamp`` parsed into datetime64."""
    df = pd.read_sql_query(EVENTS_QUERY, conn)
    if df.empty:
        return df.assign(timestamp=pd.to_datetime(pd.Series([], dtype="object")))
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def read_labels(conn: sqlite3.Connection) -> pd.DataFrame:
    """Load ground-truth labels; used for evaluation only, never for detection."""
    return pd.read_sql_query(LABELS_QUERY, conn)


def count_events(conn: sqlite3.Connection) -> int:
    """Number of stored events (0 if the table does not exist yet)."""
    try:
        return int(conn.execute("SELECT COUNT(*) FROM file_actions").fetchone()[0])
    except sqlite3.OperationalError:
        return 0
