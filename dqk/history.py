"""A small SQLite log of past runs, so that quality can be followed over time."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_TABLE = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    dataset TEXT NOT NULL,
    score REAL NOT NULL,
    passed INTEGER NOT NULL,
    n_rows INTEGER NOT NULL,
    n_serious INTEGER NOT NULL,
    report TEXT NOT NULL
)
"""


def default_path() -> Path:
    return Path(os.environ.get("DQK_HOME") or Path.home() / ".dqk") / "history.db"


class History:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or default_path()

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:  # commits, or rolls back on an error
                db.execute(_TABLE)
                yield db
        finally:
            db.close()

    def add(self, report: dict[str, Any]) -> int:
        serious = [
            i for r in report["results"] for i in r["issues"] if i["severity"] in ("fail", "warn")
        ]
        with self._db() as db:
            row = db.execute(
                "INSERT INTO runs (created_at, dataset, score, passed, n_rows, n_serious, report) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    Path(report["dataset_source"]).name or report["dataset_source"],
                    report["score"]["overall"],
                    int(report["gate"]["passed"]),
                    report["n_rows"],
                    len(serious),
                    json.dumps(report, default=str),
                ),
            )
            return int(row.lastrowid or 0)

    def list(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._db() as db:
            rows = db.execute(
                "SELECT id, created_at, dataset, score, passed, n_rows, n_serious "
                "FROM runs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) | {"passed": bool(r["passed"])} for r in rows]

    def get(self, run_id: int) -> dict[str, Any] | None:
        with self._db() as db:
            row = db.execute("SELECT report FROM runs WHERE id = ?", (run_id,)).fetchone()
        return None if row is None else dict(json.loads(row["report"]))

    def delete(self, run_id: int) -> bool:
        with self._db() as db:
            return db.execute("DELETE FROM runs WHERE id = ?", (run_id,)).rowcount > 0
