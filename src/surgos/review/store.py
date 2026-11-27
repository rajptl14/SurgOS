"""Persistent workspace store (SQLite): run registry, reviewer verdicts, reviewer-added events,
and reviewer-study assignments. Run results themselves live in run directories (JSON files);
the database indexes them and holds human annotations."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, path TEXT NOT NULL, name TEXT, created TEXT, status TEXT,
    synthetic INTEGER, models TEXT, n_samples INTEGER, registered_at REAL
);
CREATE TABLE IF NOT EXISTS reviews (
    review_id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, detection_id TEXT NOT NULL,
    sample_id TEXT, model TEXT, reviewer TEXT NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('confirm','reject','uncertain')),
    corrected_category TEXT, notes TEXT, time_spent_ms INTEGER, condition TEXT, study_id TEXT, created REAL
);
CREATE INDEX IF NOT EXISTS idx_reviews_det ON reviews(run_id, detection_id);
CREATE TABLE IF NOT EXISTS manual_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, sample_id TEXT NOT NULL, model TEXT,
    reviewer TEXT NOT NULL, category TEXT NOT NULL, frame_start INTEGER NOT NULL, frame_end INTEGER NOT NULL,
    notes TEXT, time_spent_ms INTEGER, condition TEXT, study_id TEXT, created REAL
);
CREATE TABLE IF NOT EXISTS sample_sessions (
    session_id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, sample_id TEXT, model TEXT, reviewer TEXT,
    condition TEXT, study_id TEXT, started REAL, finished REAL, active_ms INTEGER
);
CREATE TABLE IF NOT EXISTS study_assignments (
    study_id TEXT NOT NULL, reviewer TEXT NOT NULL, run_id TEXT NOT NULL, model TEXT, sample_id TEXT NOT NULL,
    condition TEXT NOT NULL, order_idx INTEGER NOT NULL, PRIMARY KEY (study_id, reviewer, sample_id, model)
);
CREATE TABLE IF NOT EXISTS studies (study_id TEXT PRIMARY KEY, created REAL, design TEXT);
"""

VERDICTS = ("confirm", "reject", "uncertain")


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self.conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def conn(self):
        with self._lock:
            c = sqlite3.connect(self.path, timeout=30)
            c.row_factory = sqlite3.Row
            try:
                yield c
                c.commit()
            finally:
                c.close()

    # ---------------- runs ----------------
    def register_run(self, run_dir: str | Path) -> dict:
        rd = Path(run_dir).resolve()
        m = json.loads((rd / "manifest.json").read_text())
        with self.conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    m["run_id"],
                    str(rd),
                    m.get("name"),
                    m.get("created"),
                    m.get("status"),
                    int(bool(m.get("synthetic"))),
                    json.dumps(m.get("models", [])),
                    m.get("n_samples"),
                    time.time(),
                ),
            )
        return m

    def runs(self) -> list[dict]:
        with self.conn() as c:
            rows = c.execute("SELECT * FROM runs ORDER BY created DESC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["models"] = json.loads(d["models"] or "[]")
            d["synthetic"] = bool(d["synthetic"])
            if Path(d["path"]).exists():
                out.append(d)
        return out

    def run_path(self, run_id: str) -> Path | None:
        with self.conn() as c:
            r = c.execute("SELECT path FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return Path(r["path"]) if r else None

    def delete_run(self, run_id: str) -> None:
        with self.conn() as c:
            c.execute("DELETE FROM runs WHERE run_id=?", (run_id,))

    # ---------------- reviews ----------------
    def add_review(
        self,
        run_id,
        detection_id,
        reviewer,
        verdict,
        sample_id=None,
        model=None,
        corrected_category=None,
        notes=None,
        time_spent_ms=None,
        condition=None,
        study_id=None,
    ) -> int:
        if verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {VERDICTS}")
        if not reviewer or not str(reviewer).strip():
            raise ValueError("reviewer id is required")
        if time_spent_ms is not None and time_spent_ms < 0:
            raise ValueError("time_spent_ms must be >= 0")
        with self.conn() as c:
            cur = c.execute(
                "INSERT INTO reviews (run_id, detection_id, sample_id, model, reviewer, verdict, corrected_category, notes, time_spent_ms, condition, study_id, created) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (run_id, detection_id, sample_id, model, reviewer.strip(), verdict, corrected_category, notes, time_spent_ms, condition, study_id, time.time()),
            )
            return int(cur.lastrowid)

    def latest_reviews(self, run_id: str) -> list[dict]:
        """Latest verdict per (reviewer, detection)."""
        with self.conn() as c:
            rows = c.execute(
                """SELECT r.* FROM reviews r JOIN (SELECT reviewer, detection_id, MAX(review_id) mid FROM reviews WHERE run_id=? GROUP BY reviewer, detection_id) x
                   ON r.review_id = x.mid ORDER BY r.review_id""",
                (run_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def review_history(self, run_id: str) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM reviews WHERE run_id=? ORDER BY review_id", (run_id,)).fetchall()]

    def add_manual_event(
        self, run_id, sample_id, reviewer, category, frame_start, frame_end, model=None, notes=None, time_spent_ms=None, condition=None, study_id=None
    ) -> int:
        if frame_end < frame_start or frame_start < 0:
            raise ValueError("invalid frame interval")
        with self.conn() as c:
            cur = c.execute(
                "INSERT INTO manual_events (run_id, sample_id, model, reviewer, category, frame_start, frame_end, notes, time_spent_ms, condition, study_id, created) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (run_id, sample_id, model, reviewer, category, int(frame_start), int(frame_end), notes, time_spent_ms, condition, study_id, time.time()),
            )
            return int(cur.lastrowid)

    def manual_events(self, run_id: str) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM manual_events WHERE run_id=? ORDER BY event_id", (run_id,)).fetchall()]

    def log_session(self, run_id, sample_id, model, reviewer, started, finished, active_ms, condition=None, study_id=None) -> int:
        with self.conn() as c:
            cur = c.execute(
                "INSERT INTO sample_sessions (run_id, sample_id, model, reviewer, condition, study_id, started, finished, active_ms) VALUES (?,?,?,?,?,?,?,?,?)",
                (run_id, sample_id, model, reviewer, condition, study_id, started, finished, active_ms),
            )
            return int(cur.lastrowid)

    def sessions(self, run_id: str | None = None, study_id: str | None = None) -> list[dict]:
        q, a = "SELECT * FROM sample_sessions WHERE 1=1", []
        if run_id:
            q += " AND run_id=?"
            a.append(run_id)
        if study_id:
            q += " AND study_id=?"
            a.append(study_id)
        with self.conn() as c:
            return [dict(r) for r in c.execute(q, a).fetchall()]

    # ---------------- studies ----------------
    def save_study(self, study_id: str, design: dict, assignments: list[dict]) -> None:
        with self.conn() as c:
            c.execute("INSERT OR REPLACE INTO studies VALUES (?,?,?)", (study_id, time.time(), json.dumps(design)))
            c.execute("DELETE FROM study_assignments WHERE study_id=?", (study_id,))
            c.executemany(
                "INSERT INTO study_assignments VALUES (?,?,?,?,?,?,?)",
                [(study_id, a["reviewer"], a["run_id"], a.get("model"), a["sample_id"], a["condition"], a["order"]) for a in assignments],
            )

    def study(self, study_id: str) -> dict | None:
        with self.conn() as c:
            s = c.execute("SELECT * FROM studies WHERE study_id=?", (study_id,)).fetchone()
            if not s:
                return None
            a = c.execute("SELECT * FROM study_assignments WHERE study_id=? ORDER BY reviewer, order_idx", (study_id,)).fetchall()
        return {"study_id": study_id, "created": s["created"], "design": json.loads(s["design"]), "assignments": [dict(x) for x in a]}

    def studies(self) -> list[dict]:
        with self.conn() as c:
            return [
                {"study_id": r["study_id"], "created": r["created"], "design": json.loads(r["design"])}
                for r in c.execute("SELECT * FROM studies ORDER BY created DESC").fetchall()
            ]
