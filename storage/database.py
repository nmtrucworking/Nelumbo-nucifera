"""Thread-safe SQLite repository for Lotus AI Studio.

Stores production sessions, counted/classified seed events, actuation events,
system audit logs, calibration profiles, and real-time telemetry snapshots.
"""
from __future__ import annotations

import csv
import json
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any


def _now_iso() -> str:
    return datetime.now().isoformat(timespec='seconds')


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    code TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    operator TEXT DEFAULT '',
    mode TEXT NOT NULL,
    model_name TEXT DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active',
    started_at TEXT NOT NULL,
    ended_at TEXT,
    duration_sec REAL DEFAULT 0,
    immature_count INTEGER DEFAULT 0,
    mature_count INTEGER DEFAULT 0,
    overripe_count INTEGER DEFAULT 0,
    recheck_count INTEGER DEFAULT 0,
    total_count INTEGER DEFAULT 0,
    id_switches INTEGER DEFAULT 0,
    missed_actuations INTEGER DEFAULT 0,
    false_rejections INTEGER DEFAULT 0,
    notes TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS seed_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER,
    track_id INTEGER,
    predicted_class TEXT NOT NULL,
    final_decision TEXT NOT NULL,
    vote_share REAL DEFAULT 0,
    mean_conf REAL DEFAULT 0,
    frames_seen INTEGER DEFAULT 0,
    ground_truth_class TEXT,
    routed_tray TEXT,
    latency_ms REAL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS actuation_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER,
    track_id INTEGER,
    target_class TEXT NOT NULL,
    tray TEXT NOT NULL,
    sync_mode TEXT NOT NULL,
    delay_ms REAL DEFAULT 0,
    target_encoder_cm REAL DEFAULT 0,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS system_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    level TEXT NOT NULL,
    category TEXT NOT NULL,
    message TEXT NOT NULL,
    details_json TEXT DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS calibration_profiles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    profile_json TEXT NOT NULL,
    is_active INTEGER DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS telemetry_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER,
    ts REAL NOT NULL,
    throughput_spm REAL DEFAULT 0,
    infer_ms REAL DEFAULT 0,
    e2e_latency_ms REAL DEFAULT 0,
    fps REAL DEFAULT 0,
    belt_speed_cms REAL DEFAULT 0,
    encoder_cm REAL DEFAULT 0,
    immature_total INTEGER DEFAULT 0,
    mature_total INTEGER DEFAULT 0,
    overripe_total INTEGER DEFAULT 0,
    recheck_total INTEGER DEFAULT 0,
    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_seed_events_session ON seed_events(session_id);
CREATE INDEX IF NOT EXISTS idx_actuation_session ON actuation_events(session_id);
CREATE INDEX IF NOT EXISTS idx_logs_created ON system_logs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_telemetry_session ON telemetry_samples(session_id, ts);
"""


class LotusDatabase:
    """Thread-safe SQLite database adapter using per-operation lock."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute('PRAGMA journal_mode=WAL;')
            self._conn.execute('PRAGMA foreign_keys=ON;')
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---------- Sessions ----------
    def create_session(
        self,
        name: str,
        mode: str = 'simulation',
        model_name: str = 'YOLO11n',
        operator: str = '',
        notes: str = '',
        code: str | None = None,
    ) -> dict[str, Any]:
        ts = datetime.now()
        session_code = code or f'LOT-{ts:%Y%m%d-%H%M%S}-{ts.microsecond // 1000:03d}'
        started_at = ts.isoformat(timespec='seconds')
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO sessions (code, name, operator, mode, model_name, status, started_at, notes)
                VALUES (?, ?, ?, ?, ?, 'active', ?, ?)
                """,
                (session_code, name.strip() or session_code, operator.strip(), mode, model_name, started_at, notes.strip()),
            )
            self._conn.commit()
            return self.get_session(int(cur.lastrowid))  # type: ignore[return-value]

    def get_session(self, session_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute('SELECT * FROM sessions WHERE id = ?', (session_id,)).fetchone()
            return dict(row) if row else None

    def list_sessions(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                'SELECT * FROM sessions ORDER BY id DESC LIMIT ?', (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def update_session_counts(
        self,
        session_id: int,
        immature: int,
        mature: int,
        overripe: int,
        recheck: int,
        duration_sec: float | None = None,
        id_switches: int | None = None,
        missed_actuations: int | None = None,
        false_rejections: int | None = None,
    ) -> None:
        total = int(immature) + int(mature) + int(overripe) + int(recheck)
        sets = [
            'immature_count = ?',
            'mature_count = ?',
            'overripe_count = ?',
            'recheck_count = ?',
            'total_count = ?',
        ]
        params: list[Any] = [int(immature), int(mature), int(overripe), int(recheck), total]
        if duration_sec is not None:
            sets.append('duration_sec = ?')
            params.append(round(float(duration_sec), 2))
        if id_switches is not None:
            sets.append('id_switches = ?')
            params.append(int(id_switches))
        if missed_actuations is not None:
            sets.append('missed_actuations = ?')
            params.append(int(missed_actuations))
        if false_rejections is not None:
            sets.append('false_rejections = ?')
            params.append(int(false_rejections))
        params.append(session_id)
        with self._lock:
            self._conn.execute(f"UPDATE sessions SET {', '.join(sets)} WHERE id = ?", params)
            self._conn.commit()

    def close_session(self, session_id: int, status: str = 'completed', duration_sec: float | None = None) -> None:
        with self._lock:
            if duration_sec is not None:
                self._conn.execute(
                    'UPDATE sessions SET status = ?, ended_at = ?, duration_sec = ? WHERE id = ?',
                    (status, _now_iso(), round(float(duration_sec), 2), session_id),
                )
            else:
                self._conn.execute(
                    'UPDATE sessions SET status = ?, ended_at = ? WHERE id = ?',
                    (status, _now_iso(), session_id),
                )
            self._conn.commit()

    def reopen_session(self, session_id: int) -> dict[str, Any] | None:
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET status = 'active', ended_at = NULL WHERE id = ?",
                (session_id,),
            )
            self._conn.commit()
            return self.get_session(session_id)

    def mark_stale_active_sessions(self, status: str = 'interrupted') -> int:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE sessions SET status = ?, ended_at = COALESCE(ended_at, ?) WHERE status = 'active'",
                (status, _now_iso()),
            )
            self._conn.commit()
            return int(cur.rowcount or 0)

    def delete_session(self, session_id: int) -> None:
        with self._lock:
            self._conn.execute('DELETE FROM sessions WHERE id = ?', (session_id,))
            self._conn.commit()

    # ---------- Seed & Actuation events ----------
    def record_seed_event(
        self,
        session_id: int | None,
        track_id: int | None,
        predicted_class: str,
        final_decision: str,
        vote_share: float = 0.0,
        mean_conf: float = 0.0,
        frames_seen: int = 0,
        ground_truth_class: str | None = None,
        routed_tray: str | None = None,
        latency_ms: float = 0.0,
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO seed_events (
                    session_id, track_id, predicted_class, final_decision,
                    vote_share, mean_conf, frames_seen, ground_truth_class,
                    routed_tray, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    track_id,
                    predicted_class,
                    final_decision,
                    round(float(vote_share), 4),
                    round(float(mean_conf), 4),
                    int(frames_seen),
                    ground_truth_class,
                    routed_tray,
                    round(float(latency_ms), 2),
                    _now_iso(),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def list_actuation_events(self, session_id: int, limit: int = 10_000) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                'SELECT * FROM actuation_events WHERE session_id = ? ORDER BY id DESC LIMIT ?',
                (session_id, limit),
            ).fetchall()
            return [dict(r) for r in reversed(rows)]

    def list_seed_events(self, session_id: int, limit: int = 500) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                'SELECT * FROM seed_events WHERE session_id = ? ORDER BY id DESC LIMIT ?',
                (session_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def record_actuation_event(
        self,
        session_id: int | None,
        track_id: int | None,
        target_class: str,
        tray: str,
        sync_mode: str,
        delay_ms: float,
        target_encoder_cm: float,
        status: str,
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO actuation_events (
                    session_id, track_id, target_class, tray, sync_mode,
                    delay_ms, target_encoder_cm, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    track_id,
                    target_class,
                    tray,
                    sync_mode,
                    round(float(delay_ms), 2),
                    round(float(target_encoder_cm), 2),
                    status,
                    _now_iso(),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def list_actuation_events(self, session_id: int, limit: int = 10_000) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                'SELECT * FROM actuation_events WHERE session_id = ? ORDER BY id DESC LIMIT ?',
                (session_id, limit),
            ).fetchall()
            return [dict(r) for r in reversed(rows)]

    # ---------- Telemetry ----------
    def record_telemetry(
        self,
        session_id: int | None,
        throughput_spm: float,
        infer_ms: float,
        e2e_latency_ms: float,
        fps: float,
        belt_speed_cms: float,
        encoder_cm: float,
        counts: dict[str, int],
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO telemetry_samples (
                    session_id, ts, throughput_spm, infer_ms, e2e_latency_ms,
                    fps, belt_speed_cms, encoder_cm,
                    immature_total, mature_total, overripe_total, recheck_total
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    time.time(),
                    round(float(throughput_spm), 2),
                    round(float(infer_ms), 2),
                    round(float(e2e_latency_ms), 2),
                    round(float(fps), 2),
                    round(float(belt_speed_cms), 2),
                    round(float(encoder_cm), 2),
                    int(counts.get('immature', 0)),
                    int(counts.get('mature', 0)),
                    int(counts.get('overripe', 0)),
                    int(counts.get('recheck', 0)),
                ),
            )
            self._conn.commit()

    def list_telemetry(self, session_id: int | None = None, limit: int = 300) -> list[dict[str, Any]]:
        with self._lock:
            if session_id is not None:
                rows = self._conn.execute(
                    'SELECT * FROM telemetry_samples WHERE session_id = ? ORDER BY id DESC LIMIT ?',
                    (session_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    'SELECT * FROM telemetry_samples ORDER BY id DESC LIMIT ?', (limit,)
                ).fetchall()
            return [dict(r) for r in reversed(rows)]

    # ---------- Logs ----------
    def add_log(
        self,
        level: str,
        category: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry = {
            'level': level.upper(),
            'category': category.upper(),
            'message': str(message),
            'details_json': json.dumps(details or {}, ensure_ascii=False),
            'created_at': _now_iso(),
        }
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO system_logs (level, category, message, details_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (entry['level'], entry['category'], entry['message'], entry['details_json'], entry['created_at']),
            )
            self._conn.commit()
            entry['id'] = int(cur.lastrowid)
        return entry

    def list_logs(
        self,
        level: str | None = None,
        category: str | None = None,
        search: str = '',
        limit: int = 400,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if level and level != 'ALL':
            clauses.append('level = ?')
            params.append(level.upper())
        if category and category != 'ALL':
            clauses.append('category = ?')
            params.append(category.upper())
        if search.strip():
            clauses.append('(message LIKE ? OR details_json LIKE ?)')
            like = f'%{search.strip()}%'
            params.extend([like, like])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ''
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(
                f'SELECT * FROM system_logs {where} ORDER BY id DESC LIMIT ?', params
            ).fetchall()
            return [dict(r) for r in rows]

    def clear_logs(self) -> None:
        with self._lock:
            self._conn.execute('DELETE FROM system_logs')
            self._conn.commit()

    # ---------- Calibration Profiles ----------
    def save_calibration_profile(self, name: str, profile: dict[str, Any], set_active: bool = True) -> None:
        with self._lock:
            if set_active:
                self._conn.execute('UPDATE calibration_profiles SET is_active = 0')
            self._conn.execute(
                """
                INSERT INTO calibration_profiles (name, profile_json, is_active, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    profile_json = excluded.profile_json,
                    is_active = excluded.is_active,
                    updated_at = excluded.updated_at
                """,
                (name, json.dumps(profile, ensure_ascii=False), 1 if set_active else 0, _now_iso()),
            )
            self._conn.commit()

    def list_calibration_profiles(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                'SELECT id, name, profile_json, is_active, updated_at FROM calibration_profiles ORDER BY is_active DESC, updated_at DESC'
            ).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                try:
                    item['profile'] = json.loads(item['profile_json'])
                except Exception:
                    item['profile'] = {}
                out.append(item)
            return out

    # ---------- Exports ----------
    def export_session_csv(self, session_id: int, out_path: str | Path) -> Path:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        events = self.list_seed_events(session_id, limit=100_000)
        fieldnames = [
            'id', 'session_id', 'track_id', 'predicted_class', 'final_decision',
            'vote_share', 'mean_conf', 'frames_seen', 'ground_truth_class',
            'routed_tray', 'latency_ms', 'created_at',
        ]
        with target.open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in reversed(events):
                writer.writerow({k: row.get(k) for k in fieldnames})
        return target

    def export_session_json(self, session_id: int, out_path: str | Path) -> Path:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        session = self.get_session(session_id)
        if session is None:
            raise ValueError(f'Session not found: {session_id}')
        payload = {
            'session': session,
            'seed_events': list(reversed(self.list_seed_events(session_id, limit=100_000))),
            'actuation_events': self.list_actuation_events(session_id, limit=100_000),
            'telemetry_samples': self.list_telemetry(session_id, limit=10_000),
        }
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        return target

    def export_logs_csv(self, out_path: str | Path, level: str | None = None, category: str | None = None) -> Path:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        logs = self.list_logs(level=level, category=category, limit=100_000)
        fieldnames = ['id', 'created_at', 'level', 'category', 'message', 'details_json']
        with target.open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in reversed(logs):
                writer.writerow({k: row.get(k) for k in fieldnames})
        return target
