"""``index.sqlite``：run 列表的投影，可随时删除重建。

真相永远在 ``runs/<id>/run.yaml``；这里只缓存列表页要用的字段，避免每次请求都读几十个 yaml。
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from core import paths
from core.runs import list_runs, read_eval, read_health
from core.spec import RunSpec

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id        TEXT PRIMARY KEY,
    task_id       TEXT NOT NULL,
    status        TEXT NOT NULL,
    created_at    TEXT,
    updated_at    TEXT,
    fingerprint   TEXT,
    engine        TEXT,
    base_name     TEXT,
    rows          INTEGER DEFAULT 0,
    tokens_max    INTEGER DEFAULT 0,
    max_seq_len   INTEGER DEFAULT 0,
    epochs        INTEGER DEFAULT 0,
    batch_size    INTEGER DEFAULT 0,
    health        TEXT,
    intent_accuracy REAL,
    param_exact   REAL,
    parse_failure REAL,
    gate_passed   INTEGER,
    error_code    TEXT,
    error_message TEXT
);
CREATE INDEX IF NOT EXISTS idx_runs_task ON runs(task_id);
CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at DESC);
"""


class Index:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or paths.index_path()
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    # -- 写 ---------------------------------------------------------------- #
    def upsert(self, spec: RunSpec) -> None:
        health = read_health(spec.run_id)
        report = read_eval(spec.run_id)
        values = {
            "run_id": spec.run_id,
            "task_id": spec.task_id,
            "status": spec.status,
            "created_at": spec.created_at,
            "updated_at": spec.updated_at,
            "fingerprint": spec.fingerprint,
            "engine": spec.engine.name,
            "base_name": spec.base.name,
            "rows": spec.dataset.rows,
            "tokens_max": spec.dataset.tokens_max,
            "max_seq_len": spec.hyperparams.max_seq_len,
            "epochs": spec.hyperparams.epochs,
            "batch_size": spec.hyperparams.batch_size,
            "health": health.verdict if health else None,
            "intent_accuracy": report.overall.get("intent_accuracy") if report else None,
            "param_exact": report.overall.get("param_exact") if report else None,
            "parse_failure": report.overall.get("parse_failure") if report else None,
            "gate_passed": int(bool(report.gate.passed)) if report else None,
            "error_code": (spec.error or {}).get("code"),
            "error_message": (spec.error or {}).get("message"),
        }
        with self._lock, self._connect() as conn:
            conn.execute(
                f"INSERT INTO runs ({','.join(values)}) VALUES ({','.join('?' * len(values))}) "
                "ON CONFLICT(run_id) DO UPDATE SET "
                + ",".join(f"{k}=excluded.{k}" for k in values if k != "run_id"),
                list(values.values()),
            )

    def rebuild(self) -> int:
        """扫描 runs/ 全量重建（服务启动与 sqlite 被删后调用）。"""
        specs = list_runs()
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM runs")
        for spec in specs:
            self.upsert(spec)
        return len(specs)

    def delete(self, run_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))

    def prune(self) -> list[str]:
        """删掉 run 目录已经不存在（手工删过）的投影行，返回被清掉的 id。"""
        with self._connect() as conn:
            rows = conn.execute("SELECT run_id FROM runs").fetchall()
        missing = [row["run_id"] for row in rows if not paths.run_dir(row["run_id"]).exists()]
        if missing:
            with self._lock, self._connect() as conn:
                conn.executemany("DELETE FROM runs WHERE run_id = ?", [(rid,) for rid in missing])
        return missing

    # -- 读 ---------------------------------------------------------------- #
    def query(self, task_id: str | None = None, status: str | None = None, limit: int = 200) -> list[dict]:
        self.prune()
        sql = "SELECT * FROM runs"
        clauses, args = [], []
        if task_id:
            clauses.append("task_id = ?")
            args.append(task_id)
        if status:
            clauses.append("status = ?")
            args.append(status)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at DESC LIMIT ?"
        args.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, args).fetchall()
        return [_row_to_dict(row) for row in rows]

    def get(self, run_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is not None and not paths.run_dir(run_id).exists():
            self.delete(run_id)
            return None
        return _row_to_dict(row) if row else None

    def active(self) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM runs WHERE status IN ('queued','preparing','training','evaluating') "
                "ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
        if row is not None and not paths.run_dir(row["run_id"]).exists():
            self.delete(row["run_id"])
            return None
        return _row_to_dict(row) if row else None


def _row_to_dict(row: sqlite3.Row) -> dict:
    data = dict(row)
    gate = data.pop("gate_passed", None)
    data["gatePassed"] = None if gate is None else bool(gate)
    return data
