"""Isolated read-only SQLite execution sandbox (FR-2 / AC-1)."""

from __future__ import annotations

import re
import sqlite3
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_TIMEOUT_S = 2.0
DEFAULT_MAX_ROWS = 100

# Mutating / dangerous keywords blocked before execution.
_FORBIDDEN_RE = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|ATTACH|PRAGMA|VACUUM)\b",
    re.IGNORECASE,
)


class SandboxError(Exception):
    """Raised when SQL is rejected by sandbox policy or fails to execute safely."""


@dataclass(frozen=True)
class SandboxResult:
    rows: list[tuple[Any, ...]]
    columns: list[str]
    truncated: bool = False


def _normalize_sql(sql: str) -> str:
    if sql is None:
        raise SandboxError("SQL is empty")
    text = sql.strip()
    if not text:
        raise SandboxError("SQL is empty")
    return text


def validate_readonly_sql(sql: str) -> str:
    """Validate SQL is a single safe read-only statement. Returns cleaned SQL."""
    text = _normalize_sql(sql)

    # Allow one optional trailing semicolon; reject stacked / multi-statement.
    body = text.rstrip().rstrip(";").strip()
    if not body:
        raise SandboxError("SQL is empty")
    if ";" in body:
        raise SandboxError("Multi-statement SQL is not allowed")

    if _FORBIDDEN_RE.search(body):
        raise SandboxError("SQL contains forbidden mutating or dangerous keywords")

    return body


def _copy_db_to_temp(db_path: Path) -> Path:
    raw = db_path.read_bytes()
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.write(raw)
    tmp.flush()
    tmp.close()
    return Path(tmp.name)


def _execute_on_connection(
    conn: sqlite3.Connection,
    sql: str,
    max_rows: int,
) -> SandboxResult:
    conn.row_factory = None
    cursor = conn.execute(sql)
    columns = [desc[0] for desc in (cursor.description or [])]
    rows = cursor.fetchmany(max_rows + 1)
    truncated = len(rows) > max_rows
    if truncated:
        rows = rows[:max_rows]
    return SandboxResult(rows=rows, columns=columns, truncated=truncated)


def execute_readonly(
    db_path: str | Path,
    sql: str,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> SandboxResult:
    """
    Execute a single read-only SQL statement against an isolated DB copy.

    - Rejects DML/DDL/dangerous keywords and multi-statement queries.
    - Runs against a temporary file copy opened read-only (`mode=ro`).
    - Enforces a wall-clock timeout and caps returned rows.
    """
    path = Path(db_path)
    if not path.is_file():
        raise SandboxError(f"Database not found: {path}")

    safe_sql = validate_readonly_sql(sql)
    temp_path = _copy_db_to_temp(path)

    result_box: dict[str, Any] = {}
    error_box: dict[str, BaseException] = {}

    def _worker() -> None:
        uri = f"file:{temp_path.as_posix()}?mode=ro"
        try:
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            try:
                # Extra belt-and-suspenders on the connection itself.
                try:
                    conn.execute("PRAGMA query_only = ON")
                except sqlite3.Error:
                    pass
                result_box["result"] = _execute_on_connection(conn, safe_sql, max_rows)
            finally:
                conn.close()
        except BaseException as exc:  # noqa: BLE001 — surfaced to caller thread
            error_box["error"] = exc

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    thread.join(timeout=timeout_s)

    try:
        if thread.is_alive():
            raise SandboxError(f"SQL execution timed out after {timeout_s:.1f}s")
        if "error" in error_box:
            err = error_box["error"]
            if isinstance(err, SandboxError):
                raise err
            raise SandboxError(f"SQL execution failed: {err}") from err
        if "result" not in result_box:
            raise SandboxError("SQL execution failed: unknown error")
        return result_box["result"]
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
