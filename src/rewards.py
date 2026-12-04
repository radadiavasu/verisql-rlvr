"""Deterministic verifiable rewards for GRPO / RLVR (FR-3 / AC-2)."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Sequence

from sandbox_sql import SandboxError, execute_readonly, validate_readonly_sql

_THINK_THEN_SQL_RE = re.compile(
    r"<think>.*?</think>\s*```sql\s*(.*?)\s*```",
    re.IGNORECASE | re.DOTALL,
)
_SQL_BLOCK_RE = re.compile(
    r"```sql\s*(.*?)\s*```",
    re.IGNORECASE | re.DOTALL,
)

_FLOAT_ABS_TOL = 1e-6
_FLOAT_REL_TOL = 1e-6


def _completion_text(completion: Any) -> str:
    """Normalize TRL/chat-style completions to a plain string."""
    if completion is None:
        return ""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        parts: list[str] = []
        for msg in completion:
            if isinstance(msg, dict) and "content" in msg:
                parts.append(str(msg["content"]))
            else:
                parts.append(str(msg))
        return "\n".join(parts)
    if isinstance(completion, dict) and "content" in completion:
        return str(completion["content"])
    return str(completion)


def extract_sql_block(completion: Any) -> str | None:
    """Return the first ```sql``` fenced body, or None if missing/empty."""
    text = _completion_text(completion)
    match = _SQL_BLOCK_RE.search(text)
    if not match:
        return None
    sql = match.group(1).strip()
    return sql or None


def format_reward_single(completion: Any) -> float:
    """+0.5 if <think>...</think> is followed by a ```sql``` block; else 0.0."""
    text = _completion_text(completion)
    match = _THINK_THEN_SQL_RE.search(text)
    if not match:
        return 0.0
    if not match.group(1).strip():
        return 0.0
    return 0.5


def _normalize_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        # Unify ints/floats so 1 and 1.0 compare equal.
        return float(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def normalize_rows(rows: Sequence[Sequence[Any]] | Sequence[Any]) -> list[tuple[Any, ...]]:
    """Normalize row sets for deterministic comparison (types/floats)."""
    normalized: list[tuple[Any, ...]] = []
    for row in rows:
        if isinstance(row, (list, tuple)):
            normalized.append(tuple(_normalize_value(v) for v in row))
        else:
            normalized.append((_normalize_value(row),))
    return normalized


def _values_equal(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return math.isclose(a, b, rel_tol=_FLOAT_REL_TOL, abs_tol=_FLOAT_ABS_TOL)
    return a == b


def rows_match(
    actual: Sequence[Sequence[Any]] | Sequence[Any],
    expected: Sequence[Sequence[Any]] | Sequence[Any],
) -> bool:
    """Ordered exact match after normalizing floats/types."""
    left = normalize_rows(actual)
    right = normalize_rows(expected)
    if len(left) != len(right):
        return False
    for row_a, row_b in zip(left, right):
        if len(row_a) != len(row_b):
            return False
        if not all(_values_equal(x, y) for x, y in zip(row_a, row_b)):
            return False
    return True


def parse_expected_rows(expected_rows: Any) -> list[tuple[Any, ...]]:
    """Accept JSON string, list-of-lists, or already-normalized rows."""
    if expected_rows is None:
        return []
    raw = expected_rows
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, list):
        raise TypeError("expected_rows must be a list or JSON list string")
    return normalize_rows(raw)


def verifiable_sql_reward_single(
    completion: Any,
    *,
    db_path: str,
    expected_rows: Any,
) -> float:
    """
    Score one completion against a DB + expected rows.

    -0.5  no SQL block / unsafe SQL
    -0.25 syntax or runtime execution error
    +0.2  executes but rows do not match
    +2.0  executes and normalized rows match
    """
    sql = extract_sql_block(completion)
    if sql is None:
        return -0.5

    try:
        validate_readonly_sql(sql)
    except SandboxError:
        return -0.5

    try:
        result = execute_readonly(db_path, sql)
    except SandboxError:
        return -0.25

    expected = parse_expected_rows(expected_rows)
    if rows_match(result.rows, expected):
        return 2.0
    return 0.2


def format_reward(completions: list[Any], **kwargs: Any) -> list[float]:
    """TRL-compatible batched format reward (no length/verbosity bonus)."""
    del kwargs  # ignore unused columns / length signals on purpose
    return [format_reward_single(c) for c in completions]


def verifiable_sql_reward(
    completions: list[Any],
    db_path: list[str] | str | None = None,
    expected_rows_json: list[Any] | str | None = None,
    **kwargs: Any,
) -> list[float]:
    """
    TRL-compatible batched verifiable SQL reward.

    Expects parallel dataset columns: `db_path`, `expected_rows_json`.
    """
    del kwargs
    n = len(completions)

    if isinstance(db_path, list):
        db_paths = db_path
    elif isinstance(db_path, str):
        db_paths = [db_path] * n
    else:
        raise ValueError("db_path is required for verifiable_sql_reward")

    if isinstance(expected_rows_json, list):
        expected_list = expected_rows_json
    elif expected_rows_json is not None:
        expected_list = [expected_rows_json] * n
    else:
        raise ValueError("expected_rows_json is required for verifiable_sql_reward")

    if len(db_paths) != n or len(expected_list) != n:
        raise ValueError("db_path / expected_rows_json length must match completions")

    return [
        verifiable_sql_reward_single(comp, db_path=db, expected_rows=exp)
        for comp, db, exp in zip(completions, db_paths, expected_list)
    ]
