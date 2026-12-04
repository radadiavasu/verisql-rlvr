"""AC-1: sandbox blocks unsafe SQL and enforces timeout / row caps."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from build_dataset import build_ecommerce_db  # noqa: E402
from sandbox_sql import SandboxError, execute_readonly, validate_readonly_sql  # noqa: E402


@pytest.fixture(scope="module")
def ecom_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db_path = tmp_path_factory.mktemp("data") / "ecommerce.db"
    return build_ecommerce_db(db_path)


def test_validate_allows_simple_select() -> None:
    sql = validate_readonly_sql("SELECT id, name FROM customers WHERE city = 'Austin'")
    assert "SELECT" in sql.upper()


def test_validate_strips_trailing_semicolon() -> None:
    sql = validate_readonly_sql("SELECT 1;")
    assert sql == "SELECT 1"


def test_validate_rejects_multi_statement() -> None:
    with pytest.raises(SandboxError, match="Multi-statement"):
        validate_readonly_sql("SELECT 1; SELECT 2")


def test_validate_rejects_empty() -> None:
    with pytest.raises(SandboxError, match="empty"):
        validate_readonly_sql("   ")


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM customers",
        "UPDATE customers SET name = 'x'",
        "INSERT INTO customers VALUES (99, 'x', 'x@x.com', 'Austin', '2024-01-01')",
        "DROP TABLE customers",
        "ALTER TABLE customers ADD COLUMN x TEXT",
        "ATTACH DATABASE 'other.db' AS other",
        "PRAGMA table_info(customers)",
        "VACUUM",
        "delete from customers",  # case-insensitive
    ],
)
def test_validate_rejects_forbidden_keywords(sql: str) -> None:
    with pytest.raises(SandboxError, match="forbidden"):
        validate_readonly_sql(sql)


def test_execute_select_returns_rows(ecom_db: Path) -> None:
    result = execute_readonly(
        ecom_db,
        "SELECT name FROM customers WHERE city = 'Austin' ORDER BY name",
    )
    assert result.columns == ["name"]
    assert result.rows == [("Ava Chen",), ("Cara Ng",)]
    assert result.truncated is False


def test_execute_does_not_mutate_source_db(ecom_db: Path) -> None:
    before = sqlite3.connect(ecom_db).execute("SELECT COUNT(*) FROM customers").fetchone()[0]
    with pytest.raises(SandboxError):
        execute_readonly(ecom_db, "DELETE FROM customers")
    after = sqlite3.connect(ecom_db).execute("SELECT COUNT(*) FROM customers").fetchone()[0]
    assert before == after == 6


def test_execute_caps_rows(ecom_db: Path) -> None:
    result = execute_readonly(
        ecom_db,
        "SELECT id FROM order_items ORDER BY id",
        max_rows=5,
    )
    assert len(result.rows) == 5
    assert result.truncated is True


def test_execute_syntax_error_wrapped(ecom_db: Path) -> None:
    with pytest.raises(SandboxError, match="failed"):
        execute_readonly(ecom_db, "SELEC name FROM customers")


def test_execute_timeout(ecom_db: Path) -> None:
    heavy = """
    WITH RECURSIVE t(x) AS (
        SELECT 1
        UNION ALL
        SELECT x + 1 FROM t WHERE x < 50000000
    )
    SELECT COUNT(*) FROM t
    """
    with pytest.raises(SandboxError, match="timed out"):
        execute_readonly(ecom_db, heavy, timeout_s=0.2)


def test_missing_db_raises(tmp_path: Path) -> None:
    with pytest.raises(SandboxError, match="not found"):
        execute_readonly(tmp_path / "nope.db", "SELECT 1")
