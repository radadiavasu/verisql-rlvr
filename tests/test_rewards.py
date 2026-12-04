"""AC-2: deterministic format + verifiable SQL rewards."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from build_dataset import build_ecommerce_db  # noqa: E402
from rewards import (  # noqa: E402
    extract_sql_block,
    format_reward,
    format_reward_single,
    rows_match,
    verifiable_sql_reward,
    verifiable_sql_reward_single,
)


def _completion(sql: str, *, with_think: bool = True) -> str:
    think = "<think>reason about the schema</think>\n" if with_think else ""
    return f"{think}```sql\n{sql}\n```"


@pytest.fixture(scope="module")
def ecom_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_ecommerce_db(tmp_path_factory.mktemp("data") / "ecommerce.db")


@pytest.fixture(scope="module")
def austin_expected(ecom_db: Path) -> list[list[str]]:
    # Matches seeded ecommerce data from build_dataset.
    return [["Ava Chen", "ava@example.com"], ["Cara Ng", "cara@example.com"]]


def test_extract_sql_block() -> None:
    text = _completion("SELECT 1")
    assert extract_sql_block(text) == "SELECT 1"
    assert extract_sql_block("no fence here") is None
    assert extract_sql_block("```sql\n\n```") is None


def test_format_reward_positive() -> None:
    assert format_reward_single(_completion("SELECT 1")) == 0.5


def test_format_reward_requires_think_before_sql() -> None:
    assert format_reward_single(_completion("SELECT 1", with_think=False)) == 0.0
    assert format_reward_single("```sql\nSELECT 1\n```\n<think>late</think>") == 0.0


def test_format_reward_empty_sql_block() -> None:
    assert format_reward_single("<think>x</think>\n```sql\n\n```") == 0.0


def test_format_reward_batched_ignores_length() -> None:
    short = _completion("SELECT 1")
    long = short + ("\n# padding\n" * 50)
    assert format_reward([short, long]) == [0.5, 0.5]


def test_rows_match_normalizes_floats_and_ints() -> None:
    assert rows_match([(1, 2.0)], [[1.0, 2]])
    assert not rows_match([(1,)], [(2,)])


def test_verifiable_exact_match(ecom_db: Path, austin_expected: list[list[str]]) -> None:
    sql = "SELECT name, email FROM customers WHERE city = 'Austin' ORDER BY name"
    score = verifiable_sql_reward_single(
        _completion(sql),
        db_path=str(ecom_db),
        expected_rows=austin_expected,
    )
    assert score == 2.0


def test_verifiable_exact_match_from_json_string(
    ecom_db: Path, austin_expected: list[list[str]]
) -> None:
    sql = "SELECT name, email FROM customers WHERE city = 'Austin' ORDER BY name"
    score = verifiable_sql_reward_single(
        _completion(sql),
        db_path=str(ecom_db),
        expected_rows=json.dumps(austin_expected),
    )
    assert score == 2.0


def test_verifiable_wrong_rows_still_executes(
    ecom_db: Path, austin_expected: list[list[str]]
) -> None:
    sql = "SELECT name, email FROM customers WHERE city = 'Denver' ORDER BY name"
    score = verifiable_sql_reward_single(
        _completion(sql),
        db_path=str(ecom_db),
        expected_rows=austin_expected,
    )
    assert score == 0.2


def test_verifiable_syntax_error(ecom_db: Path, austin_expected: list[list[str]]) -> None:
    score = verifiable_sql_reward_single(
        _completion("SELEC name FROM customers"),
        db_path=str(ecom_db),
        expected_rows=austin_expected,
    )
    assert score == -0.25


def test_verifiable_missing_sql_block(ecom_db: Path, austin_expected: list[list[str]]) -> None:
    score = verifiable_sql_reward_single(
        "<think>no sql</think>",
        db_path=str(ecom_db),
        expected_rows=austin_expected,
    )
    assert score == -0.5


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM customers",
        "SELECT 1; SELECT 2",
        "DROP TABLE customers",
    ],
)
def test_verifiable_unsafe_sql(
    ecom_db: Path, austin_expected: list[list[str]], sql: str
) -> None:
    score = verifiable_sql_reward_single(
        _completion(sql),
        db_path=str(ecom_db),
        expected_rows=austin_expected,
    )
    assert score == -0.5


def test_verifiable_batched_trl_shape(ecom_db: Path, austin_expected: list[list[str]]) -> None:
    good = _completion(
        "SELECT name, email FROM customers WHERE city = 'Austin' ORDER BY name"
    )
    bad = _completion("SELEC boom")
    unsafe = _completion("DELETE FROM customers")
    scores = verifiable_sql_reward(
        [good, bad, unsafe],
        db_path=[str(ecom_db), str(ecom_db), str(ecom_db)],
        expected_rows_json=[
            json.dumps(austin_expected),
            json.dumps(austin_expected),
            json.dumps(austin_expected),
        ],
    )
    assert scores == [2.0, -0.25, -0.5]


def test_format_reward_chat_completion_shape() -> None:
    completion = [{"role": "assistant", "content": _completion("SELECT 1")}]
    assert format_reward([completion]) == [0.5]
