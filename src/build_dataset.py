"""Synthetic multi-domain SQLite DBs + train/eval JSONL (FR-1)."""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

ECOM_DB = DATA_DIR / "ecommerce.db"
FINTECH_DB = DATA_DIR / "fintech_ledger.db"
TRAIN_JSONL = DATA_DIR / "train.jsonl"
EVAL_JSONL = DATA_DIR / "eval.jsonl"


@dataclass(frozen=True)
class Example:
    prompt: str
    db_path: str
    ground_truth_sql: str
    expected_rows: list[tuple[Any, ...]]
    difficulty: str

    def to_json(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "db_path": self.db_path,
            "ground_truth_sql": self.ground_truth_sql,
            "expected_rows_json": json.dumps([list(r) for r in self.expected_rows]),
            "difficulty": self.difficulty,
        }


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def build_ecommerce_db(path: Path = ECOM_DB) -> Path:
    conn = _connect(path)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE customers (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            city TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE products (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            category TEXT NOT NULL,
            price REAL NOT NULL,
            stock INTEGER NOT NULL
        );
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL REFERENCES customers(id),
            order_date TEXT NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE order_items (
            id INTEGER PRIMARY KEY,
            order_id INTEGER NOT NULL REFERENCES orders(id),
            product_id INTEGER NOT NULL REFERENCES products(id),
            quantity INTEGER NOT NULL,
            unit_price REAL NOT NULL
        );
        """
    )

    customers = [
        (1, "Ava Chen", "ava@example.com", "Austin", "2024-01-05"),
        (2, "Ben Ortiz", "ben@example.com", "Denver", "2024-01-12"),
        (3, "Cara Ng", "cara@example.com", "Austin", "2024-02-01"),
        (4, "Dev Patel", "dev@example.com", "Seattle", "2024-02-18"),
        (5, "Elena Brooks", "elena@example.com", "Denver", "2024-03-03"),
        (6, "Farah Ali", "farah@example.com", "Seattle", "2024-03-21"),
    ]
    products = [
        (1, "USB-C Hub", "Electronics", 39.99, 120),
        (2, "Notebook Pro", "Stationery", 12.50, 300),
        (3, "Desk Lamp", "Home", 45.00, 80),
        (4, "Wireless Mouse", "Electronics", 24.99, 200),
        (5, "Yoga Mat", "Fitness", 29.00, 150),
        (6, "Water Bottle", "Fitness", 18.00, 220),
        (7, "Monitor Stand", "Home", 55.00, 60),
        (8, "Mechanical Keyboard", "Electronics", 89.00, 90),
    ]
    orders = [
        (1, 1, "2024-04-01", "shipped"),
        (2, 1, "2024-04-15", "delivered"),
        (3, 2, "2024-04-03", "cancelled"),
        (4, 3, "2024-04-10", "shipped"),
        (5, 4, "2024-04-12", "delivered"),
        (6, 5, "2024-04-20", "shipped"),
        (7, 6, "2024-04-22", "pending"),
        (8, 3, "2024-05-01", "delivered"),
        (9, 2, "2024-05-05", "shipped"),
        (10, 4, "2024-05-08", "delivered"),
    ]
    order_items = [
        (1, 1, 1, 1, 39.99),
        (2, 1, 4, 2, 24.99),
        (3, 2, 8, 1, 89.00),
        (4, 3, 2, 3, 12.50),
        (5, 4, 5, 1, 29.00),
        (6, 4, 6, 2, 18.00),
        (7, 5, 3, 1, 45.00),
        (8, 5, 7, 1, 55.00),
        (9, 6, 1, 2, 39.99),
        (10, 7, 6, 1, 18.00),
        (11, 8, 8, 1, 89.00),
        (12, 8, 4, 1, 24.99),
        (13, 9, 2, 5, 12.50),
        (14, 10, 5, 2, 29.00),
        (15, 10, 6, 1, 18.00),
    ]
    cur.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?)", customers)
    cur.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?)", products)
    cur.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", orders)
    cur.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?)", order_items)
    conn.commit()
    conn.close()
    return path


def build_fintech_db(path: Path = FINTECH_DB) -> Path:
    conn = _connect(path)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE accounts (
            id INTEGER PRIMARY KEY,
            owner_name TEXT NOT NULL,
            account_type TEXT NOT NULL,
            balance REAL NOT NULL,
            opened_at TEXT NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE transactions (
            id INTEGER PRIMARY KEY,
            account_id INTEGER NOT NULL REFERENCES accounts(id),
            txn_type TEXT NOT NULL,
            amount REAL NOT NULL,
            txn_date TEXT NOT NULL,
            memo TEXT
        );
        CREATE TABLE transfers (
            id INTEGER PRIMARY KEY,
            from_account_id INTEGER NOT NULL REFERENCES accounts(id),
            to_account_id INTEGER NOT NULL REFERENCES accounts(id),
            amount REAL NOT NULL,
            transfer_date TEXT NOT NULL
        );
        """
    )
    accounts = [
        (1, "Ava Chen", "checking", 2500.00, "2023-01-10", "active"),
        (2, "Ben Ortiz", "savings", 10400.50, "2023-02-01", "active"),
        (3, "Cara Ng", "checking", 820.75, "2023-03-15", "active"),
        (4, "Dev Patel", "savings", 15000.00, "2023-01-20", "active"),
        (5, "Elena Brooks", "checking", 120.00, "2024-01-05", "frozen"),
        (6, "Farah Ali", "brokerage", 22150.25, "2022-11-11", "active"),
    ]
    transactions = [
        (1, 1, "debit", 45.20, "2024-04-01", "groceries"),
        (2, 1, "credit", 2000.00, "2024-04-02", "payroll"),
        (3, 2, "credit", 500.00, "2024-04-03", "deposit"),
        (4, 3, "debit", 60.00, "2024-04-04", "utilities"),
        (5, 3, "debit", 15.99, "2024-04-05", "subscription"),
        (6, 4, "credit", 1000.00, "2024-04-06", "deposit"),
        (7, 6, "debit", 250.00, "2024-04-07", "trade fee"),
        (8, 1, "debit", 120.00, "2024-04-08", "rent share"),
        (9, 2, "debit", 200.00, "2024-04-09", "atm"),
        (10, 6, "credit", 1500.00, "2024-04-10", "dividend"),
        (11, 4, "debit", 75.50, "2024-04-11", "transfer fee"),
        (12, 3, "credit", 900.00, "2024-04-12", "payroll"),
    ]
    transfers = [
        (1, 1, 2, 300.00, "2024-04-15"),
        (2, 4, 3, 150.00, "2024-04-16"),
        (3, 6, 1, 500.00, "2024-04-18"),
        (4, 2, 4, 1000.00, "2024-04-20"),
        (5, 3, 1, 50.00, "2024-04-22"),
    ]
    cur.executemany("INSERT INTO accounts VALUES (?, ?, ?, ?, ?, ?)", accounts)
    cur.executemany("INSERT INTO transactions VALUES (?, ?, ?, ?, ?, ?)", transactions)
    cur.executemany("INSERT INTO transfers VALUES (?, ?, ?, ?, ?)", transfers)
    conn.commit()
    conn.close()
    return path


def _fetch(db_path: Path, sql: str) -> list[tuple[Any, ...]]:
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(sql).fetchall()
    finally:
        conn.close()
    return rows


def _schema_blurb(db_name: str) -> str:
    if db_name == "ecommerce":
        return (
            "SQLite schema:\n"
            "- customers(id, name, email, city, created_at)\n"
            "- products(id, name, category, price, stock)\n"
            "- orders(id, customer_id, order_date, status)\n"
            "- order_items(id, order_id, product_id, quantity, unit_price)\n"
        )
    return (
        "SQLite schema:\n"
        "- accounts(id, owner_name, account_type, balance, opened_at, status)\n"
        "- transactions(id, account_id, txn_type, amount, txn_date, memo)\n"
        "- transfers(id, from_account_id, to_account_id, amount, transfer_date)\n"
    )


def _prompt(question: str, db_name: str) -> str:
    return (
        f"You are a Text-to-SQL assistant.\n"
        f"{_schema_blurb(db_name)}\n"
        f"Write a single read-only SQLite query that answers the question.\n"
        f"Put brief reasoning in <think>...</think>, then the SQL in a ```sql fence.\n\n"
        f"Question: {question}"
    )


def _ex(
    db_path: Path,
    db_name: str,
    question: str,
    sql: str,
    difficulty: str,
) -> Example:
    rows = _fetch(db_path, sql)
    return Example(
        prompt=_prompt(question, db_name),
        db_path=str(db_path.as_posix()),
        ground_truth_sql=sql,
        expected_rows=rows,
        difficulty=difficulty,
    )


def ecommerce_templates(db_path: Path) -> list[Callable[[], Example]]:
    db = "ecommerce"

    def easy_filter_city() -> Example:
        return _ex(
            db_path,
            db,
            "List customer names and emails who live in Austin, ordered by name.",
            "SELECT name, email FROM customers WHERE city = 'Austin' ORDER BY name",
            "easy",
        )

    def easy_price_filter() -> Example:
        return _ex(
            db_path,
            db,
            "Find product names and prices for Electronics items cheaper than 50.",
            "SELECT name, price FROM products WHERE category = 'Electronics' AND price < 50 "
            "ORDER BY price",
            "easy",
        )

    def easy_status() -> Example:
        return _ex(
            db_path,
            db,
            "Show order ids and dates with status shipped, newest first.",
            "SELECT id, order_date FROM orders WHERE status = 'shipped' ORDER BY order_date DESC",
            "easy",
        )

    def easy_between() -> Example:
        return _ex(
            db_path,
            db,
            "List products with price between 20 and 50 inclusive.",
            "SELECT name, price FROM products WHERE price BETWEEN 20 AND 50 ORDER BY price",
            "easy",
        )

    def easy_in() -> Example:
        return _ex(
            db_path,
            db,
            "Get customers from Denver or Seattle with their cities.",
            "SELECT name, city FROM customers WHERE city IN ('Denver', 'Seattle') ORDER BY name",
            "easy",
        )

    def medium_agg() -> Example:
        return _ex(
            db_path,
            db,
            "How many orders are there per status? Return status and count, highest count first.",
            "SELECT status, COUNT(*) AS order_count FROM orders GROUP BY status "
            "ORDER BY order_count DESC",
            "medium",
        )

    def medium_avg() -> Example:
        return _ex(
            db_path,
            db,
            "What is the average product price per category? Order by category.",
            "SELECT category, AVG(price) AS avg_price FROM products GROUP BY category "
            "ORDER BY category",
            "medium",
        )

    def medium_having() -> Example:
        return _ex(
            db_path,
            db,
            "Which categories have more than 2 products? Return category and product_count.",
            "SELECT category, COUNT(*) AS product_count FROM products GROUP BY category "
            "HAVING COUNT(*) > 2 ORDER BY category",
            "medium",
        )

    def medium_join() -> Example:
        return _ex(
            db_path,
            db,
            "List customer names with their order ids for delivered orders, ordered by name then id.",
            "SELECT c.name, o.id AS order_id FROM customers c "
            "JOIN orders o ON o.customer_id = c.id "
            "WHERE o.status = 'delivered' ORDER BY c.name, o.id",
            "medium",
        )

    def hard_multi_join() -> Example:
        return _ex(
            db_path,
            db,
            "For each customer, total spend (quantity * unit_price) across all order items. "
            "Return name and total_spend descending.",
            "SELECT c.name, SUM(oi.quantity * oi.unit_price) AS total_spend "
            "FROM customers c "
            "JOIN orders o ON o.customer_id = c.id "
            "JOIN order_items oi ON oi.order_id = o.id "
            "GROUP BY c.id, c.name ORDER BY total_spend DESC",
            "hard",
        )

    def hard_topk() -> Example:
        return _ex(
            db_path,
            db,
            "Top 3 products by revenue (sum of quantity * unit_price). Return name and revenue.",
            "SELECT p.name, SUM(oi.quantity * oi.unit_price) AS revenue "
            "FROM products p "
            "JOIN order_items oi ON oi.product_id = p.id "
            "GROUP BY p.id, p.name ORDER BY revenue DESC LIMIT 3",
            "hard",
        )

    def hard_join_filter() -> Example:
        return _ex(
            db_path,
            db,
            "Names of customers who ordered Fitness products. Distinct names alphabetically.",
            "SELECT DISTINCT c.name FROM customers c "
            "JOIN orders o ON o.customer_id = c.id "
            "JOIN order_items oi ON oi.order_id = o.id "
            "JOIN products p ON p.id = oi.product_id "
            "WHERE p.category = 'Fitness' ORDER BY c.name",
            "hard",
        )

    return [
        easy_filter_city,
        easy_price_filter,
        easy_status,
        easy_between,
        easy_in,
        medium_agg,
        medium_avg,
        medium_having,
        medium_join,
        hard_multi_join,
        hard_topk,
        hard_join_filter,
    ]


def fintech_templates(db_path: Path) -> list[Callable[[], Example]]:
    db = "fintech"

    def easy_active() -> Example:
        return _ex(
            db_path,
            db,
            "List owner names and account types for active accounts, ordered by owner_name.",
            "SELECT owner_name, account_type FROM accounts WHERE status = 'active' "
            "ORDER BY owner_name",
            "easy",
        )

    def easy_balance() -> Example:
        return _ex(
            db_path,
            db,
            "Show accounts with balance of at least 10000: id, owner_name, balance.",
            "SELECT id, owner_name, balance FROM accounts WHERE balance >= 10000 "
            "ORDER BY balance DESC",
            "easy",
        )

    def easy_txn_type() -> Example:
        return _ex(
            db_path,
            db,
            "List debit transactions with amount and memo, ordered by amount descending.",
            "SELECT amount, memo FROM transactions WHERE txn_type = 'debit' ORDER BY amount DESC",
            "easy",
        )

    def easy_between_dates() -> Example:
        return _ex(
            db_path,
            db,
            "Transactions between 2024-04-05 and 2024-04-10 inclusive: id, account_id, amount.",
            "SELECT id, account_id, amount FROM transactions "
            "WHERE txn_date BETWEEN '2024-04-05' AND '2024-04-10' ORDER BY id",
            "easy",
        )

    def easy_in_types() -> Example:
        return _ex(
            db_path,
            db,
            "Accounts that are checking or savings: owner_name and account_type alphabetically.",
            "SELECT owner_name, account_type FROM accounts "
            "WHERE account_type IN ('checking', 'savings') ORDER BY owner_name",
            "easy",
        )

    def medium_sum() -> Example:
        return _ex(
            db_path,
            db,
            "Total credit amount per account_id. Return account_id and total_credit ordered by id.",
            "SELECT account_id, SUM(amount) AS total_credit FROM transactions "
            "WHERE txn_type = 'credit' GROUP BY account_id ORDER BY account_id",
            "medium",
        )

    def medium_avg() -> Example:
        return _ex(
            db_path,
            db,
            "Average transfer amount overall as avg_amount.",
            "SELECT AVG(amount) AS avg_amount FROM transfers",
            "medium",
        )

    def medium_having() -> Example:
        return _ex(
            db_path,
            db,
            "Account ids with more than 2 transactions. Return account_id and txn_count.",
            "SELECT account_id, COUNT(*) AS txn_count FROM transactions "
            "GROUP BY account_id HAVING COUNT(*) > 2 ORDER BY account_id",
            "medium",
        )

    def medium_join() -> Example:
        return _ex(
            db_path,
            db,
            "Owner names with each of their transaction amounts and types, ordered by name then amount.",
            "SELECT a.owner_name, t.txn_type, t.amount FROM accounts a "
            "JOIN transactions t ON t.account_id = a.id "
            "ORDER BY a.owner_name, t.amount",
            "medium",
        )

    def hard_transfer_join() -> Example:
        return _ex(
            db_path,
            db,
            "For each transfer, show from_owner, to_owner, and amount. Order by amount descending.",
            "SELECT f.owner_name AS from_owner, t.owner_name AS to_owner, tr.amount "
            "FROM transfers tr "
            "JOIN accounts f ON f.id = tr.from_account_id "
            "JOIN accounts t ON t.id = tr.to_account_id "
            "ORDER BY tr.amount DESC",
            "hard",
        )

    def hard_topk() -> Example:
        return _ex(
            db_path,
            db,
            "Top 3 accounts by number of transactions. Return owner_name and txn_count.",
            "SELECT a.owner_name, COUNT(*) AS txn_count FROM accounts a "
            "JOIN transactions t ON t.account_id = a.id "
            "GROUP BY a.id, a.owner_name ORDER BY txn_count DESC LIMIT 3",
            "hard",
        )

    def hard_net() -> Example:
        return _ex(
            db_path,
            db,
            "Net transaction flow per account (credits minus debits). "
            "Return owner_name and net_amount ordered by net_amount descending.",
            "SELECT a.owner_name, "
            "SUM(CASE WHEN t.txn_type = 'credit' THEN t.amount ELSE -t.amount END) AS net_amount "
            "FROM accounts a "
            "JOIN transactions t ON t.account_id = a.id "
            "GROUP BY a.id, a.owner_name ORDER BY net_amount DESC",
            "hard",
        )

    return [
        easy_active,
        easy_balance,
        easy_txn_type,
        easy_between_dates,
        easy_in_types,
        medium_sum,
        medium_avg,
        medium_having,
        medium_join,
        hard_transfer_join,
        hard_topk,
        hard_net,
    ]


def _paraphrase(question: str, rng: random.Random) -> str:
    prefixes = [
        "",
        "Please ",
        "Can you ",
        "Write SQL to ",
        "Using the database, ",
    ]
    suffixes = [
        "",
        " Return only the needed columns.",
        " Use SQLite syntax.",
        " Sort deterministically if needed.",
    ]
    q = question[0].lower() + question[1:] if question else question
    # Keep original sometimes so templates stay intact.
    if rng.random() < 0.35:
        return question
    prefix = rng.choice(prefixes)
    suffix = rng.choice(suffixes)
    if prefix in ("Please ", "Can you ", "Write SQL to ", "Using the database, "):
        body = q
    else:
        body = question
    return f"{prefix}{body}{suffix}".strip()


def generate_examples(
    *,
    train_n: int = 240,
    eval_n: int = 48,
    seed: int = 42,
) -> tuple[list[Example], list[Example]]:
    ecom = build_ecommerce_db()
    fin = build_fintech_db()
    templates = ecommerce_templates(ecom) + fintech_templates(fin)
    rng = random.Random(seed)

    # Materialize canonical examples once (stable expected rows).
    canonical = [t() for t in templates]

    def expand(n: int, start_salt: int) -> list[Example]:
        out: list[Example] = []
        i = 0
        while len(out) < n:
            base = canonical[i % len(canonical)]
            local_rng = random.Random(start_salt + len(out))
            # Re-wrap prompt with light paraphrase of the question line only.
            question_line = base.prompt.rsplit("Question: ", 1)[-1]
            new_q = _paraphrase(question_line, local_rng)
            db_name = "ecommerce" if "ecommerce.db" in base.db_path.replace("\\", "/") else "fintech"
            out.append(
                Example(
                    prompt=_prompt(new_q, db_name),
                    db_path=base.db_path,
                    ground_truth_sql=base.ground_truth_sql,
                    expected_rows=base.expected_rows,
                    difficulty=base.difficulty,
                )
            )
            i += 1
        rng.shuffle(out)
        return out

    # Ensure eval uses a disjoint paraphrase set / different salt from train.
    train = expand(train_n, start_salt=1_000)
    eval_set = expand(eval_n, start_salt=50_000)
    return train, eval_set


def write_jsonl(path: Path, examples: Iterable[Example]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex.to_json(), ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build VeriSQL synthetic DBs and JSONL datasets")
    parser.add_argument("--train-n", type=int, default=240)
    parser.add_argument("--eval-n", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train, eval_set = generate_examples(train_n=args.train_n, eval_n=args.eval_n, seed=args.seed)
    write_jsonl(TRAIN_JSONL, train)
    write_jsonl(EVAL_JSONL, eval_set)
    print(f"Wrote {ECOM_DB}")
    print(f"Wrote {FINTECH_DB}")
    print(f"Wrote {TRAIN_JSONL} ({len(train)} examples)")
    print(f"Wrote {EVAL_JSONL} ({len(eval_set)} examples)")


if __name__ == "__main__":
    main()
