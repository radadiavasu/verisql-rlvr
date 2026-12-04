"""CLI demo for the VeriSQL LangGraph agent (AC-5)."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "0")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent_graph import DEFAULT_ADAPTER, DEFAULT_MODEL_ID, SqlPolicy, run_agent  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Demo: ask a natural-language question over a SQLite DB")
    p.add_argument("--db", type=Path, default=ROOT / "data" / "ecommerce.db")
    p.add_argument(
        "--query",
        type=str,
        default="List customer names and emails who live in Austin, ordered by name.",
    )
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    p.add_argument("--base-only", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=384)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.db.is_file():
        raise SystemExit(f"DB not found: {args.db}")

    print(f"DB: {args.db}")
    print(f"Query: {args.query}")
    print(f"Mode: {'base-only' if args.base_only else 'GRPO LoRA + LangGraph retry'}")
    print("Loading model...")

    policy = SqlPolicy(
        model_id=args.model_id,
        adapter_path=None if args.base_only else args.adapter,
        base_only=args.base_only,
        max_new_tokens=args.max_new_tokens,
    )

    t0 = time.perf_counter()
    result = run_agent(
        args.query,
        args.db,
        policy,
        use_adapter=not args.base_only,
        enable_retry=True,
    )
    latency = time.perf_counter() - t0

    print("\n=== SQL ===")
    print(result.get("generated_sql") or "(none)")
    if result.get("sql_error"):
        print("\n=== SQL Error ===")
        print(result["sql_error"])
    print("\n=== Verified Rows / Answer ===")
    print(result.get("final_answer") or "(empty)")
    print(f"\nAttempts: {result.get('attempt_count')} | Latency: {latency:.2f}s")


if __name__ == "__main__":
    main()
