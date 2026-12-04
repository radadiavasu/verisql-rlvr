"""Benchmark Base vs GRPO LoRA vs LoRA+LangGraph retry (FR-6 / AC-4)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_HUB_KERNELS", "0")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent_graph import (  # noqa: E402
    DEFAULT_ADAPTER,
    DEFAULT_MODEL_ID,
    SqlPolicy,
    build_sql_prompt,
    extract_question,
    fetch_schema_text,
    run_agent,
)
from rewards import (  # noqa: E402
    extract_sql_block,
    format_reward_single,
    parse_expected_rows,
    rows_match,
)
from sandbox_sql import SandboxError, execute_readonly  # noqa: E402

DEFAULT_EVAL = ROOT / "data" / "eval.jsonl"
DEFAULT_OUT = ROOT / "BENCHMARK.md"


@dataclass
class ArmStats:
    name: str
    n: int = 0
    format_ok: int = 0
    exec_ok: int = 0
    exact_match: int = 0
    latencies: list[float] = field(default_factory=list)

    def add(
        self,
        *,
        format_ok: bool,
        exec_ok: bool,
        exact: bool,
        latency_s: float,
    ) -> None:
        self.n += 1
        self.format_ok += int(format_ok)
        self.exec_ok += int(exec_ok)
        self.exact_match += int(exact)
        self.latencies.append(latency_s)

    def pct(self, num: int) -> float:
        return 100.0 * num / self.n if self.n else 0.0

    def avg_latency(self) -> float:
        return sum(self.latencies) / len(self.latencies) if self.latencies else 0.0


def load_eval(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def score_completion(
    completion: str,
    db_path: str,
    expected_rows_json: str,
) -> tuple[bool, bool, bool, str]:
    format_ok = format_reward_single(completion) == 0.5
    sql = extract_sql_block(completion)
    if not sql:
        # Accept bare SELECT for execution metrics (format still fails).
        import re

        m = re.search(r"(SELECT\b[\s\S]+)", completion, re.IGNORECASE)
        sql = m.group(1).strip() if m else None
    if not sql:
        return format_ok, False, False, ""
    try:
        result = execute_readonly(db_path, sql)
        exec_ok = True
        exact = rows_match(result.rows, parse_expected_rows(expected_rows_json))
    except SandboxError:
        exec_ok = False
        exact = False
    return format_ok, exec_ok, exact, sql


def eval_single_shot(
    policy: SqlPolicy,
    examples: list[dict[str, Any]],
    *,
    use_adapter: bool,
    arm_name: str,
) -> ArmStats:
    stats = ArmStats(name=arm_name)
    for i, ex in enumerate(examples, start=1):
        question = extract_question(ex["prompt"])
        schema = fetch_schema_text(ex["db_path"])
        prompt = build_sql_prompt(question, schema)
        t0 = time.perf_counter()
        completion = policy.generate(prompt, use_adapter=use_adapter)
        latency = time.perf_counter() - t0
        format_ok, exec_ok, exact, _sql = score_completion(
            completion, ex["db_path"], ex["expected_rows_json"]
        )
        stats.add(format_ok=format_ok, exec_ok=exec_ok, exact=exact, latency_s=latency)
        print(
            f"[{arm_name}] {i}/{len(examples)} "
            f"fmt={int(format_ok)} exec={int(exec_ok)} exact={int(exact)} "
            f"{latency:.1f}s"
        )
    return stats


def eval_langgraph(
    policy: SqlPolicy,
    examples: list[dict[str, Any]],
    *,
    arm_name: str,
) -> ArmStats:
    stats = ArmStats(name=arm_name)
    for i, ex in enumerate(examples, start=1):
        t0 = time.perf_counter()
        state = run_agent(
            extract_question(ex["prompt"]),
            ex["db_path"],
            policy,
            use_adapter=True,
            enable_retry=True,
        )
        latency = time.perf_counter() - t0
        completion = state.get("raw_completion") or ""
        format_ok = format_reward_single(completion) == 0.5
        exec_ok = not bool(state.get("sql_error")) and bool(state.get("generated_sql"))
        exact = False
        if exec_ok:
            exact = rows_match(
                state.get("query_rows") or [],
                parse_expected_rows(ex["expected_rows_json"]),
            )
        stats.add(format_ok=format_ok, exec_ok=exec_ok, exact=exact, latency_s=latency)
        print(
            f"[{arm_name}] {i}/{len(examples)} "
            f"fmt={int(format_ok)} exec={int(exec_ok)} exact={int(exact)} "
            f"attempts={state.get('attempt_count')} {latency:.1f}s"
        )
    return stats


def render_markdown(arms: list[ArmStats], *, model_id: str, n: int) -> str:
    lines = [
        "# VeriSQL GRPO Agent — Benchmark",
        "",
        f"- Model: `{model_id}`",
        f"- Eval set: `data/eval.jsonl` ({n} examples)",
        f"- Adapter: `outputs/grpo-sql-agent/final/`",
        "",
        "| Arm | Format Compliance % | Valid SQL Execution % | Exact Result Match % | Avg Latency (s) |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in arms:
        lines.append(
            f"| {arm.name} | {arm.pct(arm.format_ok):.1f} | {arm.pct(arm.exec_ok):.1f} | "
            f"{arm.pct(arm.exact_match):.1f} | {arm.avg_latency():.2f} |"
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- **Base Model (Single-Shot):** adapter disabled.",
            "- **GRPO LoRA (Single-Shot):** one generation with the trained adapter.",
            "- **GRPO LoRA + LangGraph Retry:** schema tool + up to 2 generate attempts with error feedback.",
            "- Exact match uses normalized row comparison (float/type tolerant).",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate VeriSQL arms and write BENCHMARK.md")
    p.add_argument("--eval-file", type=Path, default=DEFAULT_EVAL)
    p.add_argument("--output", type=Path, default=DEFAULT_OUT)
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    p.add_argument("--limit", type=int, default=None, help="Optional subset for smoke runs")
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument(
        "--skip-base",
        action="store_true",
        help="Skip base-model arm (debug).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    examples = load_eval(args.eval_file, limit=args.limit)
    if not examples:
        raise SystemExit(f"No eval examples in {args.eval_file}")

    print(f"Loading policy (4-bit) model={args.model_id} adapter={args.adapter}")
    policy = SqlPolicy(
        model_id=args.model_id,
        adapter_path=args.adapter,
        base_only=False,
        max_new_tokens=args.max_new_tokens,
    )

    arms: list[ArmStats] = []
    if not args.skip_base:
        arms.append(
            eval_single_shot(
                policy,
                examples,
                use_adapter=False,
                arm_name="Base Model (Single-Shot)",
            )
        )
    arms.append(
        eval_single_shot(
            policy,
            examples,
            use_adapter=True,
            arm_name="GRPO LoRA (Single-Shot)",
        )
    )
    arms.append(
        eval_langgraph(
            policy,
            examples,
            arm_name="GRPO LoRA + LangGraph Retry",
        )
    )

    md = render_markdown(arms, model_id=args.model_id, n=len(examples))
    args.output.write_text(md, encoding="utf-8")
    print(f"\nWrote {args.output}")
    print(md)


if __name__ == "__main__":
    main()
