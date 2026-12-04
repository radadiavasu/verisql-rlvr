"""LangGraph Text-to-SQL agent runtime (FR-5 / AC-5)."""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Literal, TypedDict

os.environ.setdefault("USE_HUB_KERNELS", "0")

import torch
from langgraph.graph import END, START, StateGraph
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rewards import extract_sql_block, format_reward_single  # noqa: E402
from sandbox_sql import SandboxError, execute_readonly  # noqa: E402

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
DEFAULT_ADAPTER = ROOT / "outputs" / "grpo-sql-agent" / "final"
MAX_RETRIES = 2  # attempt_count < 2 means up to 2 retries after first failure => 3 tries total?
# PRD: "conditional retry (attempt_count < 2 passes sql_error back to generate_sql)"
# So attempts 0 and 1 can retry after error; attempt_count increments each generate.
# Flow: generate (0) -> exec fail -> retry generate (1) -> exec fail -> retry generate (2)?
# "attempt_count < 2" means after first failure attempt_count becomes 1, can retry;
# after second failure attempt_count becomes 2, stop. So max 2 generate attempts? Or:
# Start attempt_count=0, generate, exec fail, if attempt_count < 2 then increment and retry.
# First fail: 0 < 2, increment to 1, regenerate. Second fail: 1 < 2, increment to 2, regenerate.
# Third fail: 2 < 2 false, synthesize. That's 3 generations. "max 2 tries" in architecture diagram says "Retry Loop (max 2 tries)".
# Diagram: Retry Loop (max 2 tries) — I'll interpret as max 2 total generate attempts (1 initial + 1 retry),
# matching attempt_count < 2 with increment-before-retry starting at 0:
# gen@0 -> fail -> count=1 (<2) -> gen@1 -> fail -> count=2 (not <2) -> stop.
# That's 2 generations. Good.


class AgentState(TypedDict, total=False):
    question: str
    db_path: str
    schema_context: str
    generated_sql: str
    sql_error: str
    query_rows: list[list[Any]]
    query_columns: list[str]
    attempt_count: int
    raw_completion: str
    final_answer: str


class SqlPolicy:
    """Loads base (optionally + LoRA) and generates SQL completions."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        adapter_path: str | Path | None = DEFAULT_ADAPTER,
        *,
        base_only: bool = False,
        max_new_tokens: int = 384,
        load_in_4bit: bool = True,
    ) -> None:
        self.model_id = model_id
        self.adapter_path = Path(adapter_path) if adapter_path else None
        self.base_only = base_only
        self.max_new_tokens = max_new_tokens
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        quant = None
        if load_in_4bit and self.device == "cuda":
            compute = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            quant = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute,
            )

        dtype = torch.bfloat16 if self.device == "cuda" and torch.cuda.is_bf16_supported() else (
            torch.float16 if self.device == "cuda" else torch.float32
        )
        model_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "use_kernels": False,
            "device_map": "auto" if self.device == "cuda" else None,
        }
        if quant is not None:
            model_kwargs["quantization_config"] = quant
        else:
            model_kwargs["torch_dtype"] = dtype

        self.model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        self._has_adapter = False
        if not base_only and self.adapter_path and self.adapter_path.exists():
            self.model = PeftModel.from_pretrained(self.model, str(self.adapter_path))
            self._has_adapter = True
            self.model.eval()
        else:
            self.model.eval()

        if self.device == "cpu":
            self.model.to("cpu")

    def generate(self, user_prompt: str, *, use_adapter: bool | None = None) -> str:
        """Generate assistant text for a user prompt."""
        messages = [{"role": "user", "content": user_prompt}]
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        want_adapter = self._has_adapter if use_adapter is None else (use_adapter and self._has_adapter)
        ctx = (
            self.model.disable_adapter()
            if (self._has_adapter and not want_adapter)
            else _nullcontext()
        )

        with torch.inference_mode(), ctx:
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        new_tokens = output_ids[0][inputs["input_ids"].shape[-1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


class _nullcontext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: Any) -> None:
        return None


def fetch_schema_text(db_path: str | Path) -> str:
    """Return CREATE TABLE DDL for all user tables (agent schema tool)."""
    path = Path(db_path)
    conn = sqlite3.connect(path)
    try:
        rows = conn.execute(
            "SELECT name, sql FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name"
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        return "(no tables found)"
    parts = [sql for _name, sql in rows if sql]
    return "\n\n".join(parts)


def extract_question(prompt_or_question: str) -> str:
    if "Question:" in prompt_or_question:
        return prompt_or_question.rsplit("Question:", 1)[-1].strip()
    return prompt_or_question.strip()


def build_sql_prompt(
    question: str,
    schema_context: str,
    *,
    sql_error: str | None = None,
    previous_sql: str | None = None,
) -> str:
    parts = [
        "You are a Text-to-SQL assistant for SQLite.",
        "Write a single read-only SELECT query.",
        "Put brief reasoning in <think>...</think>, then the SQL in a ```sql fence.",
        "",
        "Database schema:",
        schema_context,
        "",
        f"Question: {question}",
    ]
    if sql_error:
        parts.extend(
            [
                "",
                "Your previous SQL failed. Fix it.",
                f"Previous SQL:\n{previous_sql or '(none)'}",
                f"Error:\n{sql_error}",
            ]
        )
    return "\n".join(parts)


def build_agent(
    policy: SqlPolicy,
    *,
    use_adapter: bool = True,
    enable_retry: bool = True,
):
    """Compile LangGraph: schema -> generate -> execute -> (retry?) -> synthesize."""

    def fetch_schema(state: AgentState) -> AgentState:
        schema = fetch_schema_text(state["db_path"])
        return {
            "schema_context": schema,
            "attempt_count": int(state.get("attempt_count") or 0),
            "sql_error": "",
            "generated_sql": "",
            "query_rows": [],
            "query_columns": [],
            "raw_completion": "",
            "final_answer": "",
        }

    def generate_sql(state: AgentState) -> AgentState:
        prompt = build_sql_prompt(
            state["question"],
            state.get("schema_context") or "",
            sql_error=state.get("sql_error") or None,
            previous_sql=state.get("generated_sql") or None,
        )
        completion = policy.generate(prompt, use_adapter=use_adapter)
        sql = extract_sql_block(completion) or ""
        # Fallback: try bare SELECT if model skipped fences.
        if not sql:
            m = re.search(r"(SELECT\b[\s\S]+)", completion, re.IGNORECASE)
            if m:
                sql = m.group(1).strip()
        return {
            "raw_completion": completion,
            "generated_sql": sql,
            "attempt_count": int(state.get("attempt_count") or 0) + 1,
        }

    def execute_sql(state: AgentState) -> AgentState:
        sql = (state.get("generated_sql") or "").strip()
        if not sql:
            return {
                "sql_error": "No SQL found in model output",
                "query_rows": [],
                "query_columns": [],
            }
        try:
            result = execute_readonly(state["db_path"], sql)
            return {
                "sql_error": "",
                "query_rows": [list(r) for r in result.rows],
                "query_columns": list(result.columns),
            }
        except SandboxError as exc:
            return {
                "sql_error": str(exc),
                "query_rows": [],
                "query_columns": [],
            }

    def should_retry(state: AgentState) -> Literal["retry", "synthesize"]:
        if not enable_retry:
            return "synthesize"
        if state.get("sql_error") and int(state.get("attempt_count") or 0) < MAX_RETRIES:
            return "retry"
        return "synthesize"

    def synthesize_response(state: AgentState) -> AgentState:
        cols = state.get("query_columns") or []
        rows = state.get("query_rows") or []
        sql = state.get("generated_sql") or ""
        err = state.get("sql_error") or ""
        if err and not rows:
            answer = (
                f"Failed to answer after {state.get('attempt_count', 0)} attempt(s).\n"
                f"Last SQL:\n{sql}\n"
                f"Error: {err}"
            )
        else:
            preview = rows[:20]
            answer = {
                "sql": sql,
                "columns": cols,
                "rows": preview,
                "row_count": len(rows),
                "truncated": len(rows) > 20,
                "attempts": state.get("attempt_count", 0),
            }
            answer = json.dumps(answer, ensure_ascii=False, indent=2)
        return {"final_answer": answer}

    graph = StateGraph(AgentState)
    graph.add_node("fetch_schema", fetch_schema)
    graph.add_node("generate_sql", generate_sql)
    graph.add_node("execute_sql", execute_sql)
    graph.add_node("synthesize_response", synthesize_response)

    graph.add_edge(START, "fetch_schema")
    graph.add_edge("fetch_schema", "generate_sql")
    graph.add_edge("generate_sql", "execute_sql")
    graph.add_conditional_edges(
        "execute_sql",
        should_retry,
        {"retry": "generate_sql", "synthesize": "synthesize_response"},
    )
    graph.add_edge("synthesize_response", END)
    return graph.compile()


def run_agent(
    question: str,
    db_path: str | Path,
    policy: SqlPolicy,
    *,
    use_adapter: bool = True,
    enable_retry: bool = True,
) -> AgentState:
    app = build_agent(policy, use_adapter=use_adapter, enable_retry=enable_retry)
    initial: AgentState = {
        "question": extract_question(question),
        "db_path": str(Path(db_path)),
        "attempt_count": 0,
    }
    return app.invoke(initial)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run VeriSQL LangGraph agent")
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--query", type=str, required=True)
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    p.add_argument("--base-only", action="store_true")
    p.add_argument("--no-retry", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=384)
    return p.parse_args()


def main() -> None:
    args = parse_args()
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
        enable_retry=not args.no_retry,
    )
    latency = time.perf_counter() - t0
    print("=== Generated SQL ===")
    print(result.get("generated_sql") or "(none)")
    print("\n=== Final Answer ===")
    print(result.get("final_answer") or "")
    print(f"\nLatency: {latency:.2f}s | attempts={result.get('attempt_count')} | "
          f"format_ok={format_reward_single(result.get('raw_completion') or '') == 0.5}")


if __name__ == "__main__":
    main()
