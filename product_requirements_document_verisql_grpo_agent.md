# Product Requirements Document (PRD)

## Project Name: `verisql-grpo-agent` — Self-Improving SQL & Tool-Calling Agent via GRPO + Verifiable Rewards (RLVR)

---

## 1. Executive Summary & End Goal

Most GenAI projects rely solely on static prompt engineering or basic RAG pipelines, which frequently fail on strict schema adherence and multi-table SQL generation—especially when using smaller, cost-effective open-weights models.

### End Goal
Build an end-to-end, practical **Text-to-SQL & Tool-Calling Agent** powered by a small open-weights LLM (defaulting to `Qwen/Qwen2.5-Coder-1.5B-Instruct` or `0.5B-Instruct` with 4-bit QLoRA) that is **post-trained using GRPO (Group Relative Policy Optimization) and Verifiable Rewards (RLVR)**, and orchestrated at runtime using **LangGraph** with a safe SQLite execution sandbox and self-correction loop.

### Why This Matters (Portfolio & Career Value)
* Bridges **Reinforcement Learning (GRPO, KL guardrails, RLVR)** with **Agentic AI (LangGraph tool-use, structured outputs, error-recovery loops)**.
* Demonstrates measurable accuracy improvements on a constrained consumer GPU (**RTX 4060 8GB VRAM + 16GB System RAM**) without relying on expensive proprietary APIs.

---

## 2. Tech Stack & Hardware Constraints

* **Post-Training / RL Engine:** Hugging Face `TRL` (`GRPOTrainer`), `PEFT` (`LoraConfig` / QLoRA via `bitsandbytes`), `transformers`, `accelerate`, `PyTorch`
* **Agent Orchestration Framework:** `LangGraph` (stateful agent graph with schema lookup, SQL execution, and bounded retry loop)
* **Verification Sandbox:** Python `sqlite3` (read-only execution / isolated temp DB copy, multi-statement & DML/DDL blocking, timeout enforcement)
* **Data & Schemas:** Synthetic multi-table SQLite databases (`ecommerce.db`, `fintech_ledger.db`)
* **Testing & Evaluation:** `pytest` (sandbox & reward unit tests) + benchmark script (`Base Model` vs. `GRPO LoRA Adapter` vs. `GRPO LoRA + LangGraph Retry`)
* **Target Hardware Profile:** `RTX 4060 (8GB VRAM)` + `16GB RAM` — requires 4-bit QLoRA, `gradient_checkpointing=True`, small rollout group (`num_generations=4`), short completion cap (`256` tokens), and `dataloader_num_workers=0`.

---

## 3. System Architecture

```text
+-------------------------------------------------------------------+
|                     OFFLINE POST-TRAINING (RLVR)                  |
|                                                                   |
|  [Prompts + DB Schemas] ---> [GRPOTrainer (G=4 rollouts/prompt)]  |
|                                      |                            |
|                                      v                            |
|                        [Verifiable Reward Engine]                 |
|                        1. Format & Tag Check (+0.5)               |
|                        2. Safe SQLite Execution (+0.2 / -0.25)    |
|                        3. Normalized Row Match (+2.0)             |
|                                      |                            |
|                                      v                            |
|                     [Group-Relative Advantage + KL]               |
|                                      |                            |
|                                      v                            |
|             [Saved GRPO LoRA Adapter: outputs/.../final/]          |
+-------------------------------------------------------------------+
                                       |
                                       v
+-------------------------------------------------------------------+
|                   RUNTIME AGENT LOOP (LANGGRAPH)                  |
|                                                                   |
|  User Query ---> [Node 1: Inspect DB Schema Tool]                 |
|                         |                                         |
|                         v                                         |
|                  [Node 2: GRPO LoRA Policy Generates SQL]         |
|                         |                                         |
|                         v                                         |
|                  [Node 3: Execute in Read-Only Sandbox]           |
|                     /                        \                    |
|              (Success)                  (Syntax/Exec Error)       |
|                 /                              \                  |
|                v                                v                 |
|     [Node 4: Grounded Answer]       [Retry Loop (max 2 tries)]    |
+-------------------------------------------------------------------+
```

---

## 4. Functional Requirements

### FR-1: Synthetic Multi-Domain Database & Dataset Generator (`src/build_dataset.py`)
* Generate **2 realistic SQLite databases** (`data/ecommerce.db` and `data/fintech_ledger.db`) with foreign keys and clean seed rows.
* Generate `data/train.jsonl` (200–300 examples) and `data/eval.jsonl` (40–50 held-out examples) covering:
  * Filtering (`WHERE`, `BETWEEN`, `IN`)
  * Aggregations (`COUNT`, `SUM`, `AVG`, `GROUP BY`, `HAVING`)
  * Multi-table `JOIN`s and top-K sorting (`ORDER BY ... LIMIT`)
* Each JSONL record must contain: `prompt`, `db_path`, `ground_truth_sql`, `expected_rows_json`, and `difficulty`.

### FR-2: Isolated Read-Only SQLite Sandbox (`src/sandbox_sql.py`)
* Reject mutating or dangerous SQL keywords (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `ATTACH`, `PRAGMA`, `VACUUM`) and block stacked/multi-statement queries (`;`).
* Execute against a temporary copy or read-only SQLite connection (`file:...?mode=ro`) with a strict timeout (`2.0s`) and cap returned rows (`100 rows`).

### FR-3: Deterministic Verifiable Reward Functions (`src/rewards.py`)
* **Format Compliance (`format_reward`):** `+0.5` if response contains `<think>...</think>` followed by a valid ```` ```sql ... ``` ```` block; `0.0` otherwise.
* **Execution & Exact Result Match (`verifiable_sql_reward`):**
  * `-0.5` if no SQL block is found or query violates read-only/safety rules.
  * `-0.25` if SQL raises a syntax or runtime error.
  * `+0.2` if SQL executes cleanly without errors, but returned rows do not match `expected_rows`.
  * `+2.0` if SQL executes cleanly AND normalized rows match `expected_rows` (normalizing floats/types).
* **Anti-Reward-Hacking Guardrail:** No reward bonus for output length or verbosity.

### FR-4: GRPO + QLoRA Post-Training Pipeline (`src/train_grpo.py`)
* Default base model: `Qwen/Qwen2.5-Coder-1.5B-Instruct` (with `--model-id` support for `Qwen/Qwen2.5-Coder-0.5B-Instruct` or `3B-Instruct`).
* Use 4-bit QLoRA (`BitsAndBytesConfig` `nf4` + `LoraConfig(r=8, lora_alpha=16)`) with `gradient_checkpointing=True`, `optim="paged_adamw_8bit"`, `num_generations=4`, `max_completion_length=256`, and `dataloader_num_workers=0` for safe execution on `RTX 4060 8GB + 16GB RAM`.
* Save trained LoRA adapter and tokenizer to `outputs/grpo-sql-agent/final/` and log training metrics to `outputs/metrics.json`.

### FR-5: LangGraph Agentic Runtime (`src/agent_graph.py`)
* Load base model + saved LoRA adapter (`outputs/grpo-sql-agent/final/`) cleanly for inference (with a `--base-only` flag for comparison).
* Implement `AgentState` (`question`, `db_path`, `schema_context`, `generated_sql`, `sql_error`, `query_rows`, `attempt_count`, `final_answer`).
* **Nodes:** `fetch_schema` -> `generate_sql` -> `execute_sql` -> conditional retry (`attempt_count < 2` passes `sql_error` back to `generate_sql`) -> `synthesize_response` (strictly grounded in returned `query_rows`).

### FR-6: Automated Evaluation & Benchmark Report (`src/eval_benchmark.py`)
* Evaluate identical `data/eval.jsonl` queries across:
  1. **Base Model (Single-Shot)**
  2. **GRPO-Tuned LoRA Adapter (Single-Shot)**
  3. **GRPO-Tuned LoRA Adapter + LangGraph Self-Correction Loop**
* Write a Markdown comparison table to `BENCHMARK.md` reporting Format Compliance %, Valid SQL Execution %, Exact Result Match %, and Average Latency (s).

---

## 5. Acceptance Criteria (Definition of Done)

| ID | Criterion | Verification Method |
| :--- | :--- | :--- |
| **AC-1** | Sandbox blocks write/DDL/multi-statement queries and enforces timeout. | `pytest tests/test_sandbox.py` passes 100%. |
| **AC-2** | Reward functions assign deterministic scores across valid, wrong-row, error, and malformed outputs. | `pytest tests/test_rewards.py` passes 100%. |
| **AC-3** | GRPO training completes on `RTX 4060 8GB + 16GB RAM` without OOM, saving adapter to `outputs/grpo-sql-agent/final/` and metrics to `outputs/metrics.json`. | Smoke test + training run completes cleanly with non-zero `reward_std`. |
| **AC-4** | GRPO LoRA adapter improves over Base Model on `eval.jsonl`, with LangGraph retry aiding error recovery. | `python src/eval_benchmark.py` writes `BENCHMARK.md`. |
| **AC-5** | End-to-end CLI demo runs cleanly on custom questions. | `python src/demo.py --db data/ecommerce.db --query "..."` returns SQL + verified rows. |

---

## 6. Repository Directory Structure

```text
verisql-grpo-agent/
├── .gitignore
├── PRD.md
├── README.md
├── BENCHMARK.md
├── requirements.txt
├── data/
│   ├── ecommerce.db
│   ├── fintech_ledger.db
│   ├── train.jsonl
│   └── eval.jsonl
├── outputs/
│   └── grpo-sql-agent/
│       ├── final/
│       │   ├── adapter_config.json
│       │   └── adapter_model.safetensors
│       └── metrics.json
├── src/
│   ├── build_dataset.py
│   ├── sandbox_sql.py
│   ├── rewards.py
│   ├── train_grpo.py
│   ├── agent_graph.py
│   ├── eval_benchmark.py
│   └── demo.py
└── tests/
    ├── test_sandbox.py
    └── test_rewards.py
```

---

## 7. Step-by-Step Build Milestones (For Cursor Execution)

1. **Milestone 1 (Data & Sandbox):** Create `.gitignore`, `requirements.txt`, `src/build_dataset.py`, `src/sandbox_sql.py`, and `tests/test_sandbox.py`. Run `pytest tests/test_sandbox.py` (`AC-1`).
2. **Milestone 2 (Verifiable Rewards):** Create `src/rewards.py` and `tests/test_rewards.py`. Run `pytest tests/test_rewards.py` (`AC-2`).
3. **Milestone 3 (GRPO Post-Training):** Create `src/train_grpo.py`, run a quick smoke test (`--max-steps 5`), then run training and verify `outputs/grpo-sql-agent/final/` + `outputs/metrics.json` (`AC-3`).
4. **Milestone 4 (LangGraph Agent & Benchmark):** Create `src/agent_graph.py`, `src/eval_benchmark.py`, and `src/demo.py`. Generate `BENCHMARK.md` and finalize `README.md` (`AC-4`, `AC-5`).