# VeriSQL-RLVR

**Ask a database a question in plain English. The system writes SQL, runs it safely, and returns real rows — then learns from whether those answers were correct.**

**Repo:** [github.com/radadiavasu/verisql-rlvr](https://github.com/radadiavasu/verisql-rlvr)

---

## For everyone (non-technical overview)

### The problem
Companies store important information in databases. Asking those databases questions usually requires **SQL** (a query language). Most people don’t write SQL. AI chatbots can try, but small/cheap models often:

- invent columns or tables that don’t exist  
- write SQL that crashes  
- return an answer that *looks* right but is wrong  

That’s risky if you’re making business decisions from the answer.

### What we built
A complete mini research system that does three things:

1. **Turns a natural-language question into SQL** (using a small open-source AI model)  
2. **Checks the SQL safely** in a read-only SQLite sandbox (no deleting/updating data)  
3. **Trains the model with verifiable rewards** — the model scores higher only when the SQL runs and the result matches the expected answer  

At runtime we also add a **self-correction loop**: if SQL fails, the agent sees the error and tries again (limited retries).

### Simple analogy
Think of a junior analyst who drafts a query, a supervisor who rejects unsafe/broken queries, and a scorecard that only rewards queries that produce the right table of results. Over time the analyst improves — and the supervisor still catches mistakes.

### What we actually demonstrated (honest results)
We compared three setups on the same 48 held-out questions:

| Setup | SQL runs successfully | Exact correct result |
|------|------------------------:|---------------------:|
| Base model alone | 75.0% | 16.7% |
| After GRPO training (single try) | 75.0% | 16.7% |
| Trained model + retry agent | **91.7%** | **20.8%** |

**Takeaway today:** the **retry agent** clearly helps (more queries run, slightly more exact matches). After 100 training steps, the trained model alone did **not** yet beat the base model on exact answers. That’s a real research finding, not a failure of the pipeline — the training/eval stack works; the policy still needs stronger training.

### Who this is for
- **Product / research readers:** see a full RL-for-agents story with measurable outcomes  
- **Engineers:** clone, train on a consumer GPU, run demos and benchmarks  
- **Future paper work:** reproducible code + data + metrics ready to cite/expand  

---

## For technical readers

### One-sentence summary
End-to-end **Text-to-SQL agent** post-trained with **GRPO + RLVR** (execution-based rewards) via **4-bit QLoRA** on an **RTX 4060 8GB**, served with **LangGraph** (schema → generate → sandbox execute → retry → grounded answer).

### What’s in the repo
| Piece | Path | Role |
|------|------|------|
| Dataset + DBs | `data/`, `src/build_dataset.py` | Synthetic ecommerce + fintech SQLite DBs; train/eval JSONL |
| Safe executor | `src/sandbox_sql.py` | Blocks DML/DDL/multi-statement; timeout + row cap |
| Rewards | `src/rewards.py` | Format reward + verifiable SQL reward (exact row match) |
| Training | `src/train_grpo.py` | Hugging Face TRL `GRPOTrainer` + PEFT QLoRA |
| Agent | `src/agent_graph.py` | LangGraph runtime with retries |
| Eval | `src/eval_benchmark.py` | Base vs LoRA vs LoRA+retry → `BENCHMARK.md` |
| Demo CLI | `src/demo.py` | Ask a custom question over a DB |
| Spec | `product_requirements_document_verisql_grpo_agent.md` | Full PRD / acceptance criteria |

### Architecture

```text
OFFLINE (learning)
  prompts + schemas
       → GRPO (4 rollouts / prompt)
       → reward = format + execute + row match
       → save LoRA adapter

RUNTIME (answering)
  user question
       → fetch schema
       → generate SQL
       → execute in read-only sandbox
       → on error: retry (max 2 attempts) with error feedback
       → return answer grounded in returned rows
```

### Reward contract (RLVR)
| Outcome | Score |
|--------|------:|
| `<think>...</think>` + ```sql``` format | +0.5 |
| Missing / unsafe SQL | -0.5 |
| Syntax/runtime error | -0.25 |
| Runs but wrong rows | +0.2 |
| Runs and exact normalized row match | +2.0 |

No bonus for verbosity (anti-reward-hacking).

### Hardware / training defaults
- Base model: `Qwen/Qwen2.5-Coder-1.5B-Instruct`  
- 4-bit NF4 QLoRA (`r=8`, `lora_alpha=16`)  
- `num_generations=4`, train `max_completion_length=256`  
- Target box: **RTX 4060 8GB + 16GB RAM**  
- Adapters are **not** committed (large/regenerable). Train locally; optional future Hugging Face Hub upload.

### Results snapshot
Full table: [`BENCHMARK.md`](./BENCHMARK.md)

- Valid execution: **75.0% → 91.7%** with LangGraph retry  
- Exact match: **16.7% → 20.8%** with retry  
- LoRA single-shot currently **ties** base (100 GRPO steps)  
- Format compliance stayed ~0% (outputs often miss full `<think>`+fence / hit length caps)

### Setup

```powershell
git clone https://github.com/radadiavasu/verisql-rlvr.git
cd verisql-rlvr

python -m venv .venv
.\.venv\Scripts\Activate.ps1

# CUDA PyTorch required for QLoRA on NVIDIA
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### Quick start

```powershell
# Rebuild data (optional — data/ is already included)
python src/build_dataset.py

# Tests
python -m pytest tests/ -q

# Train (smoke, then longer run)
python src/train_grpo.py --max-steps 5
python src/train_grpo.py --max-steps 100

# Demo
python src/demo.py --db data/ecommerce.db --query "List customers in Austin with emails"

# Benchmark → writes BENCHMARK.md
python src/eval_benchmark.py
```

### Acceptance criteria
| ID | Criterion | Check |
|---|---|---|
| AC-1 | Safe SQLite sandbox | `pytest tests/test_sandbox.py` |
| AC-2 | Deterministic rewards | `pytest tests/test_rewards.py` |
| AC-3 | GRPO trains without OOM; adapter + metrics saved | `outputs/grpo-sql-agent/final/` |
| AC-4 | Benchmark comparison | `BENCHMARK.md` |
| AC-5 | CLI demo | `python src/demo.py ...` |

### Limitations (important)
- Exact-match accuracy is still low; this is an early research prototype, not production BI.  
- 100 GRPO steps on 1.5B + 256-token completions is a constrained setting; more training / less clipping should be explored.  
- Synthetic DBs only (ecommerce + fintech ledger) — not Spider/BIRD-scale yet.  
- Trained weights are local-only unless you publish them separately.

### Roadmap ideas
- Longer GRPO runs / larger completion budget  
- Stronger dataset diversity  
- Publish LoRA adapter on Hugging Face Hub  
- Formal write-up / paper once single-shot gains are clear  

---

## License / citation

This repository is a research engineering artifact. If you use it, please link the GitHub repo. A formal paper citation will be added when a write-up is published.
