# VeriSQL-RLVR

Self-improving **Text-to-SQL + tool-calling agent** post-trained with **GRPO + verifiable rewards (RLVR)** on a consumer GPU, then served with a **LangGraph** schema → SQL → sandbox → retry loop.

**Repo:** [github.com/radadiavasu/verisql-rlvr](https://github.com/radadiavasu/verisql-rlvr)

Research-oriented codebase: reproducible data, reward functions, training script, agent runtime, and benchmark tables. A write-up / paper can slot in later under `docs/` or as a linked PDF.

## Why

Small open-weight coder models often fail strict schema / multi-table SQL. This project shows a practical stack:

1. Synthetic multi-table SQLite DBs + prompts  
2. Deterministic rewards from real SQL execution  
3. GRPO + 4-bit QLoRA on **RTX 4060 8GB**  
4. Runtime self-correction with LangGraph  

## Setup

```powershell
git clone https://github.com/radadiavasu/verisql-rlvr.git
cd verisql-rlvr

python -m venv .venv
.\.venv\Scripts\Activate.ps1

# CUDA torch (required for QLoRA on NVIDIA)
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

> **Note:** Trained LoRA adapters under `outputs/` are **not** shipped in git (large / regenerable). Run `train_grpo.py` locally, or attach weights via Hugging Face Hub later if you publish them.

## Quick start

```powershell
# 1) Build DBs + train/eval JSONL
python src/build_dataset.py

# 2) Unit tests (AC-1, AC-2)
python -m pytest tests/ -q

# 3) Train (AC-3) — smoke then fuller run
python src/train_grpo.py --max-steps 5
python src/train_grpo.py --max-steps 100

# 4) Demo (AC-5)
python src/demo.py --db data/ecommerce.db --query "List customers in Austin with emails"

# 5) Benchmark Base vs LoRA vs LoRA+retry (AC-4)
python src/eval_benchmark.py
```

## Acceptance criteria

| ID | Criterion | Check |
|---|---|---|
| AC-1 | Safe SQLite sandbox | `pytest tests/test_sandbox.py` |
| AC-2 | Deterministic rewards | `pytest tests/test_rewards.py` |
| AC-3 | GRPO trains without OOM; adapter + metrics saved | `outputs/grpo-sql-agent/final/`, `metrics.json` |
| AC-4 | Benchmark comparison | `BENCHMARK.md` from `eval_benchmark.py` |
| AC-5 | CLI demo | `python src/demo.py ...` |

## Architecture

**Offline:** prompts → GRPO (`num_generations=4`) → format + verifiable SQL rewards → LoRA adapter  

**Runtime:** `fetch_schema` → `generate_sql` → `execute_sql` (read-only sandbox) → retry if `attempt_count < 2` → grounded `synthesize_response`

## Hardware defaults

- Model: `Qwen/Qwen2.5-Coder-1.5B-Instruct`
- 4-bit NF4 QLoRA (`r=8`, `alpha=16`)
- `num_generations=4`, training `max_completion_length=256`
- `dataloader_num_workers=0`

## Project layout

See `product_requirements_document_verisql_grpo_agent.md` for the full PRD.
