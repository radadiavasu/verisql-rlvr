# VeriSQL-RLVR

**Teaching a small open-weight model to improve from verifiable outcomes — then wrapping it in an agent loop that can recover from its own mistakes.**

[github.com/radadiavasu/verisql-rlvr](https://github.com/radadiavasu/verisql-rlvr)

Most GenAI demos stop at prompting or RAG. This project is about the harder loop: **generate → verify against ground truth → reinforce → serve with tools and retries**, all on a **consumer GPU** (RTX 4060 8GB), without paid model APIs.

Text-to-SQL is the **testbed**, not the brand. We use SQL because correctness is objective: the query either runs safely and returns the right rows, or it doesn’t. That makes it a clean environment for **RLVR (reinforcement learning from verifiable rewards)** and for studying how much gain comes from **post-training** vs **agent scaffolding**.

---

## What this project is

A reproducible research stack that connects two layers:

1. **Offline learning (GRPO + QLoRA)**  
   A small coder model (`Qwen2.5-Coder-1.5B-Instruct`) is post-trained with group-relative policy optimization. Rewards come from real execution checks — format, safety, and exact result match — not from preference chat or an LLM judge.

2. **Online agent (LangGraph)**  
   At inference time the model is placed in a bounded tool loop: inspect schema → write SQL → execute in a read-only sandbox → retry on error → answer only from returned rows.

Together, that shows a practical pattern for **self-improving tool-using agents** under tight hardware constraints.

---

## Why it matters

| Without this stack | With this stack |
|---|---|
| “The model said so” | Outcome is checked against executable truth |
| Prompt-only fragile behavior | Policy can be updated from reward signal |
| Agent demos with no learning story | Clear split: **policy gain** vs **orchestration gain** |
| Needs big cloud GPUs / API keys | Runs with **4-bit QLoRA on 8GB VRAM** |

SQL is simply a domain where verification is cheap and strict. The same recipe can extend to other tool domains where rewards are programmatic (tests passing, schema-valid JSON, sandboxed code, etc.).

---

## What’s inside

| Component | Location | Purpose |
|------|------|------|
| Synthetic multi-table DBs + prompts | `data/`, `src/build_dataset.py` | Controllable environment for training & eval |
| Read-only execution sandbox | `src/sandbox_sql.py` | Safety + deterministic verification |
| Verifiable reward functions | `src/rewards.py` | RLVR signal (format + execute + row match) |
| GRPO + QLoRA trainer | `src/train_grpo.py` | Post-train the policy on consumer hardware |
| Tool-calling agent graph | `src/agent_graph.py` | Schema tool, execute, bounded retry |
| Three-way benchmark | `src/eval_benchmark.py` → `BENCHMARK.md` | Base vs LoRA vs LoRA+retry |
| CLI demo | `src/demo.py` | End-to-end question → verified rows |
| Product/research spec | `product_requirements_document_verisql_grpo_agent.md` | Scope & acceptance criteria |

---

## How the system works

```text
OFFLINE
  prompt + schema
    → sample G=4 completions (GRPO)
    → score with verifiable rewards
    → update LoRA adapters (+ KL guardrail)

RUNTIME
  question
    → fetch schema
    → generate structured attempt
    → execute in sandbox
    → on failure: retry with error context (bounded)
    → return answer grounded in tool output
```

### Reward design (RLVR)

| Signal | Score |
|------|------:|
| Required format (`<think>` + ```sql```) | +0.5 |
| Missing / unsafe query | -0.5 |
| Exec error | -0.25 |
| Runs, wrong rows | +0.2 |
| Runs, exact normalized match | +2.0 |

No length/verbosity bonus — reduces a common reward-hacking path.

---

## Results so far

Evaluated on 48 held-out prompts (`data/eval.jsonl`). Full table: [`BENCHMARK.md`](./BENCHMARK.md).

| Condition | Valid execution | Exact result match |
|------|----------------:|-------------------:|
| Base model (single shot) | 75.0% | 16.7% |
| GRPO LoRA (single shot) | 75.0% | 16.7% |
| GRPO LoRA + agent retry | **91.7%** | **20.8%** |

**Reading the result:** after 100 GRPO steps, **single-shot policy did not yet beat the base model**. The **agent retry loop** is what improved reliability (execution 75% → 92%, exact 17% → 21%). That separation is intentional: the benchmark exists to show *where* gains come from, not to overclaim training success.

Known constraints in this run: short completion budget (256 train tokens), synthetic data only, and weak format compliance. Stronger single-shot gains are an open next experiment.

---

## Setup

```powershell
git clone https://github.com/radadiavasu/verisql-rlvr.git
cd verisql-rlvr

python -m venv .venv
.\.venv\Scripts\Activate.ps1

# CUDA torch required for QLoRA on NVIDIA
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Trained adapters under `outputs/` are **not** in git (large / regenerable). Train locally, or publish weights to Hugging Face Hub later and link them here.

### Run the pipeline

```powershell
python src/build_dataset.py          # optional; data/ already included
python -m pytest tests/ -q

python src/train_grpo.py --max-steps 5
python src/train_grpo.py --max-steps 100

python src/demo.py --db data/ecommerce.db --query "List customers in Austin with emails"
python src/eval_benchmark.py         # writes BENCHMARK.md
```

### Defaults
- Model: `Qwen/Qwen2.5-Coder-1.5B-Instruct`
- QLoRA NF4, `r=8`, `lora_alpha=16`
- `num_generations=4`, `max_completion_length=256` (train)
- `dataloader_num_workers=0`
- Hardware target: RTX 4060 8GB + 16GB RAM

---

## Project status

Acceptance checks from the PRD:

| ID | Meaning | Status |
|---|---|---|
| AC-1 | Sandbox safety | Pass (`tests/test_sandbox.py`) |
| AC-2 | Deterministic rewards | Pass (`tests/test_rewards.py`) |
| AC-3 | GRPO train + adapter save | Pass |
| AC-4 | Benchmark report | Pass (`BENCHMARK.md`) |
| AC-5 | CLI demo | Pass (`src/demo.py`) |

### Next experiments
- Longer GRPO runs / higher completion length to reduce truncation  
- Richer task distribution beyond the two synthetic DBs  
- Publish adapter checkpoints for one-command reproduction  
- Formal write-up once single-shot improvements are clearer  

---

## Citation

Engineering artifact for research and portfolio use. Link this repository if you build on it. A paper citation will be added when a write-up is published.
