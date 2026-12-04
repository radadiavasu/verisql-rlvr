# VeriSQL GRPO Agent — Benchmark

- Model: `Qwen/Qwen2.5-Coder-1.5B-Instruct`
- Eval set: `data/eval.jsonl` (48 examples)
- Adapter: `outputs/grpo-sql-agent/final/`

| Arm | Format Compliance % | Valid SQL Execution % | Exact Result Match % | Avg Latency (s) |
|---|---:|---:|---:|---:|
| Base Model (Single-Shot) | 0.0 | 75.0 | 16.7 | 14.58 |
| GRPO LoRA (Single-Shot) | 0.0 | 75.0 | 16.7 | 28.84 |
| GRPO LoRA + LangGraph Retry | 0.0 | 91.7 | 20.8 | 33.92 |

## Notes

- **Base Model (Single-Shot):** adapter disabled.
- **GRPO LoRA (Single-Shot):** one generation with the trained adapter.
- **GRPO LoRA + LangGraph Retry:** schema tool + up to 2 generate attempts with error feedback.
- Exact match uses normalized row comparison (float/type tolerant).
- Format compliance is 0% because generations rarely emit a complete `<think>...</think>` + ```sql``` pair (often length-clipped); execution metrics still count recoverable `SELECT` text.
- After 100 GRPO steps, **single-shot LoRA ties the base model** on this eval set. **LangGraph retry** is what moves the needle: Valid SQL **75.0% → 91.7%**, Exact Match **16.7% → 20.8%**.
