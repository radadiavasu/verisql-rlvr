"""GRPO + QLoRA post-training for the Text-to-SQL policy (FR-4 / AC-3)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# Transformers v5 defaults to Hub kernels (Liger); those need Triton (not on Windows).
os.environ.setdefault("USE_HUB_KERNELS", "0")

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer, BitsAndBytesConfig
from trl import GRPOConfig, GRPOTrainer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rewards import format_reward, verifiable_sql_reward  # noqa: E402

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
DEFAULT_TRAIN = ROOT / "data" / "train.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "grpo-sql-agent"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train VeriSQL agent with GRPO + QLoRA")
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--max-steps", type=int, default=100)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--num-generations", type=int, default=4)
    p.add_argument("--per-device-train-batch-size", type=int, default=4)
    p.add_argument("--max-completion-length", type=int, default=256)
    p.add_argument("--gradient-accumulation-steps", type=int, default=1)
    p.add_argument("--logging-steps", type=int, default=1)
    p.add_argument("--save-steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--beta", type=float, default=0.04, help="KL penalty coefficient")
    p.add_argument(
        "--no-4bit",
        action="store_true",
        help="Disable 4-bit quantization (needs more VRAM).",
    )
    return p.parse_args()


def load_train_dataset(path: Path) -> Dataset:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rows.append(
                {
                    # Conversational prompt so GRPO applies the chat template.
                    "prompt": [{"role": "user", "content": rec["prompt"]}],
                    "db_path": rec["db_path"],
                    "expected_rows_json": rec["expected_rows_json"],
                }
            )
    if not rows:
        raise ValueError(f"No training rows found in {path}")
    return Dataset.from_list(rows)


def build_lora_config() -> LoraConfig:
    return LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )


def build_quantization_config() -> BitsAndBytesConfig:
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )


def extract_metrics(log_history: list[dict[str, Any]]) -> dict[str, Any]:
    rewards: list[float] = []
    reward_stds: list[float] = []
    losses: list[float] = []
    for row in log_history:
        if "reward" in row:
            rewards.append(float(row["reward"]))
        if "reward_std" in row:
            reward_stds.append(float(row["reward_std"]))
        # TRL may log composite reward names from multiple reward funcs.
        for key, value in row.items():
            if key.startswith("rewards/") and key.endswith("/mean"):
                rewards.append(float(value))
            if key.startswith("rewards/") and key.endswith("/std"):
                reward_stds.append(float(value))
        if "loss" in row:
            losses.append(float(row["loss"]))

    return {
        "steps_logged": len(log_history),
        "reward_mean": (sum(rewards) / len(rewards)) if rewards else None,
        "reward_std_mean": (sum(reward_stds) / len(reward_stds)) if reward_stds else None,
        "reward_std_max": max(reward_stds) if reward_stds else None,
        "loss_last": losses[-1] if losses else None,
        "log_history": log_history,
    }


def main() -> None:
    args = parse_args()

    if not torch.cuda.is_available() and not args.no_4bit:
        raise SystemExit(
            "CUDA is required for 4-bit QLoRA training. "
            "Install a CUDA build of torch, or pass --no-4bit for a CPU experiment."
        )

    train_ds = load_train_dataset(args.train_file)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    final_dir = args.output_dir / "final"
    metrics_path = args.output_dir / "metrics.json"

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16

    # Effective batch (batch * accum * world) must be divisible by num_generations.
    world = max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1
    effective = args.per_device_train_batch_size * args.gradient_accumulation_steps * world
    if effective % args.num_generations != 0:
        raise SystemExit(
            f"Effective batch size {effective} must be divisible by "
            f"num_generations={args.num_generations}"
        )

    quantization_config = None if args.no_4bit else build_quantization_config()

    training_args = GRPOConfig(
        output_dir=str(args.output_dir),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        max_steps=args.max_steps,
        optim="paged_adamw_8bit" if quantization_config is not None else "adamw_torch",
        # Prefer activation_checkpointing (gradient_checkpointing is deprecated in transformers v5).
        activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=0,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
        beta=args.beta,
        bf16=use_bf16,
        fp16=use_fp16,
        remove_unused_columns=False,  # keep db_path / expected_rows_json for rewards
        logging_first_step=True,
        # Hub Liger kernels need Triton (unavailable on Windows).
        use_liger_kernel=False,
        model_init_kwargs={
            "trust_remote_code": True,
            "use_kernels": False,
            "torch_dtype": "auto",
        },
    )

    trainer = GRPOTrainer(
        model=args.model_id,
        reward_funcs=[format_reward, verifiable_sql_reward],
        args=training_args,
        train_dataset=train_ds,
        processing_class=tokenizer,
        peft_config=build_lora_config(),
        quantization_config=quantization_config,
    )

    print(
        f"Starting GRPO: model={args.model_id} steps={args.max_steps} "
        f"gens={args.num_generations} 4bit={quantization_config is not None}"
    )
    train_result = trainer.train()

    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    metrics = extract_metrics(list(trainer.state.log_history))
    metrics["train_runtime_s"] = float(train_result.metrics.get("train_runtime", 0.0))
    metrics["train_loss"] = float(train_result.metrics.get("train_loss", 0.0))
    metrics["model_id"] = args.model_id
    metrics["max_steps"] = args.max_steps
    metrics["num_generations"] = args.num_generations
    metrics["output_dir"] = str(final_dir)

    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved adapter + tokenizer -> {final_dir}")
    print(f"Saved metrics -> {metrics_path}")
    print(
        "reward_std_max=",
        metrics.get("reward_std_max"),
        "reward_mean=",
        metrics.get("reward_mean"),
    )


if __name__ == "__main__":
    main()
