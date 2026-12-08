#!/usr/bin/env python3
"""Evaluate a Base, merged, or LoRA-adapted model on Countdown val / val_fast."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from grpo_rlvr.config import LoRAConfig, load_config
from grpo_rlvr.data.countdown import load_jsonl
from grpo_rlvr.eval.evaluator import evaluate_countdown
from grpo_rlvr.models.lora_model import load_policy_model_and_tokenizer
from grpo_rlvr.utils.logging import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a model on Countdown.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--adapter-path", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--split", choices=("val", "val_fast"), default="val")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--max-examples", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.seed)

    if args.model_path is not None:
        cfg.model.model_name_or_path = args.model_path
    if args.data_dir is not None:
        cfg.data.data_dir = args.data_dir
    cfg.model.gradient_checkpointing = False

    out_dir = Path(args.output_dir or Path(cfg.output_dir) / "eval")
    split_path = Path(cfg.data.data_dir) / f"{args.split}.jsonl"
    examples = load_jsonl(split_path)
    if args.max_examples is not None:
        examples = examples[: args.max_examples]

    model, tokenizer = load_policy_model_and_tokenizer(
        cfg.model,
        LoRAConfig(enabled=False),
        adapter_path=args.adapter_path,
    )

    is_fast = args.split == "val_fast"
    summary, _ = evaluate_countdown(
        model,
        tokenizer,
        examples,
        num_samples=cfg.eval.fast_num_samples if is_fast else cfg.eval.num_samples,
        pass_k=(1,) if is_fast else tuple(cfg.eval.pass_k),
        batch_size=cfg.eval.batch_size,
        max_new_tokens=cfg.eval.max_new_tokens,
        temperature=cfg.eval.fast_temperature if is_fast else cfg.eval.temperature,
        top_p=cfg.eval.top_p,
        one_shot=cfg.data.one_shot,
        prefill_reasoning=cfg.data.prefill_reasoning,
        format_reward=cfg.grpo.format_reward,
        correct_reward=cfg.grpo.correct_reward,
        output_dir=out_dir,
    )
    print(f"[evaluate:{cfg.run_name}] {json.dumps(summary.to_dict(), indent=2)}")


if __name__ == "__main__":
    main()
