#!/usr/bin/env python3
"""Train DPO (Branch A) on top of SFT-merged using LoRA `disable_adapter()` as pi_ref."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from grpo_rlvr.algorithms.dpo import train_dpo
from grpo_rlvr.config import load_config
from grpo_rlvr.data.countdown import load_jsonl
from grpo_rlvr.data.preference import load_dpo_pairs_jsonl
from grpo_rlvr.eval.evaluator import evaluate_countdown
from grpo_rlvr.models.lora_model import load_policy_model_and_tokenizer
from grpo_rlvr.utils.logging import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run pure-PyTorch DPO on Countdown.")
    parser.add_argument("--config", type=str, default="configs/experiments/02_dpo.yaml")
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--pairs-path", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--skip-eval", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.seed)

    if args.model_path is not None:
        cfg.model.model_name_or_path = args.model_path
    if args.pairs_path is not None:
        cfg.dpo.pairs_path = args.pairs_path
    if args.data_dir is not None:
        cfg.data.data_dir = args.data_dir
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir

    out_dir = Path(cfg.output_dir)
    pairs = load_dpo_pairs_jsonl(cfg.dpo.pairs_path)

    model, tokenizer = load_policy_model_and_tokenizer(cfg.model, cfg.lora)

    train_res = train_dpo(
        model,
        tokenizer,
        pairs,
        cfg.dpo,
        output_dir=out_dir,
        seed=cfg.seed,
    )
    print(f"[train_dpo] Training finished: {json.dumps(train_res, indent=2)}")

    model.zero_grad(set_to_none=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not args.skip_eval:
        val_ex = load_jsonl(Path(cfg.data.data_dir) / "val.jsonl")
        summary, _ = evaluate_countdown(
            model,
            tokenizer,
            val_ex,
            num_samples=cfg.eval.num_samples,
            pass_k=tuple(cfg.eval.pass_k),
            batch_size=cfg.eval.batch_size,
            max_new_tokens=cfg.eval.max_new_tokens,
            temperature=cfg.eval.temperature,
            top_p=cfg.eval.top_p,
            one_shot=cfg.data.one_shot,
            prefill_reasoning=cfg.data.prefill_reasoning,
            format_reward=cfg.grpo.format_reward,
            correct_reward=cfg.grpo.correct_reward,
            output_dir=out_dir / "eval",
        )
        print(f"[train_dpo] Final val eval: {json.dumps(summary.to_dict(), indent=2)}")


if __name__ == "__main__":
    main()
