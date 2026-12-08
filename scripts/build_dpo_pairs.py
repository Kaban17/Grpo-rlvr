#!/usr/bin/env python3
"""Build offline DPO preference pairs by rejection sampling from the SFT-merged model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from grpo_rlvr.config import LoRAConfig, load_config
from grpo_rlvr.data.countdown import load_jsonl
from grpo_rlvr.data.preference import build_dpo_pairs_by_rejection_sampling, save_dpo_pairs_jsonl
from grpo_rlvr.models.lora_model import load_policy_model_and_tokenizer
from grpo_rlvr.utils.logging import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build rejection-sampled DPO preference pairs.")
    parser.add_argument("--config", type=str, default="configs/experiments/02_dpo.yaml")
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-path", type=str, default=None)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--max-prompts", type=int, default=4000)
    parser.add_argument("--max-pairs", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-fallback", action="store_true")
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

    out_path = Path(args.output_path or cfg.dpo.pairs_path)
    all_train = load_jsonl(Path(cfg.data.data_dir) / "train.jsonl")
    # Prioritize the held-out second half of train.jsonl (unseen during SFT) first so
    # rejection sampling isn't biased toward memorized SFT examples.
    sft_n = min(cfg.sft.num_examples, len(all_train))
    ordered_train = [*all_train[sft_n:], *all_train[:sft_n]][: args.max_prompts]

    model, tokenizer = load_policy_model_and_tokenizer(cfg.model, LoRAConfig(enabled=False))
    pairs, stats = build_dpo_pairs_by_rejection_sampling(
        model,
        tokenizer,
        ordered_train,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        max_new_tokens=cfg.eval.max_new_tokens,
        temperature=cfg.grpo.temperature,
        top_p=cfg.grpo.top_p,
        one_shot=cfg.data.one_shot,
        prefill_reasoning=cfg.data.prefill_reasoning,
        allow_solver_fallback=not args.no_fallback,
        max_pairs=args.max_pairs,
    )
    save_dpo_pairs_jsonl(pairs, out_path)
    stats_path = out_path.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[build_dpo_pairs] Saved {len(pairs)} pairs to {out_path}: {json.dumps(stats, indent=2)}")


if __name__ == "__main__":
    main()
