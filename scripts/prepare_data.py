#!/usr/bin/env python3
"""Generate deterministic, disjoint Countdown train / val / val_fast splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from grpo_rlvr.config import load_config
from grpo_rlvr.data.countdown import generate_countdown_splits, save_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Countdown dataset splits.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--num-train", type=int, default=None)
    parser.add_argument("--num-val", type=int, default=None)
    parser.add_argument("--num-val-fast", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    d = cfg.data

    data_dir = Path(args.data_dir or d.data_dir)
    num_train = args.num_train if args.num_train is not None else d.num_train
    num_val = args.num_val if args.num_val is not None else d.num_val
    num_val_fast = args.num_val_fast if args.num_val_fast is not None else d.num_val_fast
    seed = args.seed if args.seed is not None else d.seed

    train_ex, val_ex, val_fast_ex = generate_countdown_splits(
        num_train=num_train,
        num_val=num_val,
        num_val_fast=num_val_fast,
        operand_counts=tuple(d.operand_counts),
        seed=seed,
    )

    data_dir.mkdir(parents=True, exist_ok=True)
    save_jsonl(train_ex, data_dir / "train.jsonl")
    save_jsonl(val_ex, data_dir / "val.jsonl")
    save_jsonl(val_fast_ex, data_dir / "val_fast.jsonl")

    meta = {
        "num_train": len(train_ex),
        "num_val": len(val_ex),
        "num_val_fast": len(val_fast_ex),
        "operand_counts": list(d.operand_counts),
        "seed": seed,
    }
    (data_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[prepare_data] Saved splits to {data_dir}: {meta}")


if __name__ == "__main__":
    main()
