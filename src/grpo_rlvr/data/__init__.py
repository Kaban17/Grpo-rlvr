"""Dataset generators, prompt builders, and preference pair builders for Countdown."""

from grpo_rlvr.data.countdown import (
    CountdownExample,
    build_prompt,
    build_sft_completion,
    generate_countdown_splits,
    load_jsonl,
    save_jsonl,
)
from grpo_rlvr.data.preference import (
    DPOPair,
    build_dpo_pairs_by_rejection_sampling,
    load_dpo_pairs_jsonl,
    save_dpo_pairs_jsonl,
)

__all__ = [
    "CountdownExample",
    "DPOPair",
    "build_dpo_pairs_by_rejection_sampling",
    "build_prompt",
    "build_sft_completion",
    "generate_countdown_splits",
    "load_dpo_pairs_jsonl",
    "load_jsonl",
    "save_dpo_pairs_jsonl",
    "save_jsonl",
]
