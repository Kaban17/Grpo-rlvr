"""Core mathematical operations for SFT, DPO, GRPO, and Dr. GRPO."""

from grpo_rlvr.algorithms.math_ops import (
    DPOLossOutput,
    GRPOLossOutput,
    compute_dpo_loss,
    compute_group_advantages,
    compute_grpo_loss,
    compute_kl_penalty,
    compute_per_token_logprobs_and_entropy,
    compute_sft_loss,
    estimate_pass_at_k,
)

__all__ = [
    "DPOLossOutput",
    "GRPOLossOutput",
    "compute_dpo_loss",
    "compute_group_advantages",
    "compute_grpo_loss",
    "compute_kl_penalty",
    "compute_per_token_logprobs_and_entropy",
    "compute_sft_loss",
    "estimate_pass_at_k",
]
