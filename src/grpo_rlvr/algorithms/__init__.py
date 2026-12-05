"""Core mathematical operations and pure-PyTorch trainers (SFT, DPO, GRPO, Dr. GRPO)."""

from grpo_rlvr.algorithms.dpo import train_dpo
from grpo_rlvr.algorithms.grpo import train_grpo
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
from grpo_rlvr.algorithms.sft import train_sft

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
    "train_dpo",
    "train_grpo",
    "train_sft",
]
