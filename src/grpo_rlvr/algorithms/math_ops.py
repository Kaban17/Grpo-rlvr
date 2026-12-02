"""Pure-PyTorch mathematical primitives for SFT, DPO, GRPO, and Dr. GRPO.

All formulas match `docs/math_notes.md`:
- Memory-safe completion-only log-probabilities (via fused `cross_entropy`) and
  `no_grad` token entropy to avoid OOM on large vocabularies (e.g., Qwen2.5 151,936).
- KL estimators `k1` (score-function / stop-grad), `k2`, and `k3` (Schulman).
- Group-relative advantages (`unbiased=False`) for standard GRPO vs Dr. GRPO.
- Sequence-length normalization (`1/|o_i|`) vs constant normalization (`1/C`) for Dr. GRPO.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F

KLEstimator = Literal["k1", "k2", "k3"]


@dataclass(frozen=True)
class GRPOLossOutput:
    """Breakdown of a GRPO / Dr. GRPO loss computation."""

    loss: torch.Tensor
    pg_loss: torch.Tensor
    kl_loss: torch.Tensor
    kl_metric: torch.Tensor
    clip_fraction: torch.Tensor
    mean_ratio: torch.Tensor


@dataclass(frozen=True)
class DPOLossOutput:
    """Breakdown of a DPO loss computation."""

    loss: torch.Tensor
    chosen_rewards: torch.Tensor
    rejected_rewards: torch.Tensor
    reward_accuracy: torch.Tensor
    reward_margin: torch.Tensor


def compute_per_token_logprobs_and_entropy(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    prompt_len: int,
    *,
    compute_entropy: bool = True,
    entropy_chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute per-token log-probabilities and optional `no_grad` token entropy.

    Args:
        logits: Model logits of shape `(B, T, V)`.
        input_ids: Full token sequence (prompt + completion) of shape `(B, T)`.
        prompt_len: Number of prompt tokens (>= 1). Completion tokens start at `prompt_len`.
        compute_entropy: If True, compute exact per-token Shannon entropy under `torch.no_grad()`.
        entropy_chunk_size: Token chunk size for entropy calculation to cap peak VRAM.

    Returns:
        `logprobs`: Tensor of shape `(B, T_comp)` in float32 (differentiable w.r.t. `logits`).
        `entropy`: Tensor of shape `(B, T_comp)` in float32 (detached), or `None`.
    """
    if prompt_len < 1 or prompt_len >= input_ids.size(1):
        raise ValueError(
            f"prompt_len={prompt_len} must satisfy 1 <= prompt_len < seq_len={input_ids.size(1)}"
        )

    # Next-token shift: logit at position (t - 1) predicts token at position t.
    # Slice to completion tokens BEFORE casting to float32 to save VRAM.
    comp_logits = logits[:, prompt_len - 1 : -1, :]  # (B, T_comp, V)
    target_ids = input_ids[:, prompt_len:]  # (B, T_comp)

    bsz, t_comp, vocab = comp_logits.shape
    # Fused cross_entropy computes -log_softmax(logits)[target] without materializing
    # a separate (B, T_comp, V) float32 tensor in the autograd graph.
    nll = F.cross_entropy(
        comp_logits.reshape(bsz * t_comp, vocab).float(),
        target_ids.reshape(bsz * t_comp),
        reduction="none",
    )
    logprobs = -nll.reshape(bsz, t_comp)

    if not compute_entropy:
        return logprobs, None

    with torch.no_grad():
        ent_chunks: list[torch.Tensor] = []
        for start in range(0, t_comp, entropy_chunk_size):
            chunk = comp_logits[:, start : start + entropy_chunk_size, :].float()
            log_p = F.log_softmax(chunk, dim=-1)
            p = torch.exp(log_p)
            ent_chunks.append(-(p * log_p).sum(dim=-1))
        entropy = torch.cat(ent_chunks, dim=1)

    return logprobs, entropy


def compute_kl_penalty(
    logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    *,
    estimator: KLEstimator = "k3",
    ratio: torch.Tensor | None = None,
    clip_logr: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token KL regularization loss term and diagnostic KL metric.

    Let `logr = log(pi_ref / pi_theta) = ref_logprobs - logprobs`.
    - `k3` (Schulman): `(exp(logr) - 1) - logr`. Non-negative, unbiased, low-variance;
      differentiated directly through autograd.
    - `k1` (naive): metric is `-logr = logprobs - ref_logprobs` (unbiased, high-variance,
      can be negative). Direct autograd of `k1` has ZERO expected gradient on-policy!
      Therefore the differentiable loss term uses the score-function / stop-grad form:
      `sg(logprobs - ref_logprobs) * (ratio if ratio is not None else logprobs)`.
    - `k2`: `0.5 * logr^2` (biased, low-variance; direct autograd gives unbiased KL gradient).
    """
    logr = torch.clamp(ref_logprobs - logprobs, min=-clip_logr, max=clip_logr)

    if estimator == "k3":
        k3 = torch.expm1(logr) - logr
        return k3, k3.detach()

    if estimator == "k1":
        raw_k1 = logprobs - ref_logprobs
        weight = raw_k1.detach()
        surrogate = weight * ratio if ratio is not None else weight * logprobs
        return surrogate, raw_k1.detach()

    if estimator == "k2":
        k2 = 0.5 * logr.pow(2)
        return k2, k2.detach()

    raise ValueError(f"Unknown KL estimator: {estimator!r}")


def compute_group_advantages(
    rewards: torch.Tensor,
    group_size: int,
    *,
    dr_grpo: bool = False,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, float]:
    """Compute group-relative advantages and fraction of zero-std groups.

    Args:
        rewards: 1D tensor of shape `(num_prompts * group_size,)`.
        group_size: Number of completions $G$ sampled per prompt.
        dr_grpo: If True, omit division by group std (`r - mean`).
        eps: Numerical epsilon added to std in standard GRPO.

    Returns:
        `advantages`: 1D float32 tensor of shape `(num_prompts * group_size,)`.
        `zero_std_fraction`: Fraction of groups where `std < 1e-8`.
    """
    if rewards.ndim != 1 or rewards.numel() % group_size != 0:
        raise ValueError(
            f"rewards shape {tuple(rewards.shape)} is not divisible by group_size={group_size}"
        )

    grouped = rewards.float().reshape(-1, group_size)
    mean = grouped.mean(dim=1, keepdim=True)
    std = grouped.std(dim=1, unbiased=False, keepdim=True)
    zero_std_mask = std < 1e-8
    zero_std_fraction = float(zero_std_mask.float().mean().item())

    centered = grouped - mean
    if dr_grpo:
        advantages = centered
    else:
        advantages = torch.where(zero_std_mask, torch.zeros_like(centered), centered / (std + eps))

    return advantages.reshape(-1), zero_std_fraction


def compute_grpo_loss(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    *,
    beta: float = 0.04,
    clip_low: float = 0.2,
    clip_high: float = 0.2,
    kl_estimator: KLEstimator = "k3",
    dr_grpo: bool = False,
    max_completion_len: int = 256,
) -> GRPOLossOutput:
    """Compute GRPO or Dr. GRPO loss over a batch of `(prompt, completion)` sequences.

    Args:
        logprobs: Current policy per-token log-probs `(B, T_comp)`.
        old_logprobs: Sampling policy per-token log-probs `(B, T_comp)` (detached).
        ref_logprobs: Reference policy per-token log-probs `(B, T_comp)` (detached).
        advantages: Group-relative advantage per sequence `(B,)`.
        completion_mask: Binary float/bool mask `(B, T_comp)` indicating valid completion tokens.
        beta: KL regularization coefficient.
        clip_low: Lower PPO clip epsilon (default 0.2).
        clip_high: Upper PPO clip epsilon (default 0.2; set >0.2 for Clip-Higher).
        kl_estimator: One of `"k1"`, `"k2"`, `"k3"`.
        dr_grpo: If True, normalize token sums by constant `max_completion_len` instead of `|o_i|`.
        max_completion_len: Constant denominator $C$ used when `dr_grpo=True`.
    """
    mask = completion_mask.to(dtype=logprobs.dtype)
    adv = advantages.to(dtype=logprobs.dtype).unsqueeze(1)  # (B, 1)

    log_ratio = torch.clamp(logprobs - old_logprobs.detach(), min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)

    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    pg_per_token = -torch.minimum(surr1, surr2)  # minimize negative surrogate

    kl_loss_tok, kl_metric_tok = compute_kl_penalty(
        logprobs,
        ref_logprobs.detach(),
        estimator=kl_estimator,
        ratio=ratio,
    )

    if dr_grpo:
        denom = torch.full((logprobs.size(0),), float(max_completion_len), device=logprobs.device, dtype=logprobs.dtype)
    else:
        denom = mask.sum(dim=1).clamp(min=1.0)

    pg_loss = ((pg_per_token * mask).sum(dim=1) / denom).mean()
    kl_loss = ((kl_loss_tok * mask).sum(dim=1) / denom).mean()
    total_loss = pg_loss + beta * kl_loss

    with torch.no_grad():
        total_tokens = mask.sum().clamp(min=1.0)
        kl_metric = (kl_metric_tok * mask).sum() / total_tokens
        is_clipped = ((adv > 0) & (ratio > 1.0 + clip_high)) | (
            (adv < 0) & (ratio < 1.0 - clip_low)
        )
        clip_fraction = (is_clipped.to(dtype=mask.dtype) * mask).sum() / total_tokens
        mean_ratio = (ratio * mask).sum() / total_tokens

    return GRPOLossOutput(
        loss=total_loss,
        pg_loss=pg_loss.detach(),
        kl_loss=kl_loss.detach(),
        kl_metric=kl_metric.detach(),
        clip_fraction=clip_fraction.detach(),
        mean_ratio=mean_ratio.detach(),
    )


def compute_sft_loss(
    logprobs: torch.Tensor,
    completion_mask: torch.Tensor,
) -> torch.Tensor:
    """Masked negative log-likelihood averaged over valid completion tokens."""
    mask = completion_mask.to(dtype=logprobs.dtype)
    return -(logprobs * mask).sum() / mask.sum().clamp(min=1.0)


def compute_dpo_loss(
    chosen_logprobs: torch.Tensor,
    rejected_logprobs: torch.Tensor,
    ref_chosen_logprobs: torch.Tensor,
    ref_rejected_logprobs: torch.Tensor,
    chosen_mask: torch.Tensor,
    rejected_mask: torch.Tensor,
    *,
    beta: float = 0.1,
) -> DPOLossOutput:
    """Direct Preference Optimization loss using sequence-summed log-probabilities."""
    c_mask = chosen_mask.to(dtype=chosen_logprobs.dtype)
    r_mask = rejected_mask.to(dtype=rejected_logprobs.dtype)

    pi_chosen = (chosen_logprobs * c_mask).sum(dim=1)
    pi_rejected = (rejected_logprobs * r_mask).sum(dim=1)
    ref_chosen = (ref_chosen_logprobs.detach() * c_mask).sum(dim=1)
    ref_rejected = (ref_rejected_logprobs.detach() * r_mask).sum(dim=1)

    chosen_logratios = pi_chosen - ref_chosen
    rejected_logratios = pi_rejected - ref_rejected
    logits = beta * (chosen_logratios - rejected_logratios)
    loss = -F.logsigmoid(logits).mean()

    with torch.no_grad():
        chosen_rewards = beta * chosen_logratios
        rejected_rewards = beta * rejected_logratios
        margin = (chosen_rewards - rejected_rewards).mean()
        acc = (chosen_rewards > rejected_rewards).float().mean()

    return DPOLossOutput(
        loss=loss,
        chosen_rewards=chosen_rewards.mean().detach(),
        rejected_rewards=rejected_rewards.mean().detach(),
        reward_accuracy=acc.detach(),
        reward_margin=margin.detach(),
    )


def estimate_pass_at_k(num_samples: int, num_correct: int, k: int) -> float:
    """Unbiased pass@k estimator from Chen et al. (2021)."""
    if k <= 0 or k > num_samples:
        raise ValueError(f"k={k} must satisfy 1 <= k <= num_samples={num_samples}")
    if num_samples - num_correct < k:
        return 1.0
    return 1.0 - math.comb(num_samples - num_correct, k) / math.comb(num_samples, k)
