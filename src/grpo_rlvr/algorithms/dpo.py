"""Pure-PyTorch Direct Preference Optimization (DPO) trainer.

Expects `model` to be a `PeftModel` attached to `SFT-merged` so that
`reference_policy_context(model)` evaluates `pi_SFT` without a second VRAM copy.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from transformers import PreTrainedTokenizerBase

from grpo_rlvr.algorithms.math_ops import compute_dpo_loss
from grpo_rlvr.algorithms.sft import (
    _compute_shifted_logprobs,
    _cosine_lr,
    tokenize_prompt_completion_batch,
)
from grpo_rlvr.config import DPOConfig
from grpo_rlvr.data.preference import DPOPair
from grpo_rlvr.models.lora_model import PolicyModel, reference_policy_context
from grpo_rlvr.utils.logging import JSONLLogger


def train_dpo(
    model: PolicyModel,
    tokenizer: PreTrainedTokenizerBase,
    pairs: Sequence[DPOPair],
    dpo_cfg: DPOConfig,
    *,
    output_dir: str | Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Run pure-PyTorch DPO with gradient accumulation and LoRA `disable_adapter()` ref policy."""
    if not pairs:
        raise ValueError("pairs must be non-empty")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = JSONLLogger(out_dir / "metrics.jsonl")

    device = next(model.parameters()).device
    pair_list = list(pairs)
    rng = random.Random(seed)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=dpo_cfg.lr, weight_decay=dpo_cfg.weight_decay
    )

    steps_per_epoch = max(1, math.ceil(len(pair_list) / dpo_cfg.batch_size))
    total_steps = steps_per_epoch * dpo_cfg.epochs
    warmup_steps = int(total_steps * dpo_cfg.warmup_ratio)

    model.train()
    global_step = 0
    last_metrics: dict[str, float] = {}

    for epoch in range(dpo_cfg.epochs):
        rng.shuffle(pair_list)
        for batch_start in range(0, len(pair_list), dpo_cfg.batch_size):
            batch = pair_list[batch_start : batch_start + dpo_cfg.batch_size]
            lr_now = _cosine_lr(global_step, total_steps, warmup_steps, dpo_cfg.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            # Pre-tokenize valid micro-batches so skipped empty pairs don't skew weights.
            valid_mbs: list[
                tuple[
                    int,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    int,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    int,
                ]
            ] = []
            effective_batch_size = 0

            for mb_start in range(0, len(batch), dpo_cfg.micro_batch_size):
                mb = batch[mb_start : mb_start + dpo_cfg.micro_batch_size]
                prompts = [p.prompt for p in mb]
                chosen = [p.chosen for p in mb]
                rejected = [p.rejected for p in mb]

                c_ids, c_attn, c_tmask, c_start = tokenize_prompt_completion_batch(
                    prompts, chosen, tokenizer, max_seq_len=dpo_cfg.max_seq_len, device=device
                )
                r_ids, r_attn, r_tmask, r_start = tokenize_prompt_completion_batch(
                    prompts, rejected, tokenizer, max_seq_len=dpo_cfg.max_seq_len, device=device
                )
                if c_ids.size(1) <= c_start or r_ids.size(1) <= r_start:
                    continue
                c_mask = c_tmask[:, c_start - 1 :]
                r_mask = r_tmask[:, r_start - 1 :]
                if (c_mask.sum(dim=1) <= 0).any() or (r_mask.sum(dim=1) <= 0).any():
                    continue
                valid_mbs.append(
                    (len(mb), c_ids, c_attn, c_mask, c_start, r_ids, r_attn, r_mask, r_start)
                )
                effective_batch_size += len(mb)

            if not valid_mbs or effective_batch_size == 0:
                continue

            optimizer.zero_grad(set_to_none=True)
            acc_loss = 0.0
            acc_rew_acc = 0.0
            acc_margin = 0.0

            for mb_len, c_ids, c_attn, c_mask, c_start, r_ids, r_attn, r_mask, r_start in valid_mbs:
                with reference_policy_context(model):
                    ref_c_logits = model(input_ids=c_ids, attention_mask=c_attn).logits
                    ref_c_lp = _compute_shifted_logprobs(ref_c_logits, c_ids, start_pos=c_start)
                    del ref_c_logits

                    ref_r_logits = model(input_ids=r_ids, attention_mask=r_attn).logits
                    ref_r_lp = _compute_shifted_logprobs(ref_r_logits, r_ids, start_pos=r_start)
                    del ref_r_logits

                c_logits = model(input_ids=c_ids, attention_mask=c_attn).logits
                pi_c_lp = _compute_shifted_logprobs(c_logits, c_ids, start_pos=c_start)
                del c_logits

                r_logits = model(input_ids=r_ids, attention_mask=r_attn).logits
                pi_r_lp = _compute_shifted_logprobs(r_logits, r_ids, start_pos=r_start)
                del r_logits

                dpo_out = compute_dpo_loss(
                    pi_c_lp,
                    pi_r_lp,
                    ref_c_lp,
                    ref_r_lp,
                    c_mask,
                    r_mask,
                    beta=dpo_cfg.beta,
                )

                weight = mb_len / float(effective_batch_size)
                (dpo_out.loss * weight).backward()
                acc_loss += float(dpo_out.loss.detach().item()) * weight
                acc_rew_acc += float(dpo_out.reward_accuracy.item()) * weight
                acc_margin += float(dpo_out.reward_margin.item()) * weight

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(trainable_params, dpo_cfg.max_grad_norm).item()
            )
            optimizer.step()
            global_step += 1

            last_metrics = {
                "loss": acc_loss,
                "reward_accuracy": acc_rew_acc,
                "reward_margin": acc_margin,
                "grad_norm": grad_norm,
            }
            if global_step % dpo_cfg.log_every == 0 or global_step == total_steps:
                logger.log(
                    {
                        "stage": "dpo",
                        "step": global_step,
                        "epoch": epoch + 1,
                        "lr": lr_now,
                        **last_metrics,
                    }
                )

    ckpt_dir = out_dir / "adapter"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)

    return {
        "steps": global_step,
        **last_metrics,
        "adapter_dir": str(ckpt_dir),
    }
