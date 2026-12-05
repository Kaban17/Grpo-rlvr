"""Pure-PyTorch Supervised Fine-Tuning (SFT) trainer for Countdown."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizerBase

from grpo_rlvr.config import DataConfig, SFTConfig
from grpo_rlvr.data.countdown import CountdownExample, build_prompt, build_sft_completion
from grpo_rlvr.models.lora_model import PolicyModel
from grpo_rlvr.utils.logging import JSONLLogger


def tokenize_prompt_completion_batch(
    prompts: Sequence[str],
    completions: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    *,
    max_seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Right-pad `(prompt, completion)` pairs and return exact shifted completion mask.

    The returned `target_mask` is aligned with `input_ids[:, 1:]` (shape `(B, max_len - 1)`),
    with `1.0` strictly on completion + EOS tokens and `0.0` on prompt and padding tokens.
    """
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    seqs: list[list[int]] = []
    comp_starts: list[int] = []

    for prompt, completion in zip(prompts, completions, strict=True):
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        c_ids = tokenizer.encode(completion, add_special_tokens=False)
        if eos_id is not None:
            c_ids = [*c_ids, eos_id]
        full = (p_ids + c_ids)[:max_seq_len]
        seqs.append(full)
        comp_starts.append(min(len(p_ids), len(full)))

    max_len = max(len(s) for s in seqs)
    bsz = len(seqs)

    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    target_mask = torch.zeros((bsz, max(max_len - 1, 1)), dtype=torch.float32, device=device)

    for i, (seq, c_start) in enumerate(zip(seqs, comp_starts, strict=True)):
        seq_len = len(seq)
        input_ids[i, :seq_len] = torch.tensor(seq, dtype=torch.long, device=device)
        attention_mask[i, :seq_len] = 1
        start_shifted = max(c_start - 1, 0)
        end_shifted = max(seq_len - 1, 0)
        if end_shifted > start_shifted:
            target_mask[i, start_shifted:end_shifted] = 1.0

    min_comp_start = max(min(comp_starts), 1)
    return input_ids, attention_mask, target_mask, min_comp_start


def _compute_shifted_logprobs(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    start_pos: int = 1,
) -> torch.Tensor:
    """Compute per-token log-probabilities from `start_pos` onward via fused cross_entropy."""
    comp_logits = logits[:, start_pos - 1 : -1, :]
    targets = input_ids[:, start_pos:]
    bsz, t_len, vocab = comp_logits.shape
    nll = F.cross_entropy(
        comp_logits.reshape(bsz * t_len, vocab).float(),
        targets.reshape(bsz * t_len),
        reduction="none",
    )
    return -nll.reshape(bsz, t_len)


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if total_steps <= 1:
        return base_lr
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def train_sft(
    model: PolicyModel,
    tokenizer: PreTrainedTokenizerBase,
    train_examples: Sequence[CountdownExample],
    sft_cfg: SFTConfig,
    data_cfg: DataConfig,
    *,
    output_dir: str | Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Run pure-PyTorch SFT with exact token-weighted gradient accumulation."""
    if not train_examples:
        raise ValueError("train_examples must be non-empty")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = JSONLLogger(out_dir / "metrics.jsonl")

    device = next(model.parameters()).device
    examples = list(train_examples[: sft_cfg.num_examples])
    rng = random.Random(seed)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=sft_cfg.lr, weight_decay=sft_cfg.weight_decay
    )

    steps_per_epoch = max(1, math.ceil(len(examples) / sft_cfg.batch_size))
    total_steps = steps_per_epoch * sft_cfg.epochs
    warmup_steps = int(total_steps * sft_cfg.warmup_ratio)

    model.train()
    global_step = 0
    last_loss = 0.0

    for epoch in range(sft_cfg.epochs):
        rng.shuffle(examples)
        for batch_start in range(0, len(examples), sft_cfg.batch_size):
            batch = examples[batch_start : batch_start + sft_cfg.batch_size]
            lr_now = _cosine_lr(global_step, total_steps, warmup_steps, sft_cfg.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            # Pre-tokenize micro-batches to compute exact total completion token count
            # for unbiased token-level gradient accumulation across micro-batches.
            tokenized_mbs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = []
            total_batch_tokens = 0.0
            for mb_start in range(0, len(batch), sft_cfg.micro_batch_size):
                mb = batch[mb_start : mb_start + sft_cfg.micro_batch_size]
                prompts = [
                    build_prompt(
                        ex.numbers,
                        ex.target,
                        one_shot=data_cfg.one_shot,
                        prefill_reasoning=data_cfg.prefill_reasoning,
                    )
                    for ex in mb
                ]
                completions = [
                    build_sft_completion(ex, prefilled_reasoning=data_cfg.prefill_reasoning)
                    for ex in mb
                ]
                ids, attn, tmask, min_start = tokenize_prompt_completion_batch(
                    prompts,
                    completions,
                    tokenizer,
                    max_seq_len=sft_cfg.max_seq_len,
                    device=device,
                )
                if ids.size(1) <= min_start:
                    continue
                sliced_mask = tmask[:, min_start - 1 :]
                mb_tokens = float(sliced_mask.sum().item())
                if mb_tokens <= 0.0:
                    continue
                tokenized_mbs.append((ids, attn, sliced_mask, min_start))
                total_batch_tokens += mb_tokens

            if not tokenized_mbs or total_batch_tokens <= 0.0:
                continue

            optimizer.zero_grad(set_to_none=True)
            total_batch_nll = 0.0

            for ids, attn, sliced_mask, min_start in tokenized_mbs:
                logits = model(input_ids=ids, attention_mask=attn).logits
                logprobs = _compute_shifted_logprobs(logits, ids, start_pos=min_start)
                del logits
                nll_sum = -(logprobs * sliced_mask).sum()
                (nll_sum / total_batch_tokens).backward()
                total_batch_nll += float(nll_sum.detach().item())

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(trainable_params, sft_cfg.max_grad_norm).item()
            )
            optimizer.step()
            global_step += 1
            last_loss = total_batch_nll / total_batch_tokens

            if global_step % sft_cfg.log_every == 0 or global_step == total_steps:
                logger.log(
                    {
                        "stage": "sft",
                        "step": global_step,
                        "epoch": epoch + 1,
                        "loss": last_loss,
                        "lr": lr_now,
                        "grad_norm": grad_norm,
                    }
                )

    ckpt_dir = out_dir / "adapter"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)

    return {
        "steps": global_step,
        "final_loss": last_loss,
        "adapter_dir": str(ckpt_dir),
    }
