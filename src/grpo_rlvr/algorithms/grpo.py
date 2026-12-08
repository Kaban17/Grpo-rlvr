"""Pure-PyTorch GRPO & Dr. GRPO online RLVR trainer with micro-batching and checkpoint resume."""

from __future__ import annotations

import json
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel, load_peft_weights, set_peft_model_state_dict
from transformers import PreTrainedTokenizerBase, StoppingCriteriaList

from grpo_rlvr.algorithms.math_ops import (
    compute_group_advantages,
    compute_grpo_loss,
    compute_per_token_logprobs_and_entropy,
)
from grpo_rlvr.config import DataConfig, EvalConfig, GRPOConfig
from grpo_rlvr.data.countdown import CountdownExample, build_prompt
from grpo_rlvr.models.lora_model import (
    PolicyModel,
    StopOnTokenSequence,
    build_stop_token_sequences,
    generation_mode,
    reference_policy_context,
    truncate_at_stop_string,
)
from grpo_rlvr.rewards.countdown import compute_countdown_reward
from grpo_rlvr.utils.logging import JSONLLogger


def _build_completion_mask_from_stops(
    comp_ids: torch.Tensor,
    stop_sequences: list[list[int]],
    eos_token_id: int | None,
    pad_token_id: int | None,
) -> tuple[torch.Tensor, list[int]]:
    """Create a binary `(B, T_comp)` mask covering valid completion tokens up to stop/EOS.

    Tokens generated after a sequence's first `</answer>` stop sequence or EOS are
    masked to `0.0` so neither policy gradients, KL, entropy, nor length stats are
    polluted by post-stop padding/junk tokens.
    """
    bsz, t_comp = comp_ids.shape
    mask = torch.zeros((bsz, t_comp), dtype=torch.float32, device=comp_ids.device)
    lengths: list[int] = []

    rows = comp_ids.tolist()
    for i, row in enumerate(rows):
        end_idx = t_comp
        for pos, tok in enumerate(row):
            if pad_token_id is not None and tok == pad_token_id and pad_token_id != eos_token_id:
                end_idx = pos
                break
            if eos_token_id is not None and tok == eos_token_id:
                end_idx = pos + 1
                break
            matched_stop = False
            for seq in stop_sequences:
                k = len(seq)
                if pos + 1 >= k and row[pos + 1 - k : pos + 1] == seq:
                    end_idx = pos + 1
                    matched_stop = True
                    break
            if matched_stop:
                break

        if end_idx > 0:
            mask[i, :end_idx] = 1.0
        lengths.append(end_idx)

    return mask, lengths


def _compute_position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
    """Compute exact 0-based position IDs matching `model.generate()` under left+right padding."""
    return (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)


def _compute_batched_logprobs(
    model: PolicyModel,
    full_ids: torch.Tensor,
    full_attn_mask: torch.Tensor,
    prompt_len: int,
    micro_batch_size: int,
) -> torch.Tensor:
    """Compute detached per-token completion log-probs in micro-batches (VRAM-safe)."""
    chunks: list[torch.Tensor] = []
    bsz = full_ids.size(0)
    full_pos_ids = _compute_position_ids(full_attn_mask)
    with torch.no_grad():
        for start in range(0, bsz, micro_batch_size):
            end = min(start + micro_batch_size, bsz)
            logits = model(
                input_ids=full_ids[start:end],
                attention_mask=full_attn_mask[start:end],
                position_ids=full_pos_ids[start:end],
            ).logits
            lp, _ = compute_per_token_logprobs_and_entropy(
                logits,
                full_ids[start:end],
                prompt_len=prompt_len,
                compute_entropy=False,
            )
            chunks.append(lp.detach())
            del logits
    return torch.cat(chunks, dim=0)


def _save_grpo_checkpoint(
    model: PolicyModel,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    step: int,
    rng: random.Random,
    ckpt_dir: Path,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir / "adapter")
    tokenizer.save_pretrained(ckpt_dir / "adapter")
    torch.save(optimizer.state_dict(), ckpt_dir / "optimizer.pt")
    rng_state = rng.getstate()
    state_payload = {
        "step": step,
        "rng_version": rng_state[0],
        "rng_internal": list(rng_state[1]),
        "rng_gauss": rng_state[2],
    }
    (ckpt_dir / "state.json").write_text(json.dumps(state_payload), encoding="utf-8")


def _load_grpo_checkpoint(
    model: PolicyModel,
    optimizer: torch.optim.Optimizer,
    rng: random.Random,
    res_dir: Path,
    device: torch.device,
) -> int:
    """Restore LoRA adapter weights, optimizer state, step counter, and RNG state."""
    if not res_dir.exists():
        raise FileNotFoundError(f"Resume checkpoint directory not found: {res_dir}")
    state_file = res_dir / "state.json"
    if not state_file.exists():
        raise FileNotFoundError(f"Missing state.json in resume checkpoint: {state_file}")

    adapter_dir = res_dir / "adapter"
    if isinstance(model, PeftModel):
        if not adapter_dir.exists():
            raise FileNotFoundError(f"Missing adapter directory in resume checkpoint: {adapter_dir}")
        adapter_weights = load_peft_weights(str(adapter_dir), device=str(device))
        set_peft_model_state_dict(model, adapter_weights)

    opt_file = res_dir / "optimizer.pt"
    if opt_file.exists():
        optimizer.load_state_dict(torch.load(opt_file, map_location=device, weights_only=True))

    payload = json.loads(state_file.read_text(encoding="utf-8"))
    start_step = int(payload["step"])
    if "rng_internal" in payload:
        rng.setstate(
            (payload["rng_version"], tuple(payload["rng_internal"]), payload["rng_gauss"])
        )
    return start_step


def _truncate_jsonl_after_step(path: Path, max_step: int) -> None:
    """Keep only records with `step <= max_step` so resumed logs stay monotonic."""
    if not path.exists():
        return
    kept: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            step = row.get("step")
            if step is None or int(step) <= max_step:
                kept.append(stripped)
    path.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")


def train_grpo(
    model: PolicyModel,
    tokenizer: PreTrainedTokenizerBase,
    train_examples: Sequence[CountdownExample],
    grpo_cfg: GRPOConfig,
    data_cfg: DataConfig,
    *,
    output_dir: str | Path,
    val_fast_examples: Sequence[CountdownExample] | None = None,
    eval_cfg: EvalConfig | None = None,
    seed: int = 42,
    resume_from: str | Path | None = None,
) -> dict[str, Any]:
    """Run pure-PyTorch GRPO / Dr. GRPO online RLVR training loop.

    Features:
      - Batched left-padded rollouts (`prompts_per_step * group_size`) with BPE-safe
        per-sequence `</answer>` stopping and exact `position_ids`.
      - Exact completion masking up to stop/EOS.
      - Micro-batched `old_logprobs`, `ref_logprobs` (via `disable_adapter()`), and
        PPO backward with gradient accumulation to stay comfortably within 24 GB VRAM.
      - Supports standard GRPO, Dr. GRPO (`dr_grpo=True`), and KL estimators `k1`/`k2`/`k3`.
    """
    if not train_examples:
        raise ValueError("train_examples must be non-empty")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_logger = JSONLLogger(out_dir / "metrics.jsonl")
    samples_logger = JSONLLogger(out_dir / "samples.jsonl")

    device = next(model.parameters()).device
    prev_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    stop_sequences = build_stop_token_sequences(tokenizer, "</answer>")
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=grpo_cfg.lr, weight_decay=grpo_cfg.weight_decay
    )

    rng = random.Random(seed)
    start_step = 0
    if resume_from is not None:
        start_step = _load_grpo_checkpoint(model, optimizer, rng, Path(resume_from), device)
        _truncate_jsonl_after_step(out_dir / "metrics.jsonl", start_step)
        _truncate_jsonl_after_step(out_dir / "samples.jsonl", start_step)
    else:
        for log_file in (out_dir / "metrics.jsonl", out_dir / "samples.jsonl"):
            if log_file.exists():
                log_file.unlink()

    pool = list(train_examples)
    last_record: dict[str, Any] = {}
    ran_any_step = False

    try:
        for step in range(start_step + 1, grpo_cfg.total_steps + 1):
            ran_any_step = True
            t0 = time.perf_counter()

            # 1. Sample a batch of prompts and repeat each G times.
            if len(pool) >= grpo_cfg.prompts_per_step:
                step_examples = rng.sample(pool, grpo_cfg.prompts_per_step)
            else:
                step_examples = [rng.choice(pool) for _ in range(grpo_cfg.prompts_per_step)]

            prompts = [
                build_prompt(
                    ex.numbers,
                    ex.target,
                    one_shot=data_cfg.one_shot,
                    prefill_reasoning=data_cfg.prefill_reasoning,
                )
                for ex in step_examples
            ]
            expanded_prompts = [p for p in prompts for _ in range(grpo_cfg.group_size)]
            expanded_examples = [ex for ex in step_examples for _ in range(grpo_cfg.group_size)]

            enc = tokenizer(expanded_prompts, return_tensors="pt", padding=True).to(device)
            prompt_len = enc["input_ids"].size(1)
            prompt_attn = enc["attention_mask"]

            # 2. Generate group rollouts under generation_mode (KV-cache ON, GC OFF).
            stopping = (
                StoppingCriteriaList(
                    [StopOnTokenSequence(stop_sequences, prompt_len, tokenizer.eos_token_id)]
                )
                if stop_sequences
                else None
            )
            with generation_mode(model):
                full_ids = model.generate(
                    **enc,
                    max_new_tokens=grpo_cfg.max_new_tokens,
                    do_sample=True,
                    temperature=grpo_cfg.temperature,
                    top_p=grpo_cfg.top_p,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    stopping_criteria=stopping,
                )

            comp_ids = full_ids[:, prompt_len:]
            if comp_ids.size(1) == 0:
                continue

            comp_mask, comp_lens = _build_completion_mask_from_stops(
                comp_ids, stop_sequences, tokenizer.eos_token_id, tokenizer.pad_token_id
            )
            full_attn = torch.cat([prompt_attn, comp_mask.long()], dim=1)
            full_pos_ids = _compute_position_ids(full_attn)

            # 3. Compute verifiable rewards and group-relative advantages.
            comp_texts = tokenizer.batch_decode(comp_ids, skip_special_tokens=True)
            rewards_list: list[float] = []
            format_list: list[float] = []
            exact_list: list[float] = []
            lens_correct: list[int] = []
            lens_incorrect: list[int] = []
            trimmed_texts: list[str] = []
            reasons: list[str] = []

            for ex, raw_text, tok_len in zip(expanded_examples, comp_texts, comp_lens, strict=True):
                trimmed = truncate_at_stop_string(raw_text, "</answer>")
                res = compute_countdown_reward(
                    trimmed,
                    ex.numbers,
                    ex.target,
                    format_reward=grpo_cfg.format_reward,
                    correct_reward=grpo_cfg.correct_reward,
                    prefilled_reasoning=data_cfg.prefill_reasoning,
                )
                rewards_list.append(res.reward)
                format_list.append(1.0 if res.format_valid else 0.0)
                exact_list.append(1.0 if res.exact_match else 0.0)
                trimmed_texts.append(trimmed)
                reasons.append(res.reason)
                if res.exact_match:
                    lens_correct.append(tok_len)
                else:
                    lens_incorrect.append(tok_len)

            rewards_t = torch.tensor(rewards_list, dtype=torch.float32, device=device)
            advantages, zero_std_frac = compute_group_advantages(
                rewards_t, group_size=grpo_cfg.group_size, dr_grpo=grpo_cfg.dr_grpo
            )

            # 4. Compute detached old_logprobs and ref_logprobs in micro-batches.
            # Always track true KL drift against pi_ref even when beta == 0.0.
            model.eval()
            old_logprobs = _compute_batched_logprobs(
                model, full_ids, full_attn, prompt_len, grpo_cfg.micro_batch_size
            )
            with reference_policy_context(model):
                ref_logprobs = _compute_batched_logprobs(
                    model, full_ids, full_attn, prompt_len, grpo_cfg.micro_batch_size
                )

            # 5. Run `ppo_epochs` clipped policy-gradient updates with micro-batching.
            # Skip optimizer updates when all advantages are zero AND beta == 0.0 so
            # AdamW momentum doesn't drift weights on a zero-signal step.
            skip_update = zero_std_frac >= 1.0 - 1e-9 and grpo_cfg.beta == 0.0
            total_bsz = full_ids.size(0)
            epoch_losses: list[float] = []
            epoch_pg_losses: list[float] = []
            epoch_kls: list[float] = []
            epoch_clips: list[float] = []
            epoch_entropies: list[float] = []
            epoch_grad_norms: list[float] = []

            if skip_update:
                with torch.no_grad():
                    loss_diag = compute_grpo_loss(
                        old_logprobs,
                        old_logprobs,
                        ref_logprobs,
                        advantages,
                        comp_mask,
                        beta=0.0,
                        kl_estimator=grpo_cfg.kl_estimator,
                        dr_grpo=grpo_cfg.dr_grpo,
                        max_completion_len=grpo_cfg.max_new_tokens,
                    )
                    # Compute token entropy cleanly in micro-batches.
                    ent_sum = 0.0
                    tok_sum = 0.0
                    for mb_start in range(0, total_bsz, grpo_cfg.micro_batch_size):
                        mb_end = min(mb_start + grpo_cfg.micro_batch_size, total_bsz)
                        logits = model(
                            input_ids=full_ids[mb_start:mb_end],
                            attention_mask=full_attn[mb_start:mb_end],
                            position_ids=full_pos_ids[mb_start:mb_end],
                        ).logits
                        _, ent = compute_per_token_logprobs_and_entropy(
                            logits,
                            full_ids[mb_start:mb_end],
                            prompt_len=prompt_len,
                            compute_entropy=True,
                        )
                        del logits
                        if ent is not None:
                            mb_m = comp_mask[mb_start:mb_end]
                            ent_sum += float((ent * mb_m).sum().item())
                            tok_sum += float(mb_m.sum().item())

                epoch_losses.append(0.0)
                epoch_pg_losses.append(0.0)
                epoch_kls.append(float(loss_diag.kl_metric.item()))
                epoch_clips.append(0.0)
                epoch_entropies.append(ent_sum / max(tok_sum, 1.0))
                epoch_grad_norms.append(0.0)
            else:
                model.train()
                for _ in range(grpo_cfg.ppo_epochs):
                    optimizer.zero_grad(set_to_none=True)
                    acc_loss = 0.0
                    acc_pg = 0.0
                    acc_kl_toks = 0.0
                    acc_clip_toks = 0.0
                    acc_ent_toks = 0.0
                    acc_toks = 0.0

                    for mb_start in range(0, total_bsz, grpo_cfg.micro_batch_size):
                        mb_end = min(mb_start + grpo_cfg.micro_batch_size, total_bsz)
                        mb_ids = full_ids[mb_start:mb_end]
                        mb_attn = full_attn[mb_start:mb_end]
                        mb_pos = full_pos_ids[mb_start:mb_end]
                        mb_mask = comp_mask[mb_start:mb_end]
                        mb_old_lp = old_logprobs[mb_start:mb_end]
                        mb_ref_lp = ref_logprobs[mb_start:mb_end]
                        mb_adv = advantages[mb_start:mb_end]

                        logits = model(
                            input_ids=mb_ids,
                            attention_mask=mb_attn,
                            position_ids=mb_pos,
                        ).logits
                        logprobs, entropy = compute_per_token_logprobs_and_entropy(
                            logits, mb_ids, prompt_len=prompt_len, compute_entropy=True
                        )
                        del logits

                        loss_out = compute_grpo_loss(
                            logprobs,
                            mb_old_lp,
                            mb_ref_lp,
                            mb_adv,
                            mb_mask,
                            beta=grpo_cfg.beta,
                            clip_low=grpo_cfg.clip_low,
                            clip_high=grpo_cfg.clip_high,
                            kl_estimator=grpo_cfg.kl_estimator,
                            dr_grpo=grpo_cfg.dr_grpo,
                            max_completion_len=grpo_cfg.max_new_tokens,
                        )

                        weight = (mb_end - mb_start) / float(total_bsz)
                        (loss_out.loss * weight).backward()

                        mb_tok_count = float(mb_mask.sum().item())
                        acc_loss += float(loss_out.loss.detach().item()) * weight
                        acc_pg += float(loss_out.pg_loss.item()) * weight
                        acc_kl_toks += float(loss_out.kl_metric.item()) * mb_tok_count
                        acc_clip_toks += float(loss_out.clip_fraction.item()) * mb_tok_count
                        if entropy is not None:
                            acc_ent_toks += float((entropy * mb_mask).sum().item())
                        acc_toks += mb_tok_count

                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(
                            trainable_params, grpo_cfg.max_grad_norm
                        ).item()
                    )
                    optimizer.step()

                    denom_toks = max(acc_toks, 1.0)
                    epoch_losses.append(acc_loss)
                    epoch_pg_losses.append(acc_pg)
                    epoch_kls.append(acc_kl_toks / denom_toks)
                    epoch_clips.append(acc_clip_toks / denom_toks)
                    epoch_entropies.append(acc_ent_toks / denom_toks)
                    epoch_grad_norms.append(grad_norm)

            step_time = time.perf_counter() - t0
            record: dict[str, Any] = {
                "stage": "dr_grpo" if grpo_cfg.dr_grpo else "grpo",
                "step": step,
                "reward/mean": float(rewards_t.mean().item()),
                "reward/std": float(rewards_t.std(unbiased=False).item()),
                "reward/format_rate": sum(format_list) / len(format_list),
                "reward/exact_match_rate": sum(exact_list) / len(exact_list),
                "group/zero_std_fraction": zero_std_frac,
                "optim/loss": sum(epoch_losses) / len(epoch_losses),
                "optim/pg_loss": sum(epoch_pg_losses) / len(epoch_pg_losses),
                "optim/kl": sum(epoch_kls) / len(epoch_kls),
                "optim/clip_fraction": sum(epoch_clips) / len(epoch_clips),
                "optim/grad_norm": sum(epoch_grad_norms) / len(epoch_grad_norms),
                "optim/skipped_update": skip_update,
                "policy/entropy": sum(epoch_entropies) / len(epoch_entropies),
                "length/mean_all": sum(comp_lens) / len(comp_lens),
                "length/mean_correct": (
                    sum(lens_correct) / len(lens_correct) if lens_correct else None
                ),
                "length/mean_incorrect": (
                    sum(lens_incorrect) / len(lens_incorrect) if lens_incorrect else None
                ),
                "perf/step_sec": step_time,
            }

            if (
                val_fast_examples
                and grpo_cfg.eval_every > 0
                and step % grpo_cfg.eval_every == 0
            ):
                from grpo_rlvr.eval.evaluator import evaluate_countdown

                e_cfg = eval_cfg or EvalConfig()
                val_summary, _ = evaluate_countdown(
                    model,
                    tokenizer,
                    val_fast_examples,
                    num_samples=e_cfg.fast_num_samples,
                    pass_k=(1,),
                    batch_size=e_cfg.batch_size,
                    max_new_tokens=e_cfg.max_new_tokens,
                    temperature=e_cfg.fast_temperature,
                    top_p=e_cfg.top_p,
                    one_shot=data_cfg.one_shot,
                    prefill_reasoning=data_cfg.prefill_reasoning,
                    format_reward=grpo_cfg.format_reward,
                    correct_reward=grpo_cfg.correct_reward,
                    max_saved_samples=0,
                )
                record["val_fast/pass@1"] = val_summary.pass_at_k.get("pass@1", 0.0)
                record["val_fast/format_rate"] = val_summary.format_rate
                record["val_fast/mean_length"] = val_summary.mean_length_all

            metrics_logger.log(record)
            last_record = record

            if grpo_cfg.sample_log_every > 0 and (
                step == 1 or step % grpo_cfg.sample_log_every == 0 or step == grpo_cfg.total_steps
            ):
                samples_logger.log(
                    {
                        "step": step,
                        "id": expanded_examples[0].id,
                        "numbers": expanded_examples[0].numbers,
                        "target": expanded_examples[0].target,
                        "completion": trimmed_texts[0],
                        "reward": rewards_list[0],
                        "reason": reasons[0],
                        "token_length": comp_lens[0],
                    }
                )

            if grpo_cfg.save_every > 0 and step % grpo_cfg.save_every == 0:
                _save_grpo_checkpoint(model, tokenizer, optimizer, step, rng, out_dir / "checkpoint")

        if ran_any_step:
            _save_grpo_checkpoint(
                model, tokenizer, optimizer, grpo_cfg.total_steps, rng, out_dir / "final"
            )
    finally:
        tokenizer.padding_side = prev_padding_side

    return {
        "steps": grpo_cfg.total_steps if ran_any_step else start_step,
        "final_metrics": last_record,
        "adapter_dir": str(out_dir / "final" / "adapter"),
    }
