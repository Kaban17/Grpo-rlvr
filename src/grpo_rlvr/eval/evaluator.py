"""Evaluation loop for Countdown: pass@1, pass@k, format rate, and length stats."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import PreTrainedTokenizerBase, StoppingCriteriaList

from grpo_rlvr.algorithms.math_ops import compute_group_advantages, estimate_pass_at_k
from grpo_rlvr.data.countdown import CountdownExample, build_prompt
from grpo_rlvr.models.lora_model import (
    PolicyModel,
    StopOnTokenSequence,
    build_stop_token_sequences,
    generation_mode,
    truncate_at_stop_string,
)
from grpo_rlvr.rewards.countdown import compute_countdown_reward


@dataclass(frozen=True)
class EvalSummary:
    """Aggregated evaluation metrics on a Countdown split."""

    num_examples: int
    num_samples_per_example: int
    pass_at_k: dict[str, float]
    mean_reward: float
    format_rate: float
    exact_match_rate: float
    zero_std_fraction: float
    mean_length_all: float
    mean_length_correct: float
    mean_length_incorrect: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_completion_token_lengths(
    completion_ids: torch.Tensor,
    eos_token_id: int | None,
    pad_token_id: int | None,
) -> list[int]:
    """Count non-padding completion tokens up to and including the first EOS token."""
    lengths: list[int] = []
    for row in completion_ids.tolist():
        length = 0
        for tok in row:
            if pad_token_id is not None and tok == pad_token_id and pad_token_id != eos_token_id:
                break
            length += 1
            if eos_token_id is not None and tok == eos_token_id:
                break
        lengths.append(length)
    return lengths


def evaluate_countdown(
    model: PolicyModel,
    tokenizer: PreTrainedTokenizerBase,
    examples: Sequence[CountdownExample],
    *,
    num_samples: int = 8,
    pass_k: Sequence[int] = (1, 8),
    batch_size: int = 16,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.95,
    one_shot: bool = True,
    prefill_reasoning: bool = True,
    format_reward: float = 0.1,
    correct_reward: float = 1.0,
    max_saved_samples: int = 16,
    output_dir: str | Path | None = None,
) -> tuple[EvalSummary, list[dict[str, Any]]]:
    """Evaluate a model on Countdown examples and return summary + qualitative samples."""
    if not examples:
        raise ValueError("examples must be non-empty")
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}")
    if temperature == 0.0 and num_samples > 1:
        raise ValueError("temperature must be > 0.0 when num_samples > 1")

    device = next(model.parameters()).device
    prev_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    stop_sequences = build_stop_token_sequences(tokenizer, "</answer>")
    do_sample = temperature > 0.0

    all_rewards: list[float] = []
    all_format: list[float] = []
    all_exact: list[float] = []
    lengths_all: list[int] = []
    lengths_correct: list[int] = []
    lengths_incorrect: list[int] = []
    saved_samples: list[dict[str, Any]] = []

    prompts_per_batch = max(1, batch_size // num_samples)

    try:
        with generation_mode(model):
            for start in range(0, len(examples), prompts_per_batch):
                batch_examples = examples[start : start + prompts_per_batch]
                prompts = [
                    build_prompt(
                        ex.numbers,
                        ex.target,
                        one_shot=one_shot,
                        prefill_reasoning=prefill_reasoning,
                    )
                    for ex in batch_examples
                ]
                expanded_prompts = [p for p in prompts for _ in range(num_samples)]
                expanded_examples = [ex for ex in batch_examples for _ in range(num_samples)]

                enc = tokenizer(expanded_prompts, return_tensors="pt", padding=True).to(device)
                prompt_len = enc["input_ids"].size(1)

                stopping = (
                    StoppingCriteriaList(
                        [StopOnTokenSequence(stop_sequences, prompt_len, tokenizer.eos_token_id)]
                    )
                    if stop_sequences
                    else None
                )

                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "do_sample": do_sample,
                    "pad_token_id": tokenizer.pad_token_id,
                    "eos_token_id": tokenizer.eos_token_id,
                    "stopping_criteria": stopping,
                }
                if do_sample:
                    gen_kwargs["temperature"] = temperature
                    gen_kwargs["top_p"] = top_p

                output_ids = model.generate(**enc, **gen_kwargs)
                comp_ids = output_ids[:, prompt_len:]
                comp_texts = tokenizer.batch_decode(comp_ids, skip_special_tokens=True)
                raw_lens = _compute_completion_token_lengths(
                    comp_ids, tokenizer.eos_token_id, tokenizer.pad_token_id
                )

                for i, (ex, raw_text, raw_len) in enumerate(
                    zip(expanded_examples, comp_texts, raw_lens, strict=True)
                ):
                    trimmed = truncate_at_stop_string(raw_text, "</answer>")
                    # Keep token length consistent with truncated completion when stopped at </answer>.
                    if "</answer>" in raw_text:
                        tok_len = len(tokenizer.encode(trimmed, add_special_tokens=False))
                    else:
                        tok_len = raw_len

                    res = compute_countdown_reward(
                        trimmed,
                        ex.numbers,
                        ex.target,
                        format_reward=format_reward,
                        correct_reward=correct_reward,
                        prefilled_reasoning=prefill_reasoning,
                    )
                    all_rewards.append(res.reward)
                    all_format.append(1.0 if res.format_valid else 0.0)
                    all_exact.append(1.0 if res.exact_match else 0.0)
                    lengths_all.append(tok_len)
                    if res.exact_match:
                        lengths_correct.append(tok_len)
                    else:
                        lengths_incorrect.append(tok_len)

                    if len(saved_samples) < max_saved_samples and i % num_samples == 0:
                        saved_samples.append(
                            {
                                "id": ex.id,
                                "numbers": ex.numbers,
                                "target": ex.target,
                                "completion": trimmed,
                                "reward": res.reward,
                                "exact_match": res.exact_match,
                                "reason": res.reason,
                                "token_length": tok_len,
                            }
                        )
    finally:
        tokenizer.padding_side = prev_padding_side

    correct_counts = [
        int(sum(all_exact[i : i + num_samples])) for i in range(0, len(all_exact), num_samples)
    ]

    if num_samples > 1:
        rewards_t = torch.tensor(all_rewards, dtype=torch.float32)
        _, zero_std_frac = compute_group_advantages(rewards_t, group_size=num_samples)
    else:
        zero_std_frac = 0.0

    valid_ks = [k for k in pass_k if 1 <= k <= num_samples]
    pass_at_k_scores = {
        f"pass@{k}": sum(estimate_pass_at_k(num_samples, c, k) for c in correct_counts)
        / len(correct_counts)
        for k in valid_ks
    }

    summary = EvalSummary(
        num_examples=len(examples),
        num_samples_per_example=num_samples,
        pass_at_k=pass_at_k_scores,
        mean_reward=sum(all_rewards) / len(all_rewards),
        format_rate=sum(all_format) / len(all_format),
        exact_match_rate=sum(all_exact) / len(all_exact),
        zero_std_fraction=zero_std_frac,
        mean_length_all=sum(lengths_all) / len(lengths_all),
        mean_length_correct=(
            sum(lengths_correct) / len(lengths_correct) if lengths_correct else 0.0
        ),
        mean_length_incorrect=(
            sum(lengths_incorrect) / len(lengths_incorrect) if lengths_incorrect else 0.0
        ),
    )
    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "summary.json").write_text(
            json.dumps(summary.to_dict(), indent=2), encoding="utf-8"
        )
        with (out_path / "samples.jsonl").open("w", encoding="utf-8") as f:
            for sample in saved_samples:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    return summary, saved_samples
