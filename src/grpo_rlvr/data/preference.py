"""Preference pair builder for DPO via rejection sampling from SFT."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from transformers import PreTrainedTokenizerBase, StoppingCriteriaList

from grpo_rlvr.data.countdown import CountdownExample, build_prompt, build_sft_completion
from grpo_rlvr.models.lora_model import (
    PolicyModel,
    StopOnTokenSequence,
    build_stop_token_sequences,
    generation_mode,
    truncate_at_stop_string,
)
from grpo_rlvr.rewards.countdown import compute_countdown_reward


@dataclass(frozen=True)
class DPOPair:
    """A single offline preference pair `(prompt, chosen, rejected)` for Countdown."""

    id: str
    prompt: str
    chosen: str
    rejected: str
    chosen_source: str  # "model" or "solver_fallback"
    numbers: list[int]
    target: int


def save_dpo_pairs_jsonl(pairs: Iterable[DPOPair], path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for pair in pairs:
            f.write(json.dumps(asdict(pair), ensure_ascii=False) + "\n")


def load_dpo_pairs_jsonl(path: str | Path) -> list[DPOPair]:
    pairs: list[DPOPair] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(DPOPair(**json.loads(line)))
    return pairs


def build_dpo_pairs_by_rejection_sampling(
    model: PolicyModel,
    tokenizer: PreTrainedTokenizerBase,
    examples: Sequence[CountdownExample],
    *,
    num_samples: int = 8,
    batch_size: int = 16,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_p: float = 0.95,
    one_shot: bool = True,
    prefill_reasoning: bool = True,
    allow_solver_fallback: bool = True,
    max_pairs: int = 2000,
) -> tuple[list[DPOPair], dict[str, Any]]:
    """Collect `(chosen, rejected)` pairs from the same policy to avoid style shortcuts.

    For each prompt, samples `num_samples` completions from `model`. If at least one
    completion is exact-match correct (`1.0`) and at least one is incorrect, pairs
    them directly (`chosen_source="model"`). If all samples are incorrect and
    `allow_solver_fallback=True`, uses the solver trace as `chosen` and logs the
    exact fallback rate for transparency.
    """
    if not examples:
        raise ValueError("examples must be non-empty")
    if num_samples < 2:
        raise ValueError("num_samples must be >= 2 for rejection sampling")

    device = next(model.parameters()).device
    prev_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    stop_sequences = build_stop_token_sequences(tokenizer, "</answer>")
    prompts_per_batch = max(1, batch_size // num_samples)

    pairs: list[DPOPair] = []
    num_model_pairs = 0
    num_fallback_pairs = 0
    num_all_correct_skipped = 0
    num_all_wrong_skipped = 0

    try:
        with generation_mode(model):
            for start in range(0, len(examples), prompts_per_batch):
                if len(pairs) >= max_pairs:
                    break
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
                enc = tokenizer(expanded_prompts, return_tensors="pt", padding=True).to(device)
                prompt_len = enc["input_ids"].size(1)

                stopping = (
                    StoppingCriteriaList(
                        [StopOnTokenSequence(stop_sequences, prompt_len, tokenizer.eos_token_id)]
                    )
                    if stop_sequences
                    else None
                )
                output_ids = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    stopping_criteria=stopping,
                )
                comp_texts = tokenizer.batch_decode(
                    output_ids[:, prompt_len:], skip_special_tokens=True
                )

                for p_idx, (ex, prompt) in enumerate(zip(batch_examples, prompts, strict=True)):
                    if len(pairs) >= max_pairs:
                        break
                    group_texts = comp_texts[p_idx * num_samples : (p_idx + 1) * num_samples]
                    correct_list: list[str] = []
                    wrong_formatted: list[str] = []
                    wrong_any: list[str] = []

                    for raw in group_texts:
                        trimmed = truncate_at_stop_string(raw, "</answer>")
                        res = compute_countdown_reward(
                            trimmed,
                            ex.numbers,
                            ex.target,
                            prefilled_reasoning=prefill_reasoning,
                        )
                        if res.exact_match:
                            correct_list.append(trimmed)
                        else:
                            wrong_any.append(trimmed)
                            if res.format_valid:
                                wrong_formatted.append(trimmed)

                    # Prefer a well-formatted wrong answer as rejected so DPO learns
                    # arithmetic correctness rather than just XML formatting.
                    rejected_pool = wrong_formatted if wrong_formatted else wrong_any

                    if correct_list and rejected_pool:
                        pairs.append(
                            DPOPair(
                                id=ex.id,
                                prompt=prompt,
                                chosen=correct_list[0],
                                rejected=rejected_pool[0],
                                chosen_source="model",
                                numbers=ex.numbers,
                                target=ex.target,
                            )
                        )
                        num_model_pairs += 1
                    elif not rejected_pool:
                        num_all_correct_skipped += 1
                    elif allow_solver_fallback:
                        pairs.append(
                            DPOPair(
                                id=ex.id,
                                prompt=prompt,
                                chosen=build_sft_completion(
                                    ex, prefilled_reasoning=prefill_reasoning
                                ),
                                rejected=rejected_pool[0],
                                chosen_source="solver_fallback",
                                numbers=ex.numbers,
                                target=ex.target,
                            )
                        )
                        num_fallback_pairs += 1
                    else:
                        num_all_wrong_skipped += 1
    finally:
        tokenizer.padding_side = prev_padding_side

    stats = {
        "total_pairs": len(pairs),
        "num_model_pairs": num_model_pairs,
        "num_fallback_pairs": num_fallback_pairs,
        "fallback_fraction": (num_fallback_pairs / len(pairs)) if pairs else 0.0,
        "num_all_correct_skipped": num_all_correct_skipped,
        "num_all_wrong_skipped": num_all_wrong_skipped,
    }
    return pairs, stats
