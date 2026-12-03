"""Model loading, LoRA reference-policy switching, and generation utilities."""

from grpo_rlvr.models.lora_model import (
    StopOnTokenSequence,
    attach_lora,
    build_stop_token_sequences,
    generation_mode,
    load_policy_model_and_tokenizer,
    merge_and_save_lora,
    reference_policy_context,
    resolve_torch_dtype,
    truncate_at_stop_string,
)

__all__ = [
    "StopOnTokenSequence",
    "attach_lora",
    "build_stop_token_sequences",
    "generation_mode",
    "load_policy_model_and_tokenizer",
    "merge_and_save_lora",
    "reference_policy_context",
    "resolve_torch_dtype",
    "truncate_at_stop_string",
]
