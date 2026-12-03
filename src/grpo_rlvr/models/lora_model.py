"""Model loading, LoRA reference-policy context (`disable_adapter`), and generation helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    StoppingCriteria,
)

from grpo_rlvr.config import LoRAConfig, ModelConfig

PolicyModel = PreTrainedModel | PeftModel


def resolve_torch_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    """Resolve configured dtype safely for the target device."""
    if device.type == "cpu" and dtype_name in ("bfloat16", "float16"):
        return torch.float32
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_name!r}")
    return mapping[dtype_name]


def _enable_checkpointing(model: PolicyModel) -> None:
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            model.gradient_checkpointing_enable()


def _disable_checkpointing(model: PolicyModel) -> None:
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()


def attach_lora(model: PreTrainedModel, lora_cfg: LoRAConfig) -> PeftModel:
    """Attach LoRA adapters to a causal LM and enable input grads for checkpointing."""
    peft_cfg = LoraConfig(
        r=lora_cfg.r,
        lora_alpha=lora_cfg.lora_alpha,
        lora_dropout=lora_cfg.lora_dropout,
        target_modules=list(lora_cfg.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, peft_cfg)
    if hasattr(peft_model, "enable_input_require_grads"):
        peft_model.enable_input_require_grads()
    return peft_model


def load_policy_model_and_tokenizer(
    model_cfg: ModelConfig,
    lora_cfg: LoRAConfig,
    *,
    device: torch.device | str | None = None,
    adapter_path: str | Path | None = None,
) -> tuple[PolicyModel, PreTrainedTokenizerBase]:
    """Load a causal LM + tokenizer with left padding and optional LoRA adapters."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    dtype = resolve_torch_dtype(model_cfg.dtype, device)

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg.model_name_or_path,
        trust_remote_code=model_cfg.trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    load_kwargs: dict[str, object] = {
        "torch_dtype": dtype,
        "trust_remote_code": model_cfg.trust_remote_code,
    }
    if device.type == "cuda" and model_cfg.attn_implementation:
        load_kwargs["attn_implementation"] = model_cfg.attn_implementation

    base_model = AutoModelForCausalLM.from_pretrained(model_cfg.model_name_or_path, **load_kwargs)
    base_model.to(device)

    model: PolicyModel = base_model
    if adapter_path is not None:
        model = PeftModel.from_pretrained(base_model, str(adapter_path), is_trainable=True)
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    elif lora_cfg.enabled:
        model = attach_lora(base_model, lora_cfg)

    if model_cfg.gradient_checkpointing:
        _enable_checkpointing(model)
        model.config.use_cache = False

    return model, tokenizer


@contextmanager
def reference_policy_context(
    model: PolicyModel,
    *,
    require_peft: bool = True,
) -> Iterator[None]:
    """Evaluate frozen base weights (`pi_ref`) without holding a second model in VRAM.

    Uses `model.disable_adapter()` under `torch.no_grad()` and `eval()` mode,
    restoring the previous training state on exit. Raises `TypeError` if `require_peft`
    is True and `model` is not a `PeftModel` (preventing silent `pi_ref == pi_theta`).
    """
    if require_peft and not isinstance(model, PeftModel):
        raise TypeError(
            "reference_policy_context requires a PeftModel to disable LoRA adapters; "
            f"got {type(model).__name__}"
        )

    was_training = model.training
    model.eval()
    try:
        if isinstance(model, PeftModel):
            with torch.no_grad(), model.disable_adapter():
                yield
        else:
            with torch.no_grad():
                yield
    finally:
        if was_training:
            model.train()


@contextmanager
def generation_mode(model: PolicyModel) -> Iterator[None]:
    """Temporarily disable gradient checkpointing and enable KV-cache for fast rollouts."""
    was_training = model.training
    had_gc = bool(getattr(model, "is_gradient_checkpointing", False))
    prev_use_cache = getattr(model.config, "use_cache", True)

    model.eval()
    if had_gc:
        _disable_checkpointing(model)
    model.config.use_cache = True
    try:
        with torch.no_grad():
            yield
    finally:
        model.config.use_cache = prev_use_cache
        if had_gc:
            _enable_checkpointing(model)
        if was_training:
            model.train()


def merge_and_save_lora(
    model: PolicyModel,
    tokenizer: PreTrainedTokenizerBase,
    save_dir: str | Path,
) -> tuple[Path, PreTrainedModel]:
    """Merge LoRA weights into the base model in-place and save to `save_dir`.

    Note: `PeftModel.merge_and_unload()` mutates `model` destructively (removes LoRA
    layers). Call this only after training/eval on the LoRA model is finished.
    Returns `(save_dir_path, merged_base_model)`.
    """
    out = Path(save_dir)
    out.mkdir(parents=True, exist_ok=True)
    merged: PreTrainedModel = (
        model.merge_and_unload() if isinstance(model, PeftModel) else model
    )
    merged.save_pretrained(out)
    tokenizer.save_pretrained(out)
    return out, merged


def build_stop_token_sequences(
    tokenizer: PreTrainedTokenizerBase,
    stop_str: str = "</answer>",
) -> list[list[int]]:
    """Collect unique token-ID sequences for `stop_str` across common BPE boundary prefixes.

    In byte-level BPE tokenizers (e.g. Qwen2.5), `5</answer>` or `)</answer>` can
    tokenize `</answer>` differently from standalone `</answer>`. Precomputing the
    unique suffix variants keeps stopping purely in token-ID space (no per-step decode).
    """
    variants: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    unk_id = tokenizer.unk_token_id

    standalone = tokenizer.encode(stop_str, add_special_tokens=False)
    if standalone and (unk_id is None or unk_id not in standalone):
        seen.add(tuple(standalone))
        variants.append(standalone)

    for prefix in (" ", ")", "0", "9", "\n"):
        pref_ids = tokenizer.encode(prefix, add_special_tokens=False)
        full_ids = tokenizer.encode(prefix + stop_str, add_special_tokens=False)
        if not full_ids:
            continue
        # Strip matching prefix tokens; if the boundary merged, keep the merged suffix.
        match_len = 0
        while (
            match_len < len(pref_ids)
            and match_len < len(full_ids)
            and pref_ids[match_len] == full_ids[match_len]
        ):
            match_len += 1
        suffix = full_ids[match_len:]
        if suffix and (unk_id is None or unk_id not in suffix) and tuple(suffix) not in seen:
            seen.add(tuple(suffix))
            variants.append(suffix)

    return variants


class StopOnTokenSequence(StoppingCriteria):
    """Per-sequence token-ID stopping criterion supporting multiple BPE suffix variants.

    Returns a `BoolTensor` of shape `(batch_size,)` so `transformers.generate()` stops
    and pads finished sequences immediately without waiting for the longest sequence
    and without per-step GPU->CPU synchronization.
    """

    def __init__(
        self,
        stop_sequences: list[list[int]],
        prompt_len: int,
        eos_token_id: int | None = None,
    ) -> None:
        super().__init__()
        valid = [seq for seq in stop_sequences if seq]
        if not valid:
            raise ValueError("stop_sequences must contain at least one non-empty sequence")
        self.stop_sequences = valid
        self.prompt_len = prompt_len
        self.eos_token_id = eos_token_id
        self._done: torch.Tensor | None = None
        self._cached_device: torch.device | None = None
        self._cached_targets: list[torch.Tensor] = []

    def _get_targets(self, device: torch.device, dtype: torch.dtype) -> list[torch.Tensor]:
        if self._cached_device != device or not self._cached_targets:
            self._cached_targets = [
                torch.tensor(seq, dtype=dtype, device=device) for seq in self.stop_sequences
            ]
            self._cached_device = device
        return self._cached_targets

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: tuple[torch.FloatTensor, ...] | None,
        **kwargs,
    ) -> torch.BoolTensor:
        bsz, seq_len = input_ids.shape
        if self._done is None or self._done.numel() != bsz or self._done.device != input_ids.device:
            self._done = torch.zeros(bsz, dtype=torch.bool, device=input_ids.device)

        gen_len = seq_len - self.prompt_len
        if gen_len <= 0:
            return self._done  # type: ignore[return-value]

        if self.eos_token_id is not None:
            self._done |= input_ids[:, -1] == self.eos_token_id

        for target in self._get_targets(input_ids.device, input_ids.dtype):
            k = target.numel()
            if gen_len >= k:
                tail = input_ids[:, -k:]
                self._done |= (tail == target).all(dim=1)

        return self._done  # type: ignore[return-value]


def truncate_at_stop_string(text: str, stop_str: str = "</answer>") -> str:
    """Keep everything up to and including the first `stop_str` (if present)."""
    idx = text.find(stop_str)
    if idx != -1:
        return text[: idx + len(stop_str)]
    return text
