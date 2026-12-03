"""Dataclass configuration schema and YAML loader with inheritance support."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar

import yaml

T = TypeVar("T")


@dataclass
class ModelConfig:
    model_name_or_path: str = "Qwen/Qwen2.5-1.5B"
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    attn_implementation: str = "sdpa"
    gradient_checkpointing: bool = True
    trust_remote_code: bool = False


@dataclass
class LoRAConfig:
    enabled: bool = True
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


@dataclass
class DataConfig:
    data_dir: str = "data/countdown"
    num_train: int = 4000
    num_val: int = 256
    num_val_fast: int = 64
    operand_counts: list[int] = field(default_factory=lambda: [3, 4])
    one_shot: bool = True
    prefill_reasoning: bool = True
    seed: int = 42


@dataclass
class EvalConfig:
    num_samples: int = 8
    pass_k: list[int] = field(default_factory=lambda: [1, 8])
    batch_size: int = 16
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.95
    fast_num_samples: int = 1
    fast_temperature: float = 0.0


@dataclass
class SFTConfig:
    num_examples: int = 2000
    epochs: int = 2
    batch_size: int = 16
    micro_batch_size: int = 4
    lr: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    max_seq_len: int = 512
    log_every: int = 10


@dataclass
class DPOConfig:
    pairs_path: str = "data/countdown/dpo_pairs.jsonl"
    beta: float = 0.1
    epochs: int = 2
    batch_size: int = 16
    micro_batch_size: int = 2
    lr: float = 5e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    max_seq_len: int = 512
    log_every: int = 10


@dataclass
class GRPOConfig:
    total_steps: int = 150
    prompts_per_step: int = 4
    group_size: int = 8
    micro_batch_size: int = 4
    ppo_epochs: int = 2
    lr: float = 1e-5
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    beta: float = 0.04
    clip_low: float = 0.2
    clip_high: float = 0.2
    kl_estimator: Literal["k1", "k2", "k3"] = "k3"
    dr_grpo: bool = False
    max_new_tokens: int = 256
    temperature: float = 0.8
    top_p: float = 0.95
    format_reward: float = 0.1
    correct_reward: float = 1.0
    eval_every: int = 50
    save_every: int = 50
    sample_log_every: int = 25


@dataclass
class ExperimentConfig:
    run_name: str = "default"
    output_dir: str = "outputs/default"
    seed: int = 42
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    data: DataConfig = field(default_factory=DataConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    sft: SFTConfig = field(default_factory=SFTConfig)
    dpo: DPOConfig = field(default_factory=DPOConfig)
    grpo: GRPOConfig = field(default_factory=GRPOConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def _from_dict(cls: type[T], raw: dict[str, Any]) -> T:
    if not is_dataclass(cls):
        return raw  # type: ignore[return-value]
    valid_fields = {f.name: f for f in fields(cls)}
    unknown = set(raw.keys()) - set(valid_fields.keys())
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")

    kwargs: dict[str, Any] = {}
    nested_types: dict[str, type[Any]] = {
        "model": ModelConfig,
        "lora": LoRAConfig,
        "data": DataConfig,
        "eval": EvalConfig,
        "sft": SFTConfig,
        "dpo": DPOConfig,
        "grpo": GRPOConfig,
    }
    for name, val in raw.items():
        if name in nested_types:
            kwargs[name] = nested_types[name]() if val is None else _from_dict(nested_types[name], val)
        else:
            kwargs[name] = val
    return cls(**kwargs)


def _load_yaml_with_base(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise TypeError(f"Expected YAML mapping in {path}")
    base_rel = data.pop("base_config", None)
    if base_rel is not None:
        base_path = (path.parent / base_rel).resolve()
        base_data = _load_yaml_with_base(base_path)
        data = _deep_merge(base_data, data)
    return data


def load_config(
    path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> ExperimentConfig:
    """Load an `ExperimentConfig` from YAML (with optional `base_config` inheritance)."""
    raw: dict[str, Any] = {}
    if path is not None:
        raw = _load_yaml_with_base(Path(path))
    if overrides:
        raw = _deep_merge(raw, overrides)
    return _from_dict(ExperimentConfig, raw)
