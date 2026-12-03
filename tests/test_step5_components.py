"""Offline CPU unit tests for Step 5: config, LoRA ref-policy, stopping criteria, logger, evaluator."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from grpo_rlvr.config import GRPOConfig, LoRAConfig, load_config
from grpo_rlvr.data.countdown import generate_countdown_splits
from grpo_rlvr.eval.evaluator import _compute_completion_token_lengths, evaluate_countdown
from grpo_rlvr.models.lora_model import (
    StopOnTokenSequence,
    attach_lora,
    build_stop_token_sequences,
    generation_mode,
    merge_and_save_lora,
    reference_policy_context,
    truncate_at_stop_string,
)
from grpo_rlvr.utils.logging import JSONLLogger


def _make_tiny_qwen_and_tokenizer() -> tuple[Qwen2ForCausalLM, PreTrainedTokenizerFast]:
    vocab = {
        "<pad>": 0,
        "<eos>": 1,
        "<unk>": 2,
        "<reasoning>": 3,
        "</reasoning>": 4,
        "<answer>": 5,
        "</answer>": 6,
        "Solve": 7,
        "User:": 8,
        "Assistant:": 9,
        "Numbers:": 10,
        "Target:": 11,
        "+": 12,
        "-": 13,
        "*": 14,
        "/": 15,
    }
    for n in range(1, 30):
        vocab[str(n)] = len(vocab)

    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
    )
    tokenizer.padding_side = "left"

    cfg = Qwen2Config(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=1,
    )
    model = Qwen2ForCausalLM(cfg)
    return model, tokenizer


def test_config_inheritance_empty_section_and_overrides(tmp_path: Path):
    base_yaml = tmp_path / "base.yaml"
    base_yaml.write_text(
        "run_name: base\n"
        "sft:\n"
        "grpo:\n"
        "  beta: 0.04\n"
        "  group_size: 8\n",
        encoding="utf-8",
    )
    exp_yaml = tmp_path / "dr_grpo.yaml"
    exp_yaml.write_text(
        "base_config: base.yaml\n"
        "run_name: dr_grpo\n"
        "grpo:\n"
        "  beta: 0.0\n"
        "  dr_grpo: true\n",
        encoding="utf-8",
    )
    cfg = load_config(exp_yaml, overrides={"grpo": {"total_steps": 50}})
    assert cfg.run_name == "dr_grpo"
    assert cfg.sft.epochs == 2
    assert cfg.grpo.beta == 0.0
    assert cfg.grpo.group_size == 8
    assert cfg.grpo.dr_grpo is True
    assert cfg.grpo.total_steps == 50
    assert isinstance(cfg.grpo, GRPOConfig)

    with pytest.raises(ValueError, match="Unknown config keys"):
        load_config(overrides={"nonexistent_key": 123})


def test_lora_ref_policy_context_and_generation_mode(tmp_path: Path):
    torch.manual_seed(0)
    base_model, tokenizer = _make_tiny_qwen_and_tokenizer()
    input_ids = torch.tensor([[7, 8, 9, 10]])

    # Calling reference_policy_context on a non-PeftModel must fail loudly by default.
    with pytest.raises(TypeError, match="requires a PeftModel"), reference_policy_context(base_model):
        pass

    base_model.eval()
    with torch.no_grad():
        base_logits = base_model(input_ids=input_ids).logits

    lora_cfg = LoRAConfig(enabled=True, r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"])
    peft_model = attach_lora(base_model, lora_cfg)
    peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_model.config.use_cache = False
    peft_model.train()

    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.fill_(0.5)

    adapted_logits = peft_model(input_ids=input_ids).logits
    assert not torch.allclose(adapted_logits, base_logits, atol=1e-4)

    with reference_policy_context(peft_model):
        assert peft_model.training is False
        ref_logits = peft_model(input_ids=input_ids).logits
    assert peft_model.training is True
    assert torch.allclose(ref_logits, base_logits, atol=1e-5)

    with generation_mode(peft_model):
        assert peft_model.training is False
        assert peft_model.config.use_cache is True
        assert peft_model.is_gradient_checkpointing is False
    assert peft_model.training is True
    assert peft_model.config.use_cache is False
    assert peft_model.is_gradient_checkpointing is True

    saved_path, merged_model = merge_and_save_lora(peft_model, tokenizer, tmp_path / "merged")
    assert (saved_path / "config.json").exists()
    assert isinstance(merged_model, Qwen2ForCausalLM)


def test_stop_on_token_sequence_per_sample_and_bpe_variants():
    # Support multiple suffix variants (simulating BPE boundary merge: [5, 6] or [42])
    crit = StopOnTokenSequence(stop_sequences=[[5, 6], [42]], prompt_len=2, eos_token_id=1)

    ids = torch.tensor([[7, 8, 3, 5], [7, 8, 4, 4], [7, 8, 4, 42]])
    done = crit(ids, None)
    assert done.shape == (3,)
    assert done.tolist() == [False, False, True]

    # Seq 0 hits [5, 6], seq 1 still running
    ids = torch.tensor([[7, 8, 3, 5, 6], [7, 8, 4, 4, 5], [7, 8, 4, 42, 0]])
    done = crit(ids, None)
    assert done.tolist() == [True, False, True]

    # Seq 1 hits EOS (1) -> all done
    ids = torch.tensor([[7, 8, 3, 5, 6, 0], [7, 8, 4, 4, 5, 1], [7, 8, 4, 42, 0, 0]])
    done = crit(ids, None)
    assert done.tolist() == [True, True, True]

    assert truncate_at_stop_string("work</reasoning><answer>1+2</answer> junk") == (
        "work</reasoning><answer>1+2</answer>"
    )

    _, tokenizer = _make_tiny_qwen_and_tokenizer()
    seqs = build_stop_token_sequences(tokenizer, "</answer>")
    assert [6] in seqs


def test_completion_lengths_with_eos_eq_pad():
    # Like Qwen2.5 where pad_token_id == eos_token_id == 1
    comp_ids = torch.tensor([[7, 8, 1, 1, 1], [7, 8, 9, 10, 11]])
    lens = _compute_completion_token_lengths(comp_ids, eos_token_id=1, pad_token_id=1)
    assert lens == [3, 5]


def test_jsonl_logger_and_evaluator_greedy_and_sampling(tmp_path: Path):
    logger = JSONLLogger(tmp_path / "metrics.jsonl")
    logger.log({"step": 1, "reward": 0.1})
    logger.log({"step": 2, "reward": 0.5})
    rows = logger.read_all()
    assert len(rows) == 2 and rows[1]["reward"] == 0.5

    model, tokenizer = _make_tiny_qwen_and_tokenizer()
    _, val, _ = generate_countdown_splits(num_train=4, num_val=3, num_val_fast=2, seed=7)

    # Verify padding_side is preserved even when caller uses right-padding.
    tokenizer.padding_side = "right"
    greedy_summary, greedy_samples = evaluate_countdown(
        model,
        tokenizer,
        val,
        num_samples=1,
        pass_k=(1, 8),
        batch_size=4,
        max_new_tokens=6,
        temperature=0.0,
        one_shot=False,
    )
    assert tokenizer.padding_side == "right"
    assert greedy_summary.zero_std_fraction == 0.0
    assert set(greedy_summary.pass_at_k.keys()) == {"pass@1"}
    assert len(greedy_samples) == 3

    with pytest.raises(ValueError, match="temperature must be > 0.0"):
        evaluate_countdown(model, tokenizer, val, num_samples=2, temperature=0.0)

    sample_summary, samples = evaluate_countdown(
        model,
        tokenizer,
        val,
        num_samples=2,
        pass_k=(1, 2),
        batch_size=4,
        max_new_tokens=8,
        temperature=1.0,
        one_shot=False,
    )
    assert sample_summary.num_examples == 3
    assert sample_summary.num_samples_per_example == 2
    assert set(sample_summary.pass_at_k.keys()) == {"pass@1", "pass@2"}
    assert len(samples) == 3
    assert sample_summary.mean_length_all > 0.0
