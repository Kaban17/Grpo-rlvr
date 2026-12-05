"""Offline CPU smoke tests for SFT, DPO pair builder, DPO, GRPO, Dr. GRPO, and resume."""

from __future__ import annotations

from pathlib import Path

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from grpo_rlvr.algorithms.dpo import train_dpo
from grpo_rlvr.algorithms.grpo import (
    _build_completion_mask_from_stops,
    _compute_position_ids,
    train_grpo,
)
from grpo_rlvr.algorithms.sft import (
    _compute_shifted_logprobs,
    tokenize_prompt_completion_batch,
    train_sft,
)
from grpo_rlvr.config import DataConfig, DPOConfig, EvalConfig, GRPOConfig, LoRAConfig, SFTConfig
from grpo_rlvr.data.countdown import generate_countdown_splits
from grpo_rlvr.data.preference import (
    build_dpo_pairs_by_rejection_sampling,
    load_dpo_pairs_jsonl,
    save_dpo_pairs_jsonl,
)
from grpo_rlvr.models.lora_model import attach_lora, merge_and_save_lora
from grpo_rlvr.utils.logging import JSONLLogger


def _make_tiny_peft_qwen(seed: int = 0):
    torch.manual_seed(seed)
    vocab = {
        "<pad>": 0,
        "<eos>": 1,
        "<unk>": 2,
        "<reasoning>": 3,
        "</reasoning>": 4,
        "<answer>": 5,
        "</answer>": 6,
        "User:": 7,
        "Assistant:": 8,
        "Numbers:": 9,
        "Target:": 10,
        "Step": 11,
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
    base = Qwen2ForCausalLM(cfg)
    lora_cfg = LoRAConfig(enabled=True, r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"])
    model = attach_lora(base, lora_cfg)
    return model, tokenizer


def test_build_completion_mask_from_stops_and_eos_eq_pad():
    comp_ids = torch.tensor(
        [
            [3, 4, 5, 6, 7, 8],  # hits stop [5, 6] at pos 3 -> len 4
            [3, 4, 1, 7, 8, 9],  # hits EOS (1) at pos 2 -> len 3
            [3, 4, 7, 8, 9, 10],  # full length -> len 6
            [0, 7, 8, 9, 10, 11],  # starts with pad (0 != eos 1) -> len 0
        ]
    )
    mask, lengths = _build_completion_mask_from_stops(
        comp_ids, stop_sequences=[[5, 6]], eos_token_id=1, pad_token_id=0
    )
    assert lengths == [4, 3, 6, 0]
    assert mask[0].tolist() == [1.0, 1.0, 1.0, 1.0, 0.0, 0.0]
    assert mask[1].tolist() == [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    assert mask[2].tolist() == [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    assert mask[3].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    # When pad_token_id == eos_token_id (Qwen2.5 default), first EOS is included (len 3).
    mask_eq, lens_eq = _build_completion_mask_from_stops(
        comp_ids[:2], stop_sequences=[[5, 6]], eos_token_id=1, pad_token_id=1
    )
    assert lens_eq == [4, 3]
    assert mask_eq[1].tolist() == [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]


def test_sft_mask_alignment_variable_prompt_lengths():
    _, tokenizer = _make_tiny_peft_qwen(seed=0)
    # Prompt 0 has 2 tokens ("User: 1"), Prompt 1 has 4 tokens ("User: 1 2 3").
    prompts = ["User: 1", "User: 1 2 3"]
    completions = ["4 5", "6"]
    ids, _, tmask, min_start = tokenize_prompt_completion_batch(
        prompts, completions, tokenizer, max_seq_len=32, device=torch.device("cpu")
    )
    assert min_start == 2
    sliced_mask = tmask[:, min_start - 1 :]

    # Verify exact targets aligned with sliced_mask == 1.0
    targets = ids[:, min_start:]
    # Seq 0: completion "4 5" + <eos> -> all 3 positions masked in (plus pad masked out)
    expected_0 = [tokenizer.convert_tokens_to_ids(t) for t in ("4", "5", "<eos>")]
    actual_0 = targets[0][sliced_mask[0] == 1.0].tolist()
    assert actual_0 == expected_0

    # Seq 1: prompt tokens "2", "3" must be masked OUT (0.0); only "6", "<eos>" masked IN (1.0).
    expected_1 = [tokenizer.convert_tokens_to_ids(t) for t in ("6", "<eos>")]
    actual_1 = targets[1][sliced_mask[1] == 1.0].tolist()
    assert actual_1 == expected_1

    # Verify gradient flows only through masked-in completion logits.
    logits = torch.randn(ids.size(0), ids.size(1), len(tokenizer), requires_grad=True)
    lp = _compute_shifted_logprobs(logits, ids, start_pos=min_start)
    loss = -(lp * sliced_mask).sum()
    loss.backward()
    assert logits.grad is not None
    # For seq 1, prompt tokens at indices 0, 1, 2 (predicting 1, 2, 3) must have zero grad.
    assert torch.all(logits.grad[1, :3, :] == 0.0)
    # Position 3 predicts first completion token "6" -> non-zero grad!
    assert logits.grad[1, 3, :].abs().sum().item() > 0.0


def test_left_right_padding_logits_equivalence_with_position_ids():
    model, _ = _make_tiny_peft_qwen(seed=4)
    model.eval()

    unpadded = torch.tensor([[7, 8, 9, 10, 11]])
    unpadded_attn = torch.ones_like(unpadded)
    # Same sequence with 2 left pads and 2 right pads
    padded = torch.tensor([[0, 0, 7, 8, 9, 10, 11, 0, 0]])
    padded_attn = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 0, 0]])
    padded_pos = _compute_position_ids(padded_attn)

    with torch.no_grad():
        out_unpadded = model(input_ids=unpadded, attention_mask=unpadded_attn).logits
        out_padded = model(
            input_ids=padded, attention_mask=padded_attn, position_ids=padded_pos
        ).logits[:, 2:7, :]

    assert torch.allclose(out_unpadded, out_padded, atol=1e-5)


def test_sft_then_dpo_pipeline_smoke(tmp_path: Path):
    model, tokenizer = _make_tiny_peft_qwen(seed=1)
    train_ex, _, _ = generate_countdown_splits(num_train=6, num_val=2, num_val_fast=2, seed=11)
    data_cfg = DataConfig(one_shot=False, prefill_reasoning=True)

    # Snapshot a frozen base weight and a trainable LoRA weight
    base_param_before = model.base_model.model.model.embed_tokens.weight.detach().clone()
    lora_b_before = {
        n: p.detach().clone() for n, p in model.named_parameters() if "lora_B" in n
    }

    sft_cfg = SFTConfig(
        num_examples=6,
        epochs=1,
        batch_size=4,
        micro_batch_size=2,
        lr=1e-2,
        max_seq_len=128,
        log_every=1,
    )
    sft_res = train_sft(model, tokenizer, train_ex, sft_cfg, data_cfg, output_dir=tmp_path / "sft")
    assert sft_res["steps"] == 2
    assert sft_res["final_loss"] > 0.0
    assert (tmp_path / "sft" / "adapter").exists()

    # Base weights must remain frozen; LoRA weights must update.
    assert torch.equal(model.base_model.model.model.embed_tokens.weight.detach(), base_param_before)
    assert any(
        not torch.equal(p.detach(), lora_b_before[n])
        for n, p in model.named_parameters()
        if "lora_B" in n
    )

    merged_dir, merged_base = merge_and_save_lora(model, tokenizer, tmp_path / "sft_merged")
    assert merged_dir.exists()

    pairs, stats = build_dpo_pairs_by_rejection_sampling(
        merged_base,
        tokenizer,
        train_ex[:4],
        num_samples=2,
        batch_size=4,
        max_new_tokens=8,
        temperature=1.0,
        one_shot=False,
        allow_solver_fallback=True,
    )
    assert len(pairs) > 0
    assert stats["total_pairs"] == len(pairs)

    pairs_path = tmp_path / "dpo_pairs.jsonl"
    save_dpo_pairs_jsonl(pairs, pairs_path)
    reloaded = load_dpo_pairs_jsonl(pairs_path)
    assert len(reloaded) == len(pairs)

    dpo_model = attach_lora(
        merged_base, LoRAConfig(enabled=True, r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"])
    )
    dpo_cfg = DPOConfig(
        beta=0.1,
        epochs=1,
        batch_size=2,
        micro_batch_size=1,
        lr=1e-3,
        max_seq_len=128,
        log_every=1,
    )
    dpo_res = train_dpo(dpo_model, tokenizer, reloaded, dpo_cfg, output_dir=tmp_path / "dpo")
    assert dpo_res["steps"] >= 1
    assert torch.isfinite(torch.tensor(dpo_res["loss"]))
    assert (tmp_path / "dpo" / "adapter").exists()


def test_grpo_dr_grpo_k1_and_fresh_model_resume_smoke(tmp_path: Path):
    train_ex, _, val_fast = generate_countdown_splits(num_train=6, num_val=4, num_val_fast=2, seed=9)
    data_cfg = DataConfig(one_shot=False, prefill_reasoning=True)
    eval_cfg = EvalConfig(fast_num_samples=1, fast_temperature=0.0, max_new_tokens=6, batch_size=4)

    # 1. Standard GRPO (k3) with fast eval + checkpoint
    model, tokenizer = _make_tiny_peft_qwen(seed=2)
    # Perturb LoRA B slightly so checkpoint weights are non-zero and distinguishable
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.fill_(0.05)

    grpo_cfg = GRPOConfig(
        total_steps=2,
        prompts_per_step=2,
        group_size=2,
        micro_batch_size=2,
        ppo_epochs=2,
        beta=0.04,
        kl_estimator="k3",
        dr_grpo=False,
        max_new_tokens=8,
        eval_every=2,
        save_every=2,
        sample_log_every=1,
    )
    out_grpo = tmp_path / "grpo_k3"
    res = train_grpo(
        model,
        tokenizer,
        train_ex,
        grpo_cfg,
        data_cfg,
        output_dir=out_grpo,
        val_fast_examples=val_fast,
        eval_cfg=eval_cfg,
        seed=42,
    )
    assert res["steps"] == 2
    assert "val_fast/pass@1" in res["final_metrics"]
    assert res["final_metrics"]["policy/entropy"] >= 0.0
    assert (out_grpo / "checkpoint" / "state.json").exists()

    # Snapshot step-2 LoRA weights
    ckpt_lora = {
        n: p.detach().clone() for n, p in model.named_parameters() if "lora_" in n
    }

    # Resume into a FRESH model (different init) with total_steps=2 (no new steps) to
    # verify adapter weights are actually loaded from `checkpoint/adapter`.
    fresh_model, fresh_tok = _make_tiny_peft_qwen(seed=999)
    res_noop = train_grpo(
        fresh_model,
        fresh_tok,
        train_ex,
        grpo_cfg,
        data_cfg,
        output_dir=out_grpo,
        resume_from=out_grpo / "checkpoint",
    )
    assert res_noop["steps"] == 2
    for n, p in fresh_model.named_parameters():
        if "lora_" in n:
            assert torch.allclose(p.detach(), ckpt_lora[n], atol=1e-6)

    # Now continue for step 3 on `fresh_model`
    grpo_cfg.total_steps = 3
    res_resume = train_grpo(
        fresh_model,
        fresh_tok,
        train_ex,
        grpo_cfg,
        data_cfg,
        output_dir=out_grpo,
        resume_from=out_grpo / "checkpoint",
    )
    assert res_resume["steps"] == 3
    rows = JSONLLogger(out_grpo / "metrics.jsonl").read_all()
    assert [r["step"] for r in rows] == [1, 2, 3]

    # 2. Dr. GRPO (beta=0.0 -> zero-std skip path) and GRPO (k1)
    for name, dr_flag, beta, kl_est in [
        ("dr_grpo", True, 0.0, "k3"),
        ("grpo_k1", False, 0.04, "k1"),
    ]:
        m, tok = _make_tiny_peft_qwen(seed=3)
        cfg = GRPOConfig(
            total_steps=1,
            prompts_per_step=2,
            group_size=2,
            micro_batch_size=2,
            ppo_epochs=1,
            beta=beta,
            kl_estimator=kl_est,  # type: ignore[arg-type]
            dr_grpo=dr_flag,
            max_new_tokens=8,
            eval_every=0,
            save_every=0,
        )
        r = train_grpo(m, tok, train_ex, cfg, data_cfg, output_dir=tmp_path / name)
        assert torch.isfinite(torch.tensor(r["final_metrics"]["optim/loss"]))
