"""Unit tests for pure-PyTorch RLVR math primitives (GRPO, Dr. GRPO, KL k1/k3, DPO, SFT)."""

import math

import pytest
import torch
import torch.nn.functional as F

from grpo_rlvr.algorithms.math_ops import (
    compute_dpo_loss,
    compute_group_advantages,
    compute_grpo_loss,
    compute_kl_penalty,
    compute_per_token_logprobs_and_entropy,
    compute_sft_loss,
    estimate_pass_at_k,
)


def test_logprobs_and_entropy_exactness():
    torch.manual_seed(0)
    bsz, seq_len, vocab = 3, 10, 17
    prompt_len = 4
    logits = torch.randn(bsz, seq_len, vocab, requires_grad=True)
    input_ids = torch.randint(0, vocab, (bsz, seq_len))

    logprobs, entropy = compute_per_token_logprobs_and_entropy(
        logits, input_ids, prompt_len=prompt_len, compute_entropy=True, entropy_chunk_size=2
    )
    assert logprobs.shape == (bsz, seq_len - prompt_len)
    assert entropy is not None and entropy.shape == (bsz, seq_len - prompt_len)
    assert entropy.requires_grad is False

    # Compare against naive log_softmax + gather
    shifted_logits = logits[:, prompt_len - 1 : -1, :]
    ref_log_sm = F.log_softmax(shifted_logits.float(), dim=-1)
    ref_lp = ref_log_sm.gather(-1, input_ids[:, prompt_len:].unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(logprobs, ref_lp, atol=1e-6)

    # Uniform logits -> entropy == log(vocab)
    unif_logits = torch.zeros(2, 6, vocab)
    _, unif_ent = compute_per_token_logprobs_and_entropy(unif_logits, input_ids[:2, :6], prompt_len=2)
    assert unif_ent is not None
    assert torch.allclose(unif_ent, torch.full_like(unif_ent, math.log(vocab)), atol=1e-6)


def test_kl_k3_invariants_and_k1_exact_gradient():
    # 1. k3 >= 0 everywhere and == 0 when logp == ref_logp
    logp = torch.linspace(-5.0, -0.1, 50)
    ref_logp = torch.linspace(-4.0, -0.2, 50)
    k3_loss, k3_metric = compute_kl_penalty(logp, ref_logp, estimator="k3")
    assert (k3_loss >= -1e-7).all()
    assert torch.allclose(k3_loss, k3_metric)

    zero_loss, zero_metric = compute_kl_penalty(logp, logp, estimator="k3")
    assert torch.allclose(zero_loss, torch.zeros_like(logp), atol=1e-7)
    assert torch.allclose(zero_metric, torch.zeros_like(logp), atol=1e-7)

    # 2. Exact expectation check on a categorical distribution:
    # True KL(pi_theta || pi_ref) gradient vs score-function k1 loss gradient!
    theta = torch.tensor([0.8, -0.3, 0.2, -0.7], requires_grad=True)
    ref_logits = torch.tensor([0.1, 0.2, -0.4, 0.1])

    pi = F.softmax(theta, dim=-1)
    log_pi = F.log_softmax(theta, dim=-1)
    log_ref = F.log_softmax(ref_logits, dim=-1)

    true_kl = (pi * (log_pi - log_ref)).sum()
    (true_grad,) = torch.autograd.grad(true_kl, theta, retain_graph=True)

    # Expected gradient of score-function k1 under pi_theta:
    # E_{x ~ pi_theta}[ sg(log pi(x) - log ref(x)) * grad log pi(x) ]
    k1_surrogate, _ = compute_kl_penalty(log_pi, log_ref, estimator="k1")
    expected_k1_surrogate = (pi.detach() * k1_surrogate).sum()
    (k1_grad,) = torch.autograd.grad(expected_k1_surrogate, theta, retain_graph=True)
    assert torch.allclose(k1_grad, true_grad, atol=1e-6)

    # By contrast, naive autograd on (log_pi - log_ref) has ZERO expected gradient:
    naive_k1 = (pi.detach() * (log_pi - log_ref)).sum()
    (naive_grad,) = torch.autograd.grad(naive_k1, theta)
    assert torch.allclose(naive_grad, torch.zeros_like(theta), atol=1e-6)


def test_group_advantages_unbiased_false_and_dr_grpo():
    # Group 1: [0, 1, 0, 1] -> mean=0.5, biased std=0.5 -> adv=[-1, 1, -1, 1]
    # Group 2: [0.1, 0.1, 0.1, 0.1] -> zero std -> adv=[0, 0, 0, 0]
    rewards = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.1, 0.1, 0.1, 0.1])
    adv_grpo, zero_frac = compute_group_advantages(rewards, group_size=4, dr_grpo=False)
    assert zero_frac == pytest.approx(0.5)
    assert torch.allclose(
        adv_grpo, torch.tensor([-1.0, 1.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0]), atol=1e-6
    )

    adv_dr, zero_frac_dr = compute_group_advantages(rewards, group_size=4, dr_grpo=True)
    assert zero_frac_dr == pytest.approx(0.5)
    assert torch.allclose(
        adv_dr, torch.tensor([-0.5, 0.5, -0.5, 0.5, 0.0, 0.0, 0.0, 0.0]), atol=1e-6
    )


def test_grpo_length_bias_vs_dr_grpo_unbiased():
    """Verify the exact Dr. GRPO length-bias claim on per-token gradients."""
    # Two incorrect sequences (adv = -1.0): seq 0 has length 2, seq 1 has length 8.
    mask = torch.zeros(2, 8)
    mask[0, :2] = 1.0
    mask[1, :8] = 1.0
    adv = torch.tensor([-1.0, -1.0])

    # Standard GRPO: per-token gradient magnitude scales as 1 / |o_i|
    lp_grpo = torch.full((2, 8), -1.0, requires_grad=True)
    out_grpo = compute_grpo_loss(
        lp_grpo, lp_grpo.detach(), lp_grpo.detach(), adv, mask, beta=0.0, dr_grpo=False
    )
    out_grpo.loss.backward()
    assert lp_grpo.grad is not None
    # Shorter wrong answer gets 4x larger per-token penalty than longer wrong answer!
    assert lp_grpo.grad[0, 0].item() == pytest.approx(4.0 * lp_grpo.grad[1, 0].item(), rel=1e-5)
    # Masked tokens receive strictly zero gradient.
    assert torch.all(lp_grpo.grad[0, 2:] == 0.0)

    # Dr. GRPO: per-token gradient magnitude is independent of sequence length!
    lp_dr = torch.full((2, 8), -1.0, requires_grad=True)
    out_dr = compute_grpo_loss(
        lp_dr, lp_dr.detach(), lp_dr.detach(), adv, mask, beta=0.0, dr_grpo=True, max_completion_len=8
    )
    out_dr.loss.backward()
    assert lp_dr.grad is not None
    assert lp_dr.grad[0, 0].item() == pytest.approx(lp_dr.grad[1, 0].item(), rel=1e-5)
    assert torch.all(lp_dr.grad[0, 2:] == 0.0)


def test_grpo_clipping_zeros_gradient_past_bound():
    mask = torch.ones(1, 4)
    old_lp = torch.full((1, 4), -2.0)
    # ratio = exp(0.5) ≈ 1.65 > 1 + 0.2 -> clipped when adv > 0
    lp = torch.full((1, 4), -1.5, requires_grad=True)
    out = compute_grpo_loss(
        lp, old_lp, old_lp, torch.tensor([1.0]), mask, beta=0.0, clip_low=0.2, clip_high=0.2
    )
    out.loss.backward()
    assert out.clip_fraction.item() == pytest.approx(1.0)
    assert lp.grad is not None and torch.allclose(lp.grad, torch.zeros_like(lp))


def test_sft_dpo_and_pass_at_k():
    lp = torch.tensor([[-1.0, -2.0, -100.0]])
    mask = torch.tensor([[1.0, 1.0, 0.0]])
    assert compute_sft_loss(lp, mask).item() == pytest.approx(1.5)

    # DPO when policy == ref -> logits == 0 -> loss == log(2)
    c_lp = torch.tensor([[-1.0, -2.0]])
    r_lp = torch.tensor([[-1.5, -1.5]])
    dpo = compute_dpo_loss(c_lp, r_lp, c_lp, r_lp, torch.ones_like(c_lp), torch.ones_like(r_lp), beta=0.1)
    assert dpo.loss.item() == pytest.approx(math.log(2), abs=1e-6)

    # pass@k edge cases
    assert estimate_pass_at_k(8, 0, 1) == 0.0
    assert estimate_pass_at_k(8, 8, 1) == 1.0
    assert estimate_pass_at_k(8, 2, 1) == pytest.approx(0.25)
    assert estimate_pass_at_k(8, 1, 8) == pytest.approx(1.0)
