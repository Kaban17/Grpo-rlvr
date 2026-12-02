"""Tests for Countdown generator and AST-based Fraction verifiable reward."""

from fractions import Fraction

import pytest

from grpo_rlvr.data.countdown import (
    build_prompt,
    build_sft_completion,
    generate_countdown_splits,
)
from grpo_rlvr.rewards.countdown import (
    compute_countdown_reward,
    evaluate_expression_ast,
)


def test_exact_fraction_arithmetic():
    # Classic 24-game puzzle requiring exact rational division: 8 / (3 - 8 / 3) == 24
    val, nums = evaluate_expression_ast("8 / (3 - 8 / 3)")
    assert val == Fraction(24, 1)
    assert nums == [8, 3, 8, 3]

    res = compute_countdown_reward(
        "Try rational division.\n</reasoning>\n<answer>8 / (3 - 8 / 3)</answer>",
        numbers=[3, 3, 8, 8],
        target=24,
        prefilled_reasoning=True,
    )
    assert res.reward == pytest.approx(1.0)
    assert res.exact_match is True
    assert res.numbers_valid is True
    assert res.format_valid is True


def test_reward_format_and_security_edge_cases():
    # Missing closing tag -> 0.0
    r_bad = compute_countdown_reward("8 * 3 - 5", numbers=[8, 3, 5], target=19)
    assert r_bad.reward == 0.0
    assert r_bad.format_valid is False

    # Duplicate answer tags -> 0.0 (anti-reward-hacking)
    r_dup = compute_countdown_reward(
        "ok</reasoning><answer>8*3-5</answer><answer>8*3-5</answer>",
        numbers=[8, 3, 5],
        target=19,
    )
    assert r_dup.reward == 0.0
    assert r_dup.format_valid is False

    # Trailing junk after </answer> -> 0.0
    r_junk = compute_countdown_reward(
        "ok</reasoning><answer>8*3-5</answer> extra text",
        numbers=[8, 3, 5],
        target=19,
    )
    assert r_junk.reward == 0.0

    # Arbitrary code / function call -> 0.0
    r_code = compute_countdown_reward(
        "hack</reasoning><answer>__import__('os').system('echo hi')</answer>",
        numbers=[8, 3, 5],
        target=19,
    )
    assert r_code.reward == 0.0

    # Unary minus or power operator -> 0.0
    r_unary = compute_countdown_reward(
        "ok</reasoning><answer>-5 + 8 * 3</answer>",
        numbers=[8, 3, 5],
        target=19,
    )
    assert r_unary.reward == 0.0

    # Wrong multiset of numbers -> format_reward (0.1)
    r_wrong_nums = compute_countdown_reward(
        "ok</reasoning><answer>10 + 9</answer>",
        numbers=[8, 3, 5],
        target=19,
    )
    assert r_wrong_nums.reward == pytest.approx(0.1)
    assert r_wrong_nums.format_valid is True
    assert r_wrong_nums.numbers_valid is False

    # Right numbers, wrong target -> format_reward (0.1)
    r_wrong_target = compute_countdown_reward(
        "ok</reasoning><answer>8 + 3 + 5</answer>",
        numbers=[8, 3, 5],
        target=19,
    )
    assert r_wrong_target.reward == pytest.approx(0.1)
    assert r_wrong_target.numbers_valid is True
    assert r_wrong_target.exact_match is False

    # Division by zero -> format_reward (0.1)
    r_div0 = compute_countdown_reward(
        "ok</reasoning><answer>8 / (5 - 5)</answer>",
        numbers=[8, 5, 5],
        target=19,
    )
    assert r_div0.reward == pytest.approx(0.1)
    assert r_div0.reason == "division_by_zero"


def test_countdown_splits_are_disjoint_and_solvable():
    train, val, val_fast = generate_countdown_splits(
        num_train=60, num_val=20, num_val_fast=8, seed=123
    )
    assert len(train) == 60
    assert len(val) == 20
    assert len(val_fast) == 8

    train_sigs = {ex.signature() for ex in train}
    val_sigs = {ex.signature() for ex in val}
    assert train_sigs.isdisjoint(val_sigs)

    # Every generated SFT trace must score 1.0 under the strict verifier.
    for ex in train[:20] + val:
        prompt = build_prompt(ex.numbers, ex.target)
        assert prompt.endswith("<reasoning>\n")
        completion = build_sft_completion(ex, prefilled_reasoning=True)
        res = compute_countdown_reward(
            completion, ex.numbers, ex.target, prefilled_reasoning=True
        )
        assert res.reward == pytest.approx(1.0), f"Failed on {ex}: {res}"
