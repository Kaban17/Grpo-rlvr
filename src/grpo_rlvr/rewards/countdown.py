"""Deterministic AST-based verifier and verifiable reward for the Countdown task.

Uses exact rational arithmetic (`fractions.Fraction`) so intermediate fractions
like `8 / (3 - 8 / 3) == 24` are evaluated without floating-point error, and
strictly forbids arbitrary code execution, unary operators, or duplicate tags.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

_REASONING_RE = re.compile(r"<reasoning>(.*?)</reasoning>", re.DOTALL)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_OPEN_REASONING_RE = re.compile(r"<reasoning>")
_CLOSE_REASONING_RE = re.compile(r"</reasoning>")
_OPEN_ANSWER_RE = re.compile(r"<answer>")
_CLOSE_ANSWER_RE = re.compile(r"</answer>")


@dataclass(frozen=True)
class CountdownRewardResult:
    """Detailed breakdown of a Countdown verification check."""

    reward: float
    format_valid: bool
    numbers_valid: bool
    exact_match: bool
    extracted_answer: str | None
    evaluated_value: Fraction | None
    reason: str


def extract_reasoning_and_answer(
    completion: str,
    *,
    prefilled_reasoning: bool = True,
) -> tuple[str | None, str | None]:
    """Extract a unique `<reasoning>...</reasoning><answer>...</answer>` pair.

    If `prefilled_reasoning=True` and the prompt already ended with `<reasoning>`,
    a leading `<reasoning>` is prepended when absent so both full completions and
    prefilled completions are verified consistently.
    """
    text = completion.strip()
    if prefilled_reasoning and not text.startswith("<reasoning>"):
        text = "<reasoning>" + text

    if (
        len(_OPEN_REASONING_RE.findall(text)) != 1
        or len(_CLOSE_REASONING_RE.findall(text)) != 1
        or len(_OPEN_ANSWER_RE.findall(text)) != 1
        or len(_CLOSE_ANSWER_RE.findall(text)) != 1
    ):
        return None, None

    r_match = _REASONING_RE.search(text)
    a_match = _ANSWER_RE.search(text)
    if r_match is None or a_match is None:
        return None, None

    # Require reasoning to close before answer opens, and no non-whitespace junk
    # between `</reasoning>` and `<answer>` or after `</answer>`.
    if r_match.end() > a_match.start():
        return None, None
    between = text[r_match.end() : a_match.start()].strip()
    after = text[a_match.end() :].strip()
    before = text[: r_match.start()].strip()
    if before or between or after:
        return None, None

    reasoning = r_match.group(1).strip()
    answer = a_match.group(1).strip()
    if not answer:
        return None, None
    return reasoning, answer


def _eval_ast_node(node: ast.AST, used_numbers: list[int]) -> Fraction:
    """Safely evaluate an arithmetic AST node using exact `Fraction` arithmetic."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, used_numbers)

    if isinstance(node, ast.Constant):
        # Reject bools (subclass of int in Python), floats, strings, None, etc.
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            raise TypeError(f"Non-integer literal not allowed: {node.value!r}")
        if node.value < 0:
            raise ValueError(f"Negative literal not allowed: {node.value!r}")
        used_numbers.append(node.value)
        return Fraction(node.value, 1)

    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left, used_numbers)
        right = _eval_ast_node(node.right, used_numbers)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError("Division by zero in expression")
            return left / right
        raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")

    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def evaluate_expression_ast(expr: str) -> tuple[Fraction, list[int]]:
    """Parse and evaluate an arithmetic expression with `+ - * /` and parentheses.

    Returns `(exact_value, list_of_integer_literals_used)`.
    Raises `ValueError` or `ZeroDivisionError` on invalid syntax or disallowed ops.
    """
    cleaned = expr.strip()
    if not cleaned:
        raise ValueError("Empty expression")
    # Allow an optional trailing `= <target>` only? No — strict expression only
    # prevents reward hacking like `1+2 = 100`.
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Syntax error in expression: {cleaned!r}") from exc

    used_numbers: list[int] = []
    value = _eval_ast_node(tree, used_numbers)
    return value, used_numbers


def compute_countdown_reward(
    completion: str,
    numbers: Sequence[int],
    target: int,
    *,
    format_reward: float = 0.1,
    correct_reward: float = 1.0,
    prefilled_reasoning: bool = True,
) -> CountdownRewardResult:
    """Compute verifiable reward for a Countdown completion.

    Scoring:
      - `0.0` if tags are malformed/duplicated or the answer is not a valid arithmetic AST.
      - `format_reward` (default 0.1) if format & AST syntax are valid, but numbers
        or final value are wrong (including division by zero).
      - `correct_reward` (default 1.0) if format is valid, exact multiset of `numbers`
        is used once each, and `Fraction(value) == Fraction(target)`.
    """
    _, answer = extract_reasoning_and_answer(
        completion, prefilled_reasoning=prefilled_reasoning
    )
    if answer is None:
        return CountdownRewardResult(
            reward=0.0,
            format_valid=False,
            numbers_valid=False,
            exact_match=False,
            extracted_answer=None,
            evaluated_value=None,
            reason="invalid_format",
        )

    try:
        value, used_numbers = evaluate_expression_ast(answer)
    except ZeroDivisionError:
        return CountdownRewardResult(
            reward=format_reward,
            format_valid=True,
            numbers_valid=False,
            exact_match=False,
            extracted_answer=answer,
            evaluated_value=None,
            reason="division_by_zero",
        )
    except (ValueError, TypeError):
        return CountdownRewardResult(
            reward=0.0,
            format_valid=False,
            numbers_valid=False,
            exact_match=False,
            extracted_answer=answer,
            evaluated_value=None,
            reason="invalid_expression",
        )

    numbers_valid = Counter(used_numbers) == Counter(numbers)
    if not numbers_valid:
        return CountdownRewardResult(
            reward=format_reward,
            format_valid=True,
            numbers_valid=False,
            exact_match=False,
            extracted_answer=answer,
            evaluated_value=value,
            reason="wrong_numbers",
        )

    exact_match = value == Fraction(target, 1)
    if not exact_match:
        return CountdownRewardResult(
            reward=format_reward,
            format_valid=True,
            numbers_valid=True,
            exact_match=False,
            extracted_answer=answer,
            evaluated_value=value,
            reason="wrong_target",
        )

    return CountdownRewardResult(
        reward=correct_reward,
        format_valid=True,
        numbers_valid=True,
        exact_match=True,
        extracted_answer=answer,
        evaluated_value=value,
        reason="correct",
    )
