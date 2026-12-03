"""Constructive Countdown task generator, prompt formatter, and SFT trace builder."""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

OPS = ("+", "-", "*", "/")


@dataclass(frozen=True)
class CountdownExample:
    """A single verifiable Countdown puzzle with a guaranteed solution."""

    id: str
    numbers: list[int]
    target: int
    solution_expr: str
    solution_steps: list[str]

    def signature(self) -> tuple[tuple[int, ...], int]:
        return (tuple(sorted(self.numbers)), self.target)


def _apply_op(a: Fraction, b: Fraction, op: str) -> Fraction | None:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        if b == 0:
            return None
        return a / b
    return None


def _construct_single_puzzle(
    rng: random.Random,
    num_operands: int,
    num_min: int = 1,
    num_max: int = 99,
    target_min: int = 10,
    target_max: int = 200,
) -> tuple[list[int], int, str, list[str]] | None:
    """Construct a puzzle bottom-up by combining random numbers into a valid tree."""
    nums = [rng.randint(num_min, num_max) for _ in range(num_operands)]
    pool: list[tuple[Fraction, str]] = [(Fraction(n, 1), str(n)) for n in nums]
    steps: list[str] = []

    while len(pool) > 1:
        i, j = rng.sample(range(len(pool)), 2)
        if i > j:
            i, j = j, i
        val_a, expr_a = pool.pop(j)
        val_b, expr_b = pool.pop(i)
        if rng.random() < 0.5:
            val_a, expr_a, val_b, expr_b = val_b, expr_b, val_a, expr_a

        op = rng.choice(OPS)
        # Prefer exact integer divisions so generated puzzles stay natural.
        if op == "/" and (val_b == 0 or (val_a / val_b).denominator != 1):
            op = rng.choice(("+", "-", "*"))

        res = _apply_op(val_a, val_b, op)
        if res is None:
            return None

        # Avoid negative intermediate explosions or huge numbers.
        if res < 0 or abs(res.numerator) > 2000 or res.denominator > 12:
            return None

        new_expr = f"({expr_a} {op} {expr_b})"
        res_str = str(res.numerator) if res.denominator == 1 else f"{res.numerator}/{res.denominator}"
        steps.append(f"{expr_a} {op} {expr_b} = {res_str}")
        pool.append((res, new_expr))

    final_val, final_expr = pool[0]
    if final_val.denominator != 1:
        return None
    target = final_val.numerator
    if not (target_min <= target <= target_max):
        return None
    # Strip outer redundant parentheses.
    if final_expr.startswith("(") and final_expr.endswith(")"):
        final_expr = final_expr[1:-1]

    # Shuffle presented numbers so order doesn't leak the solution tree.
    shuffled = list(nums)
    rng.shuffle(shuffled)
    return shuffled, target, final_expr, steps


def generate_countdown_splits(
    *,
    num_train: int = 4000,
    num_val: int = 256,
    num_val_fast: int = 64,
    seed: int = 42,
    operand_counts: Sequence[int] = (3, 4),
) -> tuple[list[CountdownExample], list[CountdownExample], list[CountdownExample]]:
    """Generate deterministic, non-overlapping train/val/val_fast Countdown splits."""
    rng = random.Random(seed)
    seen: set[tuple[tuple[int, ...], int]] = set()
    total_needed = num_train + num_val
    all_examples: list[CountdownExample] = []

    while len(all_examples) < total_needed:
        n_ops = operand_counts[len(all_examples) % len(operand_counts)]
        built = _construct_single_puzzle(rng, num_operands=n_ops)
        if built is None:
            continue
        nums, target, expr, steps = built
        sig = (tuple(sorted(nums)), target)
        if sig in seen:
            continue
        seen.add(sig)
        all_examples.append(
            CountdownExample(
                id=f"cd_{len(all_examples):05d}",
                numbers=nums,
                target=target,
                solution_expr=expr,
                solution_steps=steps,
            )
        )

    rng.shuffle(all_examples)
    val_examples = all_examples[:num_val]
    train_examples = all_examples[num_val : num_val + num_train]
    val_fast_examples = val_examples[:num_val_fast]
    return train_examples, val_examples, val_fast_examples


_ONE_SHOT_PREFIX = (
    "Solve the Countdown arithmetic puzzle. Using each given number exactly once "
    "with operations +, -, *, / and parentheses, form an expression that equals the target.\n"
    "Show your step-by-step work inside <reasoning>...</reasoning> and put ONLY the final "
    "arithmetic expression inside <answer>...</answer>.\n\n"
    "User: Numbers: [8, 3, 5], Target: 19\n"
    "Assistant:\n"
    "<reasoning>\n"
    "We need to reach 19 using 8, 3, and 5.\n"
    "Try 8 * 3 = 24, then 24 - 5 = 19. That uses 8, 3, 5 once each and equals 19.\n"
    "</reasoning>\n"
    "<answer>(8 * 3) - 5</answer>\n\n"
)


def build_prompt(
    numbers: Sequence[int],
    target: int,
    *,
    one_shot: bool = True,
    prefill_reasoning: bool = True,
) -> str:
    """Build a Base-friendly Countdown prompt with optional 1-shot example and prefill."""
    prefix = _ONE_SHOT_PREFIX if one_shot else (
        "Solve the Countdown arithmetic puzzle using each number exactly once with +, -, *, /.\n"
        "Respond with <reasoning>...</reasoning> followed by <answer>...</answer>.\n\n"
    )
    prompt = f"{prefix}User: Numbers: {list(numbers)}, Target: {target}\nAssistant:\n"
    if prefill_reasoning:
        prompt += "<reasoning>\n"
    return prompt


def build_sft_completion(
    example: CountdownExample,
    *,
    prefilled_reasoning: bool = True,
) -> str:
    """Construct a clean structured completion matching the verifiable format."""
    steps_text = "\n".join(f"Step {i + 1}: {s}" for i, s in enumerate(example.solution_steps))
    body = (
        f"We need to reach {example.target} using {example.numbers}.\n"
        f"{steps_text}\n"
        f"</reasoning>\n"
        f"<answer>{example.solution_expr}</answer>"
    )
    if prefilled_reasoning:
        return body
    return "<reasoning>\n" + body


def save_jsonl(examples: Iterable[CountdownExample], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(asdict(ex), ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path) -> list[CountdownExample]:
    examples: list[CountdownExample] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            examples.append(CountdownExample(**json.loads(line)))
    return examples
