# `grpo-rlvr`

Reinforcement Learning with Verifiable Rewards (RLVR) post-training for LLMs implemented **from scratch in pure PyTorch** (no `trl`, `verl`, or `openrlhf`), focused on **optimization mathematics**: policy gradients, KL divergence estimators ($k_1$ vs. $k_3$), group-relative advantage variance, length/difficulty bias (`GRPO` vs. `Dr. GRPO`), and policy entropy collapse.

## Overview

- **Model:** `Qwen/Qwen2.5-1.5B` (Base) with LoRA in `bf16` (reference policy evaluated without a second VRAM copy via `model.disable_adapter()`).
- **Task:** Countdown arithmetic reasoning (3–4 operands) with a deterministic `fractions.Fraction` AST verifier and format/correctness verifiable rewards.
- **Baselines & Methods:** `Base`, `SFT`, `DPO`, `GRPO`, and `Dr. GRPO` evaluated on a single fixed validation split (`pass@1`, `pass@8`, format accuracy, response length).
- **Mathematical Ablations:**
  - KL estimators: $k_1$ (score-function / `stop_grad`) vs. Schulman's unbiased non-negative $k_3$;
  - KL coefficient $\beta \in \{0.0, 0.01, 0.04, 0.2\}$ vs. policy entropy collapse;
  - Group size $G \in \{4, 8, 16\}$ at fixed rollout budget vs. zero-std group fraction and convergence.

## Documentation

- Mathematical derivations and implementation notes: [docs/math_notes.md](docs/math_notes.md)

*(Work in progress — experimental results, plots, and failure mode analysis will be added after the RTX 3090 runs.)*
