# `grpo-rlvr`

RL post-training LLM (RLVR — Reinforcement Learning with Verifiable Rewards) на чистом PyTorch (без `trl`, `verl`, `openrlhf`) с фокусом на математику оптимизации: `Base` vs `SFT` vs `DPO` vs `GRPO` vs `Dr. GRPO`, KL-оценщики ($k_1$ vs $k_3$), динамика $\beta$, размера группы $G$ и коллапс энтропии политики.

- План проекта и матрица экспериментов: [PLAN.md](PLAN.md)
- Математические выводы и формулы: [docs/math_notes.md](docs/math_notes.md)

*(В процессе реализации — результаты экспериментов на RTX 3090 и графики будут добавлены после прогона.)*
