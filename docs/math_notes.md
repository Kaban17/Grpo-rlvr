# Математические заметки `grpo-rlvr`

Краткая, но строгая шпаргалка по всем формулам, градиентам и инженерным нюансам, реализованным в `src/grpo_rlvr/algorithms/math_ops.py`.

---

## 1. GRPO и Dr. GRPO

Для промпта $q$ сэмплируем группу из $G$ ответов $\{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)$, получаем скалярные проверяемые награды $R_i = R(q, o_i)$.

### 1.1. Оценка advantage
- **Стандартный GRPO** (*Shao et al., 2024*, [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)):
  $$\hat{A}_i = \frac{R_i - \mu_G}{\sigma_G + \varepsilon_{\text{std}}}, \quad \mu_G = \frac{1}{G}\sum_{j=1}^G R_j, \quad \sigma_G = \sqrt{\frac{1}{G}\sum_{j=1}^G (R_j - \mu_G)^2}$$
  *(В PyTorch используется `std(unbiased=False)`.)*
- **Dr. GRPO** (*Liu et al., 2025*, [arXiv:2503.20783](https://arxiv.org/html/2503.20783v1)):
  $$\tilde{A}_i = R_i - \mu_G$$
  Связь с REINFORCE Leave-One-Out (RLOO):
  $$\hat{A}_i^{\text{RLOO}} = R_i - \frac{1}{G-1}\sum_{j \ne i} R_j = \frac{G}{G-1}(R_i - \mu_G) = \frac{G}{G-1}\tilde{A}_i$$
  То есть $\tilde{A}_i$ — несмещённый оценщик advantage с точностью до константы $\frac{G-1}{G}$.

### 1.2. Почему в стандартном GRPO возникают два смещения
1. **Response-level length bias (из-за $\frac{1}{|o_i|}$):**
   - Для правильного ответа ($\hat{A}_i > 0$) градиент на токен пропорционален $+\frac{\hat{A}_i}{|o_i|}$: более **короткие** правильные ответы получают больший вес на токен.
   - Для неправильного ответа ($\hat{A}_i < 0$) градиент на токен пропорционален $-\frac{|\hat{A}_i|}{|o_i|}$: более **длинные** неправильные ответы штрафуются **слабее** на каждый токен $\implies$ политика неявно поощряется удлинять неверные ответы.
   - **Фикс Dr. GRPO:** заменить $\frac{1}{|o_i|}$ на константу $C = L_{\max}$ (`max_new_tokens`).
2. **Question-level difficulty bias (из-за деления на $\sigma_G$):**
   - Для бинарного reward $R \in \{0, 1\}$ с вероятностью успеха $p$: $\sigma_G \approx \sqrt{p(1-p)}$.
   - Когда задача почти всегда решается ($p \to 1$) или почти никогда ($p \to 0$), $\sigma_G$ мало, и деление на $\sigma_G$ **раздувает** вес таких задач относительно задач средней сложности ($p \approx 0.5$).
   - **Фикс Dr. GRPO:** убрать деление на $\sigma_G$.

### 1.3. Суррогатная цель с клиппингом
Пусть $\rho_{i,t}(\theta) = \exp(\log \pi_\theta(o_{i,t} \mid q, o_{i,<t}) - \log \pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t}))$:
$$L_{i,t}^{\text{CLIP}}(\theta) = \min\Big(\rho_{i,t} A_i,\ \mathrm{clip}(\rho_{i,t}, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}) A_i\Big)$$
В стандартном GRPO $\epsilon_{\text{low}} = \epsilon_{\text{high}} = 0.2$ (поддержка раздельных $\epsilon_{\text{low}}, \epsilon_{\text{high}}$ позволяет при желании включить `Clip-Higher` из DAPO).

Итоговый loss для минимизации:
$$\mathcal{L}(\theta) = -\frac{1}{G}\sum_{i=1}^G \frac{1}{Z_i}\sum_{t=1}^{|o_i|} \Big( L_{i,t}^{\text{CLIP}}(\theta) - \mathcal{L}_{i,t}^{\text{KL}}(\theta) \Big)$$
где $Z_i = \max(|o_i|, 1)$ для GRPO и $Z_i = C$ (`max_new_tokens`) для Dr. GRPO.

---

## 2. Оценщики KL-дивергенции и ловушка autograd для $k_1$

Нам нужно регуляризовать обратную KL-дивергенцию:
$$\mathbb{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}}) = \mathbb{E}_{o \sim \pi_\theta}\left[\log \frac{\pi_\theta(o)}{\pi_{\text{ref}}(o)}\right]$$
Введём $\log r = \log \pi_{\text{ref}}(o_t) - \log \pi_\theta(o_t) = \log \frac{\pi_{\text{ref}}(o_t)}{\pi_\theta(o_t)}$.

### 2.1. Почему наивный autograd по $k_1$ сломан
Если записать $k_1 = -\log r = \log \pi_\theta(o_t) - \log \pi_{\text{ref}}(o_t)$ и продифференцировать напрямую:
$$\mathbb{E}_{o_t \sim \pi_\theta}\big[\nabla_\theta k_1(o_t)\big] = \mathbb{E}_{o_t \sim \pi_\theta}\big[\nabla_\theta \log \pi_\theta(o_t)\big] = \sum_x \pi_\theta(x)\frac{\nabla_\theta \pi_\theta(x)}{\pi_\theta(x)} = \nabla_\theta \sum_x \pi_\theta(x) = \nabla_\theta 1 = \mathbf{0}$$
Настоящий градиент $\mathbb{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})$ равен:
$$\nabla_\theta \mathbb{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}}) = \nabla_\theta \sum_x \pi_\theta(x)\log\frac{\pi_\theta(x)}{\pi_{\text{ref}}(x)} = \sum_x \nabla_\theta \pi_\theta(x)\log\frac{\pi_\theta(x)}{\pi_{\text{ref}}(x)} + \underbrace{\sum_x \pi_\theta(x)\nabla_\theta\log\pi_\theta(x)}_{=0}$$
$$= \mathbb{E}_{x \sim \pi_\theta}\left[\left(\log\frac{\pi_\theta(x)}{\pi_{\text{ref}}(x)}\right)\nabla_\theta \log \pi_\theta(x)\right]$$
Поэтому **корректный score-function loss для $k_1$**:
$$\mathcal{L}_{i,t}^{\text{KL},(k_1)}(\theta) = \beta \cdot \operatorname{sg}\big(\log \pi_\theta - \log \pi_{\text{ref}}\big) \cdot \rho_{i,t}(\theta)$$
- При $\mu = 1$ ($\pi_\theta = \pi_{\theta_{\text{old}}}$): $\nabla_\theta \rho_{i,t} = \nabla_\theta \log \pi_\theta$, градиент в точности равен несмещённой оценке $\beta \nabla_\theta \mathbb{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})$.
- При $\mu > 1$: множитель $\rho_{i,t}$ даёт importance-weighted оценку для сэмплов из $\pi_{\theta_{\text{old}}}$.
- При этом для логирования значения KL пишем $\operatorname{mean}(\log \pi_\theta - \log \pi_{\text{ref}})$ (может принимать отрицательные значения и имеет высокую дисперсию).

### 2.2. Оценщик $k_3$ Шулмана (*Schulman, 2020*)
$$k_3 = (r - 1) - \log r = (\exp(\log r) - 1) - \log r$$
- **Свойства:** $k_3 \ge 0$ для всех $r > 0$ (по неравенству $e^x \ge 1 + x$), равенство 0 при $r = 1$; несмещён: $\mathbb{E}_{x \sim \pi_\theta}[r - 1] = \sum_x \pi_{\text{ref}}(x) - 1 = 0$, поэтому $\mathbb{E}_{x \sim \pi_\theta}[k_3] = \mathbb{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})$.
- **Градиент прямого autograd:**
  $$\nabla_\theta k_3 = \left(1 - \frac{\pi_{\text{ref}}}{\pi_\theta}\right)\nabla_\theta \log \pi_\theta$$
  Его матожидание при $x \sim \pi_\theta$ совпадает с $\nabla_\theta \mathbb{D}_{\mathrm{KL}}(\pi_{\text{ref}} \| \pi_\theta)$ и при малом сдвиге $\pi_\theta \approx \pi_{\text{ref}}$ совпадает во втором порядке с $\nabla_\theta \mathbb{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})$ (общая кривизна Фишера для всех $f$-дивергенций). Именно так $k_3$ используется в DeepSeekMath / GRPO.
- **Численная стабильность:** перед `exp` клиппим `logr = torch.clamp(ref_logp - logp, min=-20.0, max=20.0)`.

---

## 3. Токенная энтропия политики

$$H_t(\pi_\theta) = -\sum_{v \in \mathcal{V}} p_t(v) \log p_t(v), \quad p_t = \mathrm{softmax}(z_t)$$
где $z_t \in \mathbb{R}^{|\mathcal{V}|}$ — логиты на шаге $t$ (считаются в `float32` под `torch.no_grad()` только по completion-токенам и микробатчами, чтобы избежать OOM на словаре `151,936`).

---

## 4. Несмещённый оценщик `pass@k` (*Chen et al., 2021*)

Если для задачи сгенерировано $n$ независимых ответов и $c$ из них верны:
$$\widehat{\mathrm{pass@}k} = 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}}$$
(при $n - c < k$ значение равно $1.0$).

---

## 5. DPO (*Rafailov et al., 2023*)

Для пары $(q, o^+, o^-)$ считаем **суммы** лог-вероятностей по токенам ответа:
$$\log \pi(o \mid q) = \sum_{t=1}^{|o|} \log \pi(o_t \mid q, o_{<t})$$
$$\mathcal{L}_{\text{DPO}}(\theta) = -\log \sigma\Big(\beta_{\text{DPO}}\big[(\log \pi_\theta(o^+ \mid q) - \log \pi_{\text{ref}}(o^+ \mid q)) - (\log \pi_\theta(o^- \mid q) - \log \pi_{\text{ref}}(o^- \mid q))\big]\Big)$$
