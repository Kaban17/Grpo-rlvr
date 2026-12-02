# Mathematical Notes for `grpo-rlvr`

A concise, rigorous reference for all objectives, gradients, and implementation details in `src/grpo_rlvr/algorithms/math_ops.py`.

---

## 1. GRPO and Dr. GRPO

For a prompt $q \sim \mathcal{D}$, we sample a group of $G$ completions $\{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)$ and compute verifiable scalar rewards $R_i = R(q, o_i)$.

### 1.1. Advantage Estimation
- **Standard GRPO** (*Shao et al., 2024*, [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)):
  $$\hat{A}_i = \frac{R_i - \mu_G}{\sigma_G + \varepsilon_{\text{std}}}, \quad \mu_G = \frac{1}{G}\sum_{j=1}^G R_j, \quad \sigma_G = \sqrt{\frac{1}{G}\sum_{j=1}^G (R_j - \mu_G)^2}$$
  *(Implemented with `std(unbiased=False)`.)*
- **Dr. GRPO** (*Liu et al., COLM 2025*, [arXiv:2503.20783](https://arxiv.org/html/2503.20783v1)):
  $$\tilde{A}_i = R_i - \mu_G$$
  Connection to REINFORCE Leave-One-Out (RLOO):
  $$\hat{A}_i^{\text{RLOO}} = R_i - \frac{1}{G-1}\sum_{j \ne i} R_j = \frac{G}{G-1}(R_i - \mu_G) = \frac{G}{G-1}\tilde{A}_i$$
  Hence $\tilde{A}_i$ is an unbiased advantage estimator up to the constant factor $\frac{G-1}{G}$.

### 1.2. Two Optimization Biases in Standard GRPO
1. **Response-level length bias (from $\frac{1}{|o_i|}$):**
   - For correct responses ($\hat{A}_i > 0$), per-token gradient scales as $+\frac{\hat{A}_i}{|o_i|}$, favoring shorter correct completions.
   - For incorrect responses ($\hat{A}_i < 0$), per-token penalty scales as $-\frac{|\hat{A}_i|}{|o_i|}$, penalizing **longer** wrong answers **less** per token — implicitly encouraging longer incorrect outputs.
   - **Dr. GRPO fix:** replace $\frac{1}{|o_i|}$ with a fixed constant $C = L_{\max}$ (`max_new_tokens`).
2. **Question-level difficulty bias (from dividing by $\sigma_G$):**
   - For binary rewards $R \in \{0, 1\}$ with success probability $p$, $\sigma_G \approx \sqrt{p(1-p)}$.
   - Very easy ($p \to 1$) and very hard ($p \to 0$) prompts have small $\sigma_G$, so dividing by $\sigma_G$ upweights extreme-difficulty prompts relative to medium-difficulty prompts ($p \approx 0.5$).
   - **Dr. GRPO fix:** remove the division by $\sigma_G$.

### 1.3. Clipped Surrogate Objective
Let $\rho_{i,t}(\theta) = \exp\big(\log \pi_\theta(o_{i,t} \mid q, o_{i,<t}) - \log \pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})\big)$:
$$L_{i,t}^{\text{CLIP}}(\theta) = \min\Big(\rho_{i,t} A_i,\ \mathrm{clip}(\rho_{i,t}, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}) A_i\Big)$$
Standard GRPO uses $\epsilon_{\text{low}} = \epsilon_{\text{high}} = 0.2$ (decoupled bounds also support DAPO's `Clip-Higher`).

The minimized loss is:
$$\mathcal{L}(\theta) = -\frac{1}{G}\sum_{i=1}^G \frac{1}{Z_i}\sum_{t=1}^{|o_i|} \Big( L_{i,t}^{\text{CLIP}}(\theta) - \mathcal{L}_{i,t}^{\text{KL}}(\theta) \Big)$$
where $Z_i = \max(|o_i|, 1)$ for standard GRPO and $Z_i = C$ (`max_new_tokens`) for Dr. GRPO.

---

## 2. KL Divergence Estimators and the Autograd Trap for $k_1$

We regularize the reverse KL divergence:
$$\mathbb{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}}) = \mathbb{E}_{o \sim \pi_\theta}\left[\log \frac{\pi_\theta(o)}{\pi_{\text{ref}}(o)}\right]$$
Define $\log r = \log \pi_{\text{ref}}(o_t) - \log \pi_\theta(o_t) = \log \frac{\pi_{\text{ref}}(o_t)}{\pi_\theta(o_t)}$.

### 2.1. Why Naive Autograd on $k_1$ Fails
If we differentiate $k_1 = -\log r = \log \pi_\theta(o_t) - \log \pi_{\text{ref}}(o_t)$ directly through autograd:
$$\mathbb{E}_{o_t \sim \pi_\theta}\big[\nabla_\theta k_1(o_t)\big] = \mathbb{E}_{o_t \sim \pi_\theta}\big[\nabla_\theta \log \pi_\theta(o_t)\big] = \sum_x \pi_\theta(x)\frac{\nabla_\theta \pi_\theta(x)}{\pi_\theta(x)} = \nabla_\theta \sum_x \pi_\theta(x) = \mathbf{0}$$
The true gradient of $\mathbb{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})$ is:
$$\nabla_\theta \mathbb{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}}) = \sum_x \nabla_\theta \pi_\theta(x)\log\frac{\pi_\theta(x)}{\pi_{\text{ref}}(x)} + \underbrace{\sum_x \pi_\theta(x)\nabla_\theta\log\pi_\theta(x)}_{=0} = \mathbb{E}_{x \sim \pi_\theta}\left[\left(\log\frac{\pi_\theta(x)}{\pi_{\text{ref}}(x)}\right)\nabla_\theta \log \pi_\theta(x)\right]$$
Therefore, the **correct score-function (`stop_grad`) loss for $k_1$** is:
$$\mathcal{L}_{i,t}^{\text{KL},(k_1)}(\theta) = \beta \cdot \operatorname{sg}\big(\log \pi_\theta - \log \pi_{\text{ref}}\big) \cdot \rho_{i,t}(\theta)$$
- At $\mu = 1$ ($\pi_\theta = \pi_{\theta_{\text{old}}}$), $\nabla_\theta \rho_{i,t} = \nabla_\theta \log \pi_\theta$, yielding the exact unbiased score-function gradient of $\beta \mathbb{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})$.
- At $\mu > 1$, $\rho_{i,t}$ provides the importance-weighted gradient for samples from $\pi_{\theta_{\text{old}}}$.
- For logging, we record $\operatorname{mean}(\log \pi_\theta - \log \pi_{\text{ref}})$ (unbiased, high-variance, and can be negative).

### 2.2. Schulman's $k_3$ Estimator (*Schulman, 2020*)
$$k_3 = (r - 1) - \log r = (\exp(\log r) - 1) - \log r$$
- **Properties:** $k_3 \ge 0$ for all $r > 0$ (since $e^x \ge 1 + x$), equals $0$ iff $r = 1$, and is unbiased because $\mathbb{E}_{x \sim \pi_\theta}[r - 1] = \sum_x \pi_{\text{ref}}(x) - 1 = 0$.
- **Direct autograd gradient:**
  $$\nabla_\theta k_3 = \left(1 - \frac{\pi_{\text{ref}}}{\pi_\theta}\right)\nabla_\theta \log \pi_\theta$$
  whose expectation under $\pi_\theta$ equals $\nabla_\theta \mathbb{D}_{\mathrm{KL}}(\pi_{\text{ref}} \| \pi_\theta)$ and matches $\nabla_\theta \mathbb{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})$ to second order near $\pi_\theta \approx \pi_{\text{ref}}$. This is the estimator used directly in the DeepSeekMath / GRPO loss.
- **Numerical stability:** `logr` is clamped to `[-20.0, 20.0]` before `expm1`.

---

## 3. Policy Token Entropy

$$H_t(\pi_\theta) = -\sum_{v \in \mathcal{V}} p_t(v) \log p_t(v), \quad p_t = \mathrm{softmax}(z_t)$$
Computed in `float32` strictly under `torch.no_grad()`, sliced to completion tokens only, and chunked along the sequence dimension to avoid OOM on large vocabularies (`151,936` for Qwen2.5).

---

## 4. Unbiased `pass@k` Estimator (*Chen et al., 2021*)

Given $n$ independent samples per problem with $c$ correct solutions:
$$\widehat{\mathrm{pass@}k} = 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}}$$
(returning $1.0$ whenever $n - c < k$).

---

## 5. DPO (*Rafailov et al., 2023*)

For a preference pair $(q, o^+, o^-)$, sequence log-probabilities are **summed** over completion tokens:
$$\log \pi(o \mid q) = \sum_{t=1}^{|o|} \log \pi(o_t \mid q, o_{<t})$$
$$\mathcal{L}_{\text{DPO}}(\theta) = -\log \sigma\Big(\beta_{\text{DPO}}\big[(\log \pi_\theta(o^+ \mid q) - \log \pi_{\text{ref}}(o^+ \mid q)) - (\log \pi_\theta(o^- \mid q) - \log \pi_{\text{ref}}(o^- \mid q))\big]\Big)$$
