# Information Theory

The mathematics of information, uncertainty, and compression — the foundations of loss functions, model evaluation, and distribution matching in AI.

## Entropy

### Shannon Entropy

The expected amount of "surprise" or "information" in a random variable:

$$H(X) = -\sum_{x} P(x) \log P(x)$$

(Convention: $0 \log 0 = 0$. Base-2 log gives bits; natural log gives nats.)

### Interpretation

| Entropy Value | Meaning |
|--------------|---------|
| $H = 0$ | No uncertainty; outcome is deterministic |
| $H = \log K$ | Maximum uncertainty; uniform distribution over $K$ outcomes |
| Higher $H$ | More unpredictable; harder to compress |
| Lower $H$ | More predictable; easier to compress |

### Examples

| Distribution | Entropy |
|-------------|---------|
| Fair coin ($p = 0.5$) | $H = 1$ bit |
| Biased coin ($p = 0.9$) | $H \approx 0.47$ bits |
| Uniform over 256 outcomes | $H = 8$ bits (1 byte) |
| Deterministic ($p = 1$) | $H = 0$ bits |

### Entropy in AI

| Application | Connection |
|-------------|-----------|
| Language model quality | A better model assigns lower entropy to text (more "certain" about the next token) |
| Exploration in RL | Entropy bonus encourages diverse actions |
| Decision trees | Split on the feature that reduces entropy most (information gain) |
| Data compression | Entropy sets the theoretical minimum bits per symbol |
| Maximum entropy models | Choose the distribution with highest entropy subject to constraints |

### Differential Entropy (Continuous)

For continuous distributions:

$$h(X) = -\int f(x) \log f(x) dx$$

Can be negative (unlike discrete entropy). The normal distribution has the maximum differential entropy for a given variance: $h(X) = \frac{1}{2}\log(2\pi e \sigma^2)$.

## Cross-Entropy

The expected number of bits needed to encode samples from distribution $P$ using a code optimized for distribution $Q$:

$$H(P, Q) = -\sum_{x} P(x) \log Q(x)$$

### Relationship to Entropy

$$H(P, Q) = H(P) + D_{KL}(P \| Q)$$

Cross-entropy = entropy + KL divergence. Since $D_{KL} \geq 0$, cross-entropy is always $\geq$ entropy, with equality when $Q = P$.

### Cross-Entropy as Loss Function

The standard loss function for classification and language modeling:

**Binary cross-entropy:**
$$\mathcal{L} = -[y \log \hat{y} + (1-y) \log(1-\hat{y})]$$

**Categorical cross-entropy:**
$$\mathcal{L} = -\sum_{k=1}^{K} y_k \log \hat{y}_k$$

where $y$ is the one-hot true label and $\hat{y}$ is the model's predicted probability.

### Why Cross-Entropy Works

| Property | Explanation |
|----------|-------------|
| Minimized when $Q = P$ | Optimal model matches the true distribution |
| Penalizes confident wrong predictions heavily | $\log(0.01) \approx -4.6$ vs $\log(0.5) \approx -0.7$ |
| Gradient is simple | For softmax output: $\nabla = \hat{y} - y$ |
| Equivalent to negative log-likelihood | Minimizing cross-entropy = maximizing likelihood |
| Information-theoretic grounding | Measures how many extra bits the model "wastes" |

### Cross-Entropy in Language Models

For a sequence of tokens:

$$\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} \log P_\text{model}(x_i \mid x_1, \ldots, x_{i-1})$$

This is the average cross-entropy per token. Perplexity = $e^{\mathcal{L}}$ (see evaluation-metrics.md).

## KL Divergence

Measures how one distribution $Q$ diverges from a reference distribution $P$:

$$D_{KL}(P \| Q) = \sum_{x} P(x) \log \frac{P(x)}{Q(x)} = E_P\left[\log \frac{P(x)}{Q(x)}\right]$$

### Properties

| Property | Detail |
|----------|--------|
| Non-negative | $D_{KL}(P \| Q) \geq 0$ (Gibbs' inequality) |
| Zero iff $P = Q$ | Perfect match |
| **Asymmetric** | $D_{KL}(P \| Q) \neq D_{KL}(Q \| P)$ in general |
| Not a true distance | Fails triangle inequality and symmetry |

### Forward vs Reverse KL

| KL Direction | Formula | Behavior | Use |
|-------------|---------|----------|-----|
| Forward: $D_{KL}(P \| Q)$ | $E_P[\log P/Q]$ | $Q$ covers all modes of $P$ (mean-seeking) | Variational inference (ELBO) |
| Reverse: $D_{KL}(Q \| P)$ | $E_Q[\log Q/P]$ | $Q$ concentrates on one mode (mode-seeking) | RL policy optimization |

### KL Divergence in AI

| Application | How KL Is Used |
|-------------|---------------|
| **VAE training** | ELBO = reconstruction loss - $D_{KL}(q(z\|x) \| p(z))$; KL term regularizes the latent space toward the prior |
| **RLHF / PPO** | $D_{KL}(\pi_\theta \| \pi_\text{ref})$ — penalizes the fine-tuned policy from straying too far from the reference |
| **Knowledge distillation** | $D_{KL}(P_\text{teacher} \| P_\text{student})$ — student matches teacher's soft predictions |
| **DPO** | Implicitly minimizes KL divergence between the policy and the optimal RLHF policy |
| **Information bottleneck** | Trade off between compression (minimize $I(X; Z)$) and prediction (maximize $I(Z; Y)$) |

## Mutual Information

The information shared between two random variables:

$$I(X; Y) = D_{KL}(P(X, Y) \| P(X)P(Y)) = H(X) - H(X \mid Y) = H(Y) - H(Y \mid X)$$

| Value | Meaning |
|-------|---------|
| $I = 0$ | $X$ and $Y$ are independent |
| $I > 0$ | Knowing $Y$ reduces uncertainty about $X$ |
| $I = H(X)$ | $Y$ completely determines $X$ |

**AI connections:**
- **Feature selection:** Choose features with highest mutual information with the target
- **Information bottleneck:** Learn representations that maximize $I(Z; Y)$ while minimizing $I(X; Z)$
- **Contrastive learning:** InfoNCE loss lower-bounds mutual information

## Jensen-Shannon Divergence

A symmetric, bounded variant of KL divergence:

$$D_{JS}(P \| Q) = \frac{1}{2}D_{KL}(P \| M) + \frac{1}{2}D_{KL}(Q \| M), \quad M = \frac{P + Q}{2}$$

| Property | Detail |
|----------|--------|
| Symmetric | $D_{JS}(P \| Q) = D_{JS}(Q \| P)$ |
| Bounded | $0 \leq D_{JS} \leq \log 2$ (with base-2 log) |
| A true metric | $\sqrt{D_{JS}}$ satisfies triangle inequality |

**AI connection:** The original GAN training objective is related to minimizing JS divergence between the real data distribution and the generator's distribution.

## Wasserstein Distance (Earth Mover's Distance)

The minimum "work" to transform distribution $P$ into $Q$:

$$W_1(P, Q) = \inf_{\gamma \in \Pi(P, Q)} E_{(x, y) \sim \gamma}[\|x - y\|]$$

where $\Pi(P, Q)$ is the set of all joint distributions with marginals $P$ and $Q$.

### Why Wasserstein Over KL/JS for GANs

| Issue | KL/JS | Wasserstein |
|-------|-------|-------------|
| Non-overlapping distributions | Undefined / maxed out | Still provides gradients |
| Training signal | Vanishes when distributions don't overlap | Smooth, meaningful gradients |
| Mode collapse | Common | Reduced |

**AI connection:** Wasserstein GAN (WGAN) uses the Wasserstein distance, providing more stable training than the original JS-based GAN objective.

## Information-Theoretic View of Learning

| Concept | Information Theory Perspective |
|---------|------------------------------|
| Training | Minimize cross-entropy between data distribution and model |
| Overfitting | Model memorizes noise (captures more information than generalizable signal) |
| Regularization | Limits the information capacity of the model |
| Compression | Good representations compress input while preserving task-relevant information |
| Generalization | The model captures the low-entropy structure of the data, not the high-entropy noise |
