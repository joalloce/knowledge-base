# Distributions

The named probability distributions that appear throughout AI — what they model, their parameters, and how they connect to ML.

## Discrete Distributions

### Bernoulli Distribution

A single trial with two outcomes (success/failure).

$$P(X = 1) = p, \quad P(X = 0) = 1-p$$

| Parameter | $p \in [0, 1]$ (probability of success) |
|-----------|------|
| Mean | $p$ |
| Variance | $p(1-p)$ |

**AI connection:** Binary classification output — the model predicts $p$ via sigmoid.

### Binomial Distribution

Number of successes in $n$ independent Bernoulli trials.

$$P(X = k) = \binom{n}{k} p^k (1-p)^{n-k}$$

| Parameters | $n$ (trials), $p$ (success probability) |
|-----------|------|
| Mean | $np$ |
| Variance | $np(1-p)$ |

### Categorical Distribution

A single trial with $K > 2$ outcomes. Generalization of Bernoulli.

$$P(X = k) = p_k, \quad \sum_{k=1}^K p_k = 1$$

**AI connection:** The output of a classification model with $K$ classes. After softmax, the logit vector becomes a categorical distribution over classes (or tokens in a language model).

### Multinomial Distribution

$n$ trials from a categorical distribution. Counts how many times each category appears.

### Poisson Distribution

Counts of rare events in a fixed interval.

$$P(X = k) = \frac{\lambda^k e^{-\lambda}}{k!}$$

| Parameter | $\lambda > 0$ (rate) |
|-----------|------|
| Mean | $\lambda$ |
| Variance | $\lambda$ |

**AI connection:** Used in some count-based NLP models, arrival processes in queuing theory for serving systems.

## Continuous Distributions

### Uniform Distribution

All values equally likely in an interval $[a, b]$.

$$f(x) = \frac{1}{b - a} \quad \text{for } a \leq x \leq b$$

| Mean | $(a+b)/2$ |
|------|------|
| Variance | $(b-a)^2/12$ |

**AI connection:** Random initialization seeds, random sampling baselines, uniform prior in Bayesian settings.

### Normal (Gaussian) Distribution

The most important continuous distribution.

$$f(x) = \frac{1}{\sigma\sqrt{2\pi}} \exp\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)$$

| Parameters | $\mu$ (mean), $\sigma^2$ (variance) |
|-----------|------|
| Notation | $X \sim \mathcal{N}(\mu, \sigma^2)$ |
| Standard normal | $Z \sim \mathcal{N}(0, 1)$ |

**Properties:**
- Sum of independent normals is normal
- Fully characterized by mean and variance
- Maximum entropy distribution for a given mean and variance

**AI connections:**

| Application | How Normal Distribution Is Used |
|-------------|-------------------------------|
| Weight initialization | Xavier: $W \sim \mathcal{N}(0, 1/n)$; He: $W \sim \mathcal{N}(0, 2/n)$ |
| Noise in training | Gaussian noise for regularization, data augmentation |
| VAE latent space | Encoder outputs $\mu, \sigma$; sample $z = \mu + \sigma \cdot \epsilon$ where $\epsilon \sim \mathcal{N}(0,1)$ |
| Diffusion models | Forward process adds Gaussian noise; reverse process denoises |
| Batch normalization | Normalizes activations to approximately $\mathcal{N}(0,1)$ |
| Gaussian processes | Prior over functions defined by mean and covariance |

### Multivariate Normal

$$\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \Sigma)$$

where $\boldsymbol{\mu}$ is the mean vector and $\Sigma$ is the covariance matrix.

**AI connection:** The covariance matrix $\Sigma$ encodes correlations between dimensions. PCA diagonalizes $\Sigma$, finding uncorrelated directions. Gaussian processes use multivariate normals to model distributions over function values.

### Exponential Distribution

Time between events in a Poisson process.

$$f(x) = \lambda e^{-\lambda x} \quad \text{for } x \geq 0$$

| Parameter | $\lambda > 0$ (rate) |
|-----------|------|
| Mean | $1/\lambda$ |
| Memoryless property | $P(X > s + t \mid X > s) = P(X > t)$ |

### Beta Distribution

Distribution over probabilities (values in $[0, 1]$).

$$f(x) = \frac{x^{\alpha-1}(1-x)^{\beta-1}}{B(\alpha, \beta)}$$

| Parameters | $\alpha, \beta > 0$ (shape) |
|-----------|------|
| Mean | $\alpha / (\alpha + \beta)$ |

**AI connection:** Conjugate prior for the Bernoulli/binomial. In Thompson sampling (bandit algorithms), the posterior for click-through rates is Beta-distributed.

### Dirichlet Distribution

Generalization of Beta to $K$ dimensions. Produces vectors that sum to 1 — a distribution over probability distributions.

$$\mathbf{p} \sim \text{Dir}(\alpha_1, \ldots, \alpha_K)$$

**AI connection:** Prior in Latent Dirichlet Allocation (LDA) topic modeling. Prior for categorical distributions in Bayesian models.

## The Softmax Function

Converts a vector of real numbers (logits) into a probability distribution:

$$\text{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^K e^{z_j}}$$

### Properties

| Property | Detail |
|----------|--------|
| Output range | $(0, 1)$ for each component |
| Sum to 1 | $\sum_i \text{softmax}(\mathbf{z})_i = 1$ |
| Monotonic | Higher logit → higher probability |
| Shift invariant | $\text{softmax}(\mathbf{z} + c) = \text{softmax}(\mathbf{z})$ |
| Temperature | $\text{softmax}(\mathbf{z}/T)$ — $T < 1$ sharpens, $T > 1$ flattens |

### Softmax in AI

| Context | Role |
|---------|------|
| Classification output | Final layer converts logits to class probabilities |
| Attention weights | $\text{softmax}(QK^T / \sqrt{d_k})$ normalizes attention scores |
| LLM token prediction | Converts logit vector over vocabulary to token probabilities |
| Reinforcement learning | Policy $\pi(a \mid s) = \text{softmax}(Q(s, \cdot) / T)$ |

### Softmax vs Sigmoid

| Function | Input → Output | Use |
|----------|---------------|-----|
| Sigmoid | Scalar → $(0, 1)$ | Binary classification, gating |
| Softmax | Vector → probability distribution | Multi-class, attention |

For $K = 2$, softmax reduces to sigmoid.

### Numerical Stability

Computing $e^{z_i}$ overflows for large $z_i$. The standard trick:

$$\text{softmax}(\mathbf{z})_i = \frac{e^{z_i - \max(\mathbf{z})}}{\sum_j e^{z_j - \max(\mathbf{z})}}$$

All frameworks (PyTorch, JAX, TensorFlow) implement this automatically.

### Log-Softmax

$$\log \text{softmax}(\mathbf{z})_i = z_i - \log\sum_j e^{z_j}$$

More numerically stable than taking $\log$ of softmax output. Used with `NLLLoss` in PyTorch (or combined as `CrossEntropyLoss`).

## Sampling from Distributions

### Inverse Transform Sampling

For any distribution with CDF $F$:
1. Sample $u \sim \text{Uniform}(0, 1)$
2. Return $F^{-1}(u)$

### Reparameterization Trick

Enables backpropagation through stochastic sampling. Instead of sampling $z \sim \mathcal{N}(\mu, \sigma^2)$ directly:

$$z = \mu + \sigma \cdot \epsilon, \quad \epsilon \sim \mathcal{N}(0, 1)$$

Gradients flow through $\mu$ and $\sigma$ while $\epsilon$ is a fixed random draw.

**AI connection:** Essential for training VAEs — the encoder outputs $\mu$ and $\sigma$, and the reparameterization trick allows gradient-based optimization through the sampling step.

### Gumbel-Softmax (Concrete Distribution)

Enables differentiable sampling from categorical distributions:

$$y_i = \frac{\exp((\log p_i + g_i) / \tau)}{\sum_j \exp((\log p_j + g_j) / \tau)}$$

where $g_i \sim \text{Gumbel}(0, 1)$ and $\tau$ is temperature.

**AI connection:** Used when you need to backpropagate through discrete choices (architecture search, discrete VAEs).

## Distribution Families Relevant to AI

| Distribution | Domain | Parameters | Primary AI Use |
|-------------|--------|-----------|---------------|
| Bernoulli | $\{0, 1\}$ | $p$ | Binary classification |
| Categorical | $\{1, \ldots, K\}$ | $p_1, \ldots, p_K$ | Multi-class, token prediction |
| Normal | $\mathbb{R}$ | $\mu, \sigma^2$ | Initialization, latent spaces, diffusion |
| Multivariate Normal | $\mathbb{R}^d$ | $\boldsymbol{\mu}, \Sigma$ | GPs, PCA, generative models |
| Beta | $[0, 1]$ | $\alpha, \beta$ | Bayesian bandits, priors |
| Dirichlet | Simplex | $\alpha_1, \ldots, \alpha_K$ | Topic models, priors |
| Uniform | $[a, b]$ | $a, b$ | Initialization, baselines |
| Poisson | $\{0, 1, 2, \ldots\}$ | $\lambda$ | Count models |
| Gumbel | $\mathbb{R}$ | $\mu, \beta$ | Discrete relaxation (Gumbel-Softmax) |
