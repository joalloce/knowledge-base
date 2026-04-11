# Statistical Estimation

How to learn parameters from data — the mathematical framework underlying model training.

## Maximum Likelihood Estimation (MLE)

Find the parameters $\theta$ that make the observed data most probable:

$$\hat{\theta}_{MLE} = \arg\max_\theta P(D \mid \theta) = \arg\max_\theta \prod_{i=1}^n P(x_i \mid \theta)$$

In practice, maximize the **log-likelihood** (turns products into sums):

$$\hat{\theta}_{MLE} = \arg\max_\theta \sum_{i=1}^n \log P(x_i \mid \theta)$$

### MLE Examples

| Model | Log-Likelihood | MLE Solution |
|-------|---------------|-------------|
| Coin (Bernoulli) | $k\log p + (n-k)\log(1-p)$ | $\hat{p} = k/n$ (sample proportion) |
| Normal (known $\sigma$) | $-\frac{n}{2}\log\sigma^2 - \frac{1}{2\sigma^2}\sum(x_i-\mu)^2$ | $\hat{\mu} = \bar{x}$ (sample mean) |
| Linear regression | $-\frac{1}{2\sigma^2}\sum(y_i - \mathbf{w}^T\mathbf{x}_i)^2$ | $\hat{\mathbf{w}} = (X^TX)^{-1}X^T\mathbf{y}$ (least squares) |

### MLE = Minimizing Cross-Entropy

Maximizing log-likelihood over the data is equivalent to minimizing cross-entropy between the empirical distribution and the model:

$$\max_\theta \frac{1}{n}\sum \log P_\theta(x_i) \iff \min_\theta H(\hat{P}_\text{data}, P_\theta)$$

**This is why neural networks use cross-entropy loss** — they're doing MLE.

### Properties of MLE

| Property | Description |
|----------|-------------|
| Consistent | Converges to true parameter as $n \to \infty$ |
| Asymptotically efficient | Achieves lowest possible variance asymptotically |
| Asymptotically normal | $\hat{\theta} \approx \mathcal{N}(\theta_0, I(\theta_0)^{-1}/n)$ |
| Can overfit | With complex models, MLE fits noise in small datasets |
| Invariant | If $\hat{\theta}$ is MLE of $\theta$, then $g(\hat{\theta})$ is MLE of $g(\theta)$ |

## Maximum A Posteriori (MAP) Estimation

Incorporates a prior belief about parameters:

$$\hat{\theta}_{MAP} = \arg\max_\theta P(\theta \mid D) = \arg\max_\theta [P(D \mid \theta) \cdot P(\theta)]$$

Or equivalently:

$$\hat{\theta}_{MAP} = \arg\max_\theta [\log P(D \mid \theta) + \log P(\theta)]$$

### MAP = MLE + Regularization

| Prior | Regularization | Effect |
|-------|---------------|--------|
| Gaussian prior: $\theta \sim \mathcal{N}(0, \sigma^2)$ | L2 regularization: $+\lambda\|\theta\|_2^2$ | Shrinks parameters toward zero |
| Laplace prior: $\theta \sim \text{Laplace}(0, b)$ | L1 regularization: $+\lambda\|\theta\|_1$ | Encourages sparsity |
| Uniform prior (improper) | No regularization | MAP reduces to MLE |

**Key insight:** L2 weight decay in neural networks is equivalent to placing a Gaussian prior on the weights and doing MAP estimation.

### MLE vs MAP vs Full Bayesian

| Approach | Computes | Parameters | Uncertainty |
|----------|----------|-----------|-------------|
| MLE | Point estimate $\hat{\theta}$ | $\arg\max P(D \mid \theta)$ | No |
| MAP | Point estimate $\hat{\theta}$ | $\arg\max P(\theta \mid D)$ | No |
| Full Bayesian | Full posterior $P(\theta \mid D)$ | Distribution over $\theta$ | Yes |

Full Bayesian is ideal but often intractable. Approximations: variational inference, MCMC, Laplace approximation.

## Bias and Variance

### Bias

The systematic error of an estimator:

$$\text{Bias}(\hat{\theta}) = E[\hat{\theta}] - \theta_\text{true}$$

An **unbiased** estimator has $E[\hat{\theta}] = \theta_\text{true}$.

Examples:
- Sample mean $\bar{x}$ is unbiased for $\mu$
- Sample variance with $\frac{1}{n}$ is biased; with $\frac{1}{n-1}$ (Bessel's correction) is unbiased

### Variance of an Estimator

How much the estimate varies across different samples:

$$\text{Var}(\hat{\theta}) = E[(\hat{\theta} - E[\hat{\theta}])^2]$$

### Bias-Variance Tradeoff

The expected error of a model decomposes as:

$$E[(y - \hat{f}(x))^2] = \text{Bias}^2 + \text{Variance} + \text{Irreducible noise}$$

| Component | Source | Reduced By |
|-----------|--------|-----------|
| Bias | Model too simple (underfitting) | More complex model |
| Variance | Model too sensitive to training data (overfitting) | More data, regularization, simpler model |
| Irreducible noise | Inherent randomness in the data | Nothing |

**AI connection:**
- Simple models (linear regression): high bias, low variance
- Complex models (deep networks): low bias, high variance
- Regularization, dropout, early stopping all reduce variance at the cost of slightly increased bias
- Modern deep learning operates in an "over-parameterized" regime where models have low bias and variance is controlled via implicit regularization (SGD, normalization)

### The Double Descent Phenomenon

Classical theory predicts a U-shaped test error curve (bias-variance tradeoff). Modern deep learning shows a **double descent**: test error first rises (interpolation threshold), then decreases again as model size increases beyond interpolation.

## Confidence Intervals and Hypothesis Testing

### Confidence Interval

A range that contains the true parameter with probability $1 - \alpha$:

$$\hat{\theta} \pm z_{\alpha/2} \cdot \text{SE}(\hat{\theta})$$

For a 95% CI: $z_{0.025} = 1.96$.

**AI connection:** Confidence intervals on evaluation metrics (accuracy, F1) tell you whether a model improvement is real or within noise.

### Hypothesis Testing (A/B Testing)

| Step | Description |
|------|-------------|
| 1. Null hypothesis $H_0$ | "No difference" (model A = model B) |
| 2. Alternative $H_1$ | "There is a difference" |
| 3. Test statistic | Compute from data (t-statistic, z-score) |
| 4. p-value | Probability of observing this result under $H_0$ |
| 5. Decision | Reject $H_0$ if p-value < significance level $\alpha$ |

**AI connection:** Comparing model performance (is model B significantly better than model A?) requires statistical testing, not just comparing point estimates.

### Bootstrap

Non-parametric method for estimating uncertainty:
1. Resample data with replacement (many times)
2. Compute the statistic on each resample
3. Use the distribution of resampled statistics for CIs

**AI connection:** Bootstrap is useful for model evaluation when the test set is small — estimate confidence intervals on metrics by resampling test predictions.

## Fisher Information

The Fisher information $I(\theta)$ measures how much information the data carries about the parameter $\theta$:

$$I(\theta) = E\left[\left(\frac{\partial \log P(x \mid \theta)}{\partial \theta}\right)^2\right] = -E\left[\frac{\partial^2 \log P(x \mid \theta)}{\partial \theta^2}\right]$$

### The Cramér-Rao Bound

$$\text{Var}(\hat{\theta}) \geq \frac{1}{nI(\theta)}$$

No unbiased estimator can have lower variance than this bound. MLE achieves this bound asymptotically.

**AI connection:**
- **Fisher information matrix** (for vectors $\theta$) measures the curvature of the log-likelihood
- **Natural gradient descent** uses the Fisher matrix to account for the geometry of the parameter space
- **Elastic Weight Consolidation (EWC)** uses the Fisher information to prevent catastrophic forgetting — parameters with high Fisher information (important for previous tasks) are penalized from changing

## Expectation-Maximization (EM)

An iterative algorithm for MLE when there are latent (hidden) variables.

### Algorithm

For observed data $X$ and latent variables $Z$:

1. **E-step:** Compute $Q(\theta) = E_{Z|X,\theta^{(t)}}[\log P(X, Z \mid \theta)]$
2. **M-step:** $\theta^{(t+1)} = \arg\max_\theta Q(\theta)$
3. Repeat until convergence

### EM in AI

| Application | Observed | Latent |
|-------------|----------|--------|
| Gaussian Mixture Models | Data points | Cluster assignments |
| Hidden Markov Models | Observations | Hidden states |
| Topic models (PLSA) | Word-document co-occurrences | Topic assignments |
| Missing data imputation | Observed features | Missing features |
