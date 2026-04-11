# Probability Basics

The foundational rules of uncertainty — how events combine, condition on each other, and update with evidence.

## Sample Spaces and Events

| Term | Definition | Example |
|------|-----------|---------|
| **Sample space** $\Omega$ | Set of all possible outcomes | $\{1,2,3,4,5,6\}$ for a die roll |
| **Event** $A$ | A subset of $\Omega$ | "Roll an even number" = $\{2,4,6\}$ |
| **Probability** $P(A)$ | Number in $[0,1]$ measuring likelihood | $P(\text{even}) = 3/6 = 0.5$ |

### Axioms of Probability (Kolmogorov)

1. $P(A) \geq 0$ for any event $A$
2. $P(\Omega) = 1$
3. For mutually exclusive events: $P(A \cup B) = P(A) + P(B)$

Everything else in probability follows from these three axioms.

### Basic Rules

| Rule | Formula |
|------|---------|
| Complement | $P(A^c) = 1 - P(A)$ |
| Union | $P(A \cup B) = P(A) + P(B) - P(A \cap B)$ |
| Impossible event | $P(\emptyset) = 0$ |

## Conditional Probability

The probability of $A$ given that $B$ has occurred:

$$P(A \mid B) = \frac{P(A \cap B)}{P(B)}$$

**Intuition:** Restrict the sample space to outcomes where $B$ is true, then measure $A$ within that restricted space.

### Chain Rule

$$P(A \cap B) = P(A \mid B) \cdot P(B) = P(B \mid A) \cdot P(A)$$

Generalizes to multiple events:

$$P(A_1 \cap A_2 \cap \cdots \cap A_n) = P(A_1) \cdot P(A_2 \mid A_1) \cdot P(A_3 \mid A_1, A_2) \cdots$$

**AI connection:** Autoregressive language models decompose the probability of a sequence exactly this way:

$$P(x_1, x_2, \ldots, x_n) = \prod_{i=1}^{n} P(x_i \mid x_1, \ldots, x_{i-1})$$

This is the fundamental equation of next-token prediction.

## Independence

Events $A$ and $B$ are **independent** if:

$$P(A \cap B) = P(A) \cdot P(B) \quad \Leftrightarrow \quad P(A \mid B) = P(A)$$

Knowing $B$ occurred gives no information about $A$.

### Conditional Independence

$A$ and $B$ are **conditionally independent given $C$** if:

$$P(A \cap B \mid C) = P(A \mid C) \cdot P(B \mid C)$$

**AI connection:** Naive Bayes assumes features are conditionally independent given the class label. This is rarely true but works surprisingly well in practice.

### Independence vs Correlation

Independent implies uncorrelated, but uncorrelated does NOT imply independent (nonlinear relationships can exist).

## Bayes' Theorem

$$P(A \mid B) = \frac{P(B \mid A) \cdot P(A)}{P(B)}$$

| Term | Name | Role |
|------|------|------|
| $P(A \mid B)$ | Posterior | Updated belief about $A$ after observing $B$ |
| $P(B \mid A)$ | Likelihood | How likely is $B$ if $A$ is true |
| $P(A)$ | Prior | Belief about $A$ before seeing $B$ |
| $P(B)$ | Evidence (marginal) | Normalizing constant |

### Bayes in AI

| Application | Prior | Likelihood | Posterior |
|-------------|-------|-----------|-----------|
| **Spam filtering** | $P(\text{spam})$ | $P(\text{words} \mid \text{spam})$ | $P(\text{spam} \mid \text{words})$ |
| **MAP estimation** | Parameter prior $P(\theta)$ | Data likelihood $P(D \mid \theta)$ | Parameter posterior $P(\theta \mid D)$ |
| **Bayesian optimization** | GP prior over function | Function evaluations | Posterior over function (for hyperparameter tuning) |
| **LLM calibration** | Token prior probability | Context likelihood | Calibrated token probability |

### Extended Form (Law of Total Probability)

$$P(A \mid B) = \frac{P(B \mid A) \cdot P(A)}{P(B \mid A) \cdot P(A) + P(B \mid A^c) \cdot P(A^c)}$$

The denominator sums over all possible "causes" — useful when $P(B)$ isn't directly available.

## Random Variables

A **random variable** $X$ maps outcomes to numbers: $X: \Omega \to \mathbb{R}$.

| Type | Values | Probability function |
|------|--------|---------------------|
| **Discrete** | Countable (integers, categories) | PMF: $P(X = x)$ |
| **Continuous** | Uncountable (real numbers) | PDF: $f(x)$ where $P(a \leq X \leq b) = \int_a^b f(x) dx$ |

### Expectation (Mean)

$$E[X] = \sum_x x \cdot P(X = x) \quad \text{(discrete)} \qquad E[X] = \int x \cdot f(x) dx \quad \text{(continuous)}$$

**Properties:**
- Linearity: $E[aX + bY] = aE[X] + bE[Y]$ (always, even if dependent)
- For independent $X$, $Y$: $E[XY] = E[X] \cdot E[Y]$

**AI connection:** The loss function is an expectation: $\mathcal{L} = E_{(x,y) \sim D}[\ell(f(x), y)]$. Training minimizes this over the data distribution.

### Variance and Standard Deviation

$$\text{Var}(X) = E[(X - E[X])^2] = E[X^2] - (E[X])^2$$

$$\text{Std}(X) = \sigma = \sqrt{\text{Var}(X)}$$

**Properties:**
- $\text{Var}(aX + b) = a^2 \text{Var}(X)$
- For independent $X$, $Y$: $\text{Var}(X + Y) = \text{Var}(X) + \text{Var}(Y)$

### Covariance and Correlation

$$\text{Cov}(X, Y) = E[(X - E[X])(Y - E[Y])] = E[XY] - E[X]E[Y]$$

$$\text{Corr}(X, Y) = \frac{\text{Cov}(X, Y)}{\sigma_X \sigma_Y} \in [-1, 1]$$

**AI connection:** The covariance matrix of data is the starting point for PCA. In multi-output models, covariance captures how outputs relate.

## Law of Large Numbers

As sample size $n \to \infty$, the sample mean converges to the true expectation:

$$\bar{X}_n = \frac{1}{n}\sum_{i=1}^n X_i \xrightarrow{n \to \infty} E[X]$$

**AI connection:** This justifies using mini-batch gradient estimates — the average gradient over a batch approximates the true gradient. Larger batches give better estimates but with diminishing returns.

## Central Limit Theorem

For i.i.d. random variables with mean $\mu$ and variance $\sigma^2$:

$$\frac{\bar{X}_n - \mu}{\sigma / \sqrt{n}} \xrightarrow{d} \mathcal{N}(0, 1)$$

The sample mean is approximately normal for large $n$, regardless of the underlying distribution.

**AI connection:**
- Explains why initialization schemes (Xavier, He) are designed around the normal distribution
- Justifies Gaussian assumptions in many ML algorithms
- Batch normalization leverages the CLT — batch statistics are approximately normal

## Joint, Marginal, and Conditional Distributions

**Joint distribution:** $P(X, Y)$ — probability of both $X$ and $Y$ taking specific values.

**Marginal distribution:** $P(X) = \sum_y P(X, Y = y)$ — "marginalize out" $Y$.

**Conditional distribution:** $P(Y \mid X) = P(X, Y) / P(X)$ — distribution of $Y$ given a specific $X$.

**AI connection:** Language models learn a conditional distribution $P(\text{next token} \mid \text{context})$. The full sequence probability is the product of conditionals (chain rule).
