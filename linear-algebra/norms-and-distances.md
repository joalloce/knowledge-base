# Norms and Distances

Measuring the size of vectors and matrices, and the distances between them — the mathematics behind regularization, gradient clipping, and similarity search.

## Vector Norms

A **norm** $\|\mathbf{v}\|$ measures the "size" or "length" of a vector. Any norm must satisfy:

| Property | Statement |
|----------|-----------|
| Non-negativity | $\|\mathbf{v}\| \geq 0$, with equality iff $\mathbf{v} = \mathbf{0}$ |
| Scalar multiplication | $\|c\mathbf{v}\| = |c| \|\mathbf{v}\|$ |
| Triangle inequality | $\|\mathbf{u} + \mathbf{v}\| \leq \|\mathbf{u}\| + \|\mathbf{v}\|$ |

### Lp Norms

The family of $L^p$ norms for $p \geq 1$:

$$\|\mathbf{v}\|_p = \left(\sum_{i=1}^{n} |v_i|^p\right)^{1/p}$$

### L1 Norm (Manhattan Norm)

$$\|\mathbf{v}\|_1 = \sum_{i=1}^{n} |v_i|$$

Sum of absolute values. Named "Manhattan" because it measures distance along grid axes.

**AI applications:**

| Application | How L1 Is Used |
|-------------|---------------|
| **L1 regularization (Lasso)** | $\mathcal{L} + \lambda\|\mathbf{w}\|_1$ — encourages sparsity (drives weights to exactly zero) |
| **Sparse features** | L1 penalty for feature selection |
| **MAE (Mean Absolute Error)** | Loss function: $\frac{1}{n}\sum|y_i - \hat{y}_i|$ — robust to outliers |

### L2 Norm (Euclidean Norm)

$$\|\mathbf{v}\|_2 = \sqrt{\sum_{i=1}^{n} v_i^2}$$

The standard notion of "length." Equal to $\sqrt{\mathbf{v} \cdot \mathbf{v}}$.

**AI applications:**

| Application | How L2 Is Used |
|-------------|---------------|
| **L2 regularization (Ridge / weight decay)** | $\mathcal{L} + \lambda\|\mathbf{w}\|_2^2$ — shrinks weights toward zero, prevents overfitting |
| **MSE (Mean Squared Error)** | Loss function: $\frac{1}{n}\sum(y_i - \hat{y}_i)^2$ |
| **Gradient clipping** | If $\|\nabla\|_2 > \text{threshold}$, scale gradient down |
| **Euclidean distance** | $d(\mathbf{u}, \mathbf{v}) = \|\mathbf{u} - \mathbf{v}\|_2$ — used in k-NN, some vector searches |
| **Unit vectors** | Normalize: $\hat{\mathbf{v}} = \mathbf{v} / \|\mathbf{v}\|_2$ |

### L∞ Norm (Max Norm)

$$\|\mathbf{v}\|_\infty = \max_i |v_i|$$

The largest absolute component.

**AI applications:**
- **Max-norm regularization** — clip weight vectors so $\|\mathbf{w}\|_\infty \leq c$
- **Adversarial attacks** — L∞ perturbations (FGSM, PGD) change each pixel/token by at most $\epsilon$
- **Convergence analysis** — bounding the maximum component of the gradient

### L0 "Norm" (Not a True Norm)

$$\|\mathbf{v}\|_0 = \text{number of nonzero entries}$$

Counts sparsity. Not a true norm (violates scalar multiplication property), but widely used.

**AI applications:** Model pruning (minimize L0 of weight tensor = maximize sparsity).

### Norm Comparison

| Norm | Formula | Geometry of Unit Ball | Encourages |
|------|---------|----------------------|------------|
| $L^0$ | Count of nonzeros | Star-shaped | Exact sparsity |
| $L^1$ | $\sum|v_i|$ | Diamond (rotated square) | Sparsity (convex relaxation of L0) |
| $L^2$ | $\sqrt{\sum v_i^2}$ | Circle/sphere | Small, spread-out weights |
| $L^\infty$ | $\max|v_i|$ | Square/hypercube | Bounded components |

As $p$ increases, the unit ball becomes more "square-like." L1 has corners on axes (promoting sparsity), L2 is smooth (no preferred direction).

## Matrix Norms

### Frobenius Norm

$$\|A\|_F = \sqrt{\sum_{i,j} A_{ij}^2} = \sqrt{\text{tr}(A^T A)} = \sqrt{\sum_i \sigma_i^2}$$

The "L2 norm of the flattened matrix." Treats the matrix as a long vector.

**AI applications:**

| Application | Use |
|-------------|-----|
| Weight regularization | $\lambda\|W\|_F^2$ — penalizes large weight matrices |
| Low-rank approximation quality | $\|A - A_k\|_F$ measures reconstruction error |
| Matrix distance | $\|A - B\|_F$ measures element-wise difference |
| LoRA analysis | Compare $\|\Delta W\|_F$ to $\|W\|_F$ to assess fine-tuning magnitude |

### Spectral Norm (Operator Norm)

$$\|A\|_2 = \sigma_\text{max}(A) = \max_{\|\mathbf{x}\|_2 = 1} \|A\mathbf{x}\|_2$$

The largest singular value. Measures the maximum "stretching" factor.

**AI applications:**

| Application | Use |
|-------------|-----|
| Spectral normalization | Constrain $\|W\|_2 = 1$ in each layer (stabilizes GAN training) |
| Lipschitz constraint | $\|f(\mathbf{x}) - f(\mathbf{y})\| \leq L\|\mathbf{x} - \mathbf{y}\|$ where $L = \|W\|_2$ |
| Gradient stability | Spectral norm of the Jacobian controls gradient flow |

### Nuclear Norm (Trace Norm)

$$\|A\|_* = \sum_i \sigma_i$$

Sum of singular values. The tightest convex relaxation of matrix rank.

**AI application:** Nuclear norm minimization encourages low-rank solutions (used in matrix completion, recommendation systems).

### Matrix Norm Comparison

| Norm | Formula | Measures | AI Use |
|------|---------|----------|--------|
| Frobenius $\|A\|_F$ | $\sqrt{\sum \sigma_i^2}$ | Total element magnitude | Weight regularization |
| Spectral $\|A\|_2$ | $\sigma_\text{max}$ | Max stretching | Spectral normalization, Lipschitz |
| Nuclear $\|A\|_*$ | $\sum \sigma_i$ | Proxy for rank | Low-rank regularization |

## Distance Metrics

### Vector Distances Used in AI

| Distance | Formula | Properties | Use |
|----------|---------|-----------|-----|
| **Euclidean (L2)** | $\sqrt{\sum(u_i - v_i)^2}$ | Translation invariant; affected by magnitude | k-NN, some vector search |
| **Squared Euclidean** | $\sum(u_i - v_i)^2$ | Same ordering as L2; avoids sqrt | Faster computation when ranking |
| **Manhattan (L1)** | $\sum|u_i - v_i|$ | Robust to outliers | High-dimensional sparse data |
| **Cosine distance** | $1 - \cos(\mathbf{u}, \mathbf{v})$ | Magnitude invariant | Semantic similarity, embeddings |
| **Mahalanobis** | $\sqrt{(\mathbf{u}-\mathbf{v})^T \Sigma^{-1} (\mathbf{u}-\mathbf{v})}$ | Accounts for correlations | Anomaly detection |

### Distances Between Distributions

| Distance/Divergence | Formula (simplified) | Symmetric? | AI Use |
|--------------------|---------------------|-----------|--------|
| **KL divergence** | $\sum p \log(p/q)$ | No | Loss functions, RLHF, VAEs |
| **JS divergence** | $\frac{1}{2}D_{KL}(p\|m) + \frac{1}{2}D_{KL}(q\|m)$ | Yes | GAN training (original) |
| **Wasserstein (Earth Mover's)** | Min cost to transform $p$ into $q$ | Yes | WGAN, distribution matching |
| **Total variation** | $\frac{1}{2}\sum|p_i - q_i|$ | Yes | Privacy (differential privacy) |

See information-theory.md in probability-and-statistics/ for deeper coverage of KL divergence and cross-entropy.

## Regularization Through Norms

| Technique | Norm | Effect on Weights | Use Case |
|-----------|------|-------------------|----------|
| L1 (Lasso) | $\|\mathbf{w}\|_1$ | Drives weights to exactly zero | Feature selection, sparsity |
| L2 (Ridge / weight decay) | $\|\mathbf{w}\|_2^2$ | Shrinks weights toward zero | General regularization |
| Elastic Net | $\alpha\|\mathbf{w}\|_1 + (1-\alpha)\|\mathbf{w}\|_2^2$ | Both sparsity and shrinkage | When you want both effects |
| Max-norm | $\|\mathbf{w}\|_\infty \leq c$ | Clips maximum weight | Dropout companion |
| Spectral norm | $\|W\|_2 = 1$ | Controls layer's Lipschitz constant | GAN stability |

## Gradient Clipping

Prevents exploding gradients by bounding the gradient norm:

**Clip by norm (most common):**
$$\mathbf{g} \leftarrow \mathbf{g} \cdot \min\left(1, \frac{\text{max\_norm}}{\|\mathbf{g}\|_2}\right)$$

**Clip by value:**
$$g_i \leftarrow \text{clip}(g_i, -\text{threshold}, +\text{threshold})$$

This is equivalent to L∞ clipping.

**PyTorch:**
```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # L2 clipping
torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=0.5)  # L∞ clipping
```

**AI practice:** Gradient clipping by L2 norm (typically max_norm=1.0) is standard in Transformer training.
