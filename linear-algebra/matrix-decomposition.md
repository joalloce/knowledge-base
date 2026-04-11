# Matrix Decomposition

Breaking matrices into structured factors — the computational backbone of dimensionality reduction, compression, and efficient linear algebra.

## Why Decompose Matrices?

| Goal | Decomposition |
|------|--------------|
| Solve linear systems efficiently | LU, QR |
| Find principal components | SVD, eigendecomposition |
| Compress models | Low-rank approximation (truncated SVD) |
| Fine-tune efficiently | LoRA (explicit low-rank factorization) |
| Compute matrix functions | Eigendecomposition |
| Least-squares fitting | QR, SVD |

## Singular Value Decomposition (SVD)

The most important decomposition in applied math and AI.

### Definition

Any $m \times n$ matrix $A$ can be decomposed as:

$$A = U \Sigma V^T$$

where:
- $U$ ($m \times m$) — left singular vectors (orthogonal columns)
- $\Sigma$ ($m \times n$) — diagonal matrix of **singular values** $\sigma_1 \geq \sigma_2 \geq \cdots \geq 0$
- $V^T$ ($n \times n$) — right singular vectors (orthogonal rows)

### Compact (Economy) SVD

If $m > n$, only the first $n$ columns of $U$ and $n$ rows of $\Sigma$ are needed:

$$A = U_n \Sigma_n V^T$$

This is what `numpy.linalg.svd(A, full_matrices=False)` returns.

### Truncated SVD (Low-Rank Approximation)

Keep only the top $k$ singular values:

$$A_k = U_k \Sigma_k V_k^T$$

By the **Eckart-Young-Mirsky theorem**, $A_k$ is the best rank-$k$ approximation of $A$ (minimizes $\|A - A_k\|_F$).

### Singular Values and Matrix Properties

| Property | Formula |
|----------|---------|
| Rank | Number of nonzero singular values |
| Frobenius norm | $\|A\|_F = \sqrt{\sum \sigma_i^2}$ |
| Spectral norm (operator norm) | $\|A\|_2 = \sigma_1$ (largest singular value) |
| Condition number | $\kappa(A) = \sigma_1 / \sigma_n$ |
| Nuclear norm | $\|A\|_* = \sum \sigma_i$ |
| Pseudo-inverse | $A^+ = V \Sigma^+ U^T$ |

### SVD in AI

| Application | How SVD Is Used |
|-------------|----------------|
| **PCA** | $X = U\Sigma V^T$; right singular vectors are principal components |
| **LoRA** | Motivated by observation that weight updates are low-rank; SVD validates this |
| **Model compression** | Replace $W$ ($d_1 \times d_2$) with $U_k \Sigma_k V_k^T$ ($d_1 k + k + k d_2$ parameters) |
| **Latent Semantic Analysis** | SVD on term-document matrix reveals latent topics |
| **Recommendation systems** | Matrix factorization (SVD variants) for collaborative filtering |
| **Image compression** | Keep top-$k$ singular values of image matrices |
| **Weight analysis** | Singular value spectrum reveals effective rank of weight matrices |

### Relationship to Eigendecomposition

For a symmetric matrix $A$: SVD and eigendecomposition are the same (singular values = absolute eigenvalues).

For general $A$:
- $A^T A = V \Sigma^2 V^T$ — eigendecomposition gives right singular vectors
- $AA^T = U \Sigma^2 U^T$ — eigendecomposition gives left singular vectors
- Singular values = square roots of eigenvalues of $A^T A$

## LU Decomposition

Factors a square matrix into lower triangular $L$ and upper triangular $U$:

$$A = LU \quad \text{(or } PA = LU \text{ with pivoting)}$$

### Purpose

Efficiently solve $A\mathbf{x} = \mathbf{b}$:
1. Factor $A = LU$ once — $O(n^3/3)$
2. Forward substitution: $L\mathbf{y} = \mathbf{b}$ — $O(n^2)$
3. Back substitution: $U\mathbf{x} = \mathbf{y}$ — $O(n^2)$

For multiple right-hand sides, the factorization is reused.

**AI connection:** LU decomposition underlies `torch.linalg.solve` and similar operations. Computing the determinant is also efficient: $\det(A) = \det(L) \cdot \det(U) = \prod u_{ii}$.

## QR Decomposition

Factors $A$ ($m \times n$, $m \geq n$) into:

$$A = QR$$

where:
- $Q$ ($m \times n$) — orthogonal columns (orthonormal)
- $R$ ($n \times n$) — upper triangular

### Methods

| Method | Complexity | Stability |
|--------|-----------|-----------|
| Gram-Schmidt | $O(mn^2)$ | Numerically unstable (classical), stable (modified) |
| Householder reflections | $O(2mn^2 - 2n^3/3)$ | Very stable; standard in libraries |
| Givens rotations | Similar | Good for sparse matrices |

### QR in AI

| Application | Use |
|-------------|-----|
| Least-squares | Solve $\|A\mathbf{x} - \mathbf{b}\|$ via $R\mathbf{x} = Q^T\mathbf{b}$ (more stable than normal equations) |
| QR algorithm | Iterative eigenvalue computation (the standard method) |
| Orthogonal initialization | Generate random orthogonal matrices via QR of random matrices |
| Householder transformations | Used in some efficient Transformer variants |

## Cholesky Decomposition

For **symmetric positive definite** matrices:

$$A = LL^T$$

where $L$ is lower triangular. Like LU but exploits symmetry — roughly twice as fast.

### AI Connection

- **Gaussian processes:** Cholesky of the kernel matrix for sampling and likelihood computation
- **Multivariate normal sampling:** $\mathbf{x} = L\mathbf{z} + \boldsymbol{\mu}$ where $\mathbf{z} \sim \mathcal{N}(0, I)$
- **Optimization:** Natural gradient methods use Cholesky of the Fisher information matrix

## Non-Negative Matrix Factorization (NMF)

Factor $A \approx WH$ where $A$, $W$, $H$ are all non-negative.

$$A_{m \times n} \approx W_{m \times k} H_{k \times n}$$

**AI applications:**
- **Topic modeling:** $A$ = document-term matrix, $W$ = document-topic, $H$ = topic-term
- **Source separation:** Audio, images
- **Feature extraction:** Learns parts-based representations (additive, not subtractive)

## LoRA and Low-Rank Factorization

LoRA (Low-Rank Adaptation) is a direct application of low-rank matrix decomposition to AI.

### The Key Insight

During fine-tuning, weight updates $\Delta W$ have low intrinsic rank. Instead of updating the full $d \times d$ matrix, LoRA parameterizes:

$$\Delta W = BA$$

where $B$ is $d \times r$ and $A$ is $r \times d$, with $r \ll d$.

### Parameter Savings

| Full Fine-Tuning | LoRA (rank $r$) | Savings |
|------------------|-----------------|---------|
| $d^2$ parameters | $2dr$ parameters | $d / 2r$ times fewer |
| 7B model: ~7B params | rank 16: ~40M params | ~175x fewer |

### Connection to SVD

After LoRA training, the product $BA$ can be analyzed via SVD. The singular value spectrum typically confirms that the update is indeed low-rank (most singular values near zero). This validates the low-rank hypothesis.

## Decomposition Summary

| Decomposition | Input | Factors | Main Use |
|--------------|-------|---------|----------|
| **Eigen** | Square | $Q\Lambda Q^{-1}$ | PCA, spectral methods, analysis |
| **SVD** | Any | $U\Sigma V^T$ | Compression, PCA, pseudo-inverse |
| **LU** | Square | $LU$ | Solving linear systems |
| **QR** | $m \geq n$ | $QR$ | Least-squares, eigenvalue algorithms |
| **Cholesky** | Symmetric PD | $LL^T$ | GPs, sampling, optimization |
| **NMF** | Non-negative | $WH$ | Topic modeling, parts-based |

## Practical Computation

| Operation | NumPy | PyTorch |
|-----------|-------|---------|
| SVD | `np.linalg.svd(A)` | `torch.linalg.svd(A)` |
| Truncated SVD | `scipy.sparse.linalg.svds(A, k)` | `torch.svd_lowrank(A, q=k)` |
| Eigendecomposition | `np.linalg.eigh(A)` | `torch.linalg.eigh(A)` |
| LU | `scipy.linalg.lu(A)` | `torch.linalg.lu(A)` |
| QR | `np.linalg.qr(A)` | `torch.linalg.qr(A)` |
| Cholesky | `np.linalg.cholesky(A)` | `torch.linalg.cholesky(A)` |
