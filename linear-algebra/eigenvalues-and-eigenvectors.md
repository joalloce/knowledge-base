# Eigenvalues and Eigenvectors

The vectors that a transformation only scales, not rotates — and why they reveal the fundamental structure of data and models.

## Definition

For a square matrix $A$, a nonzero vector $\mathbf{v}$ is an **eigenvector** with **eigenvalue** $\lambda$ if:

$$A\mathbf{v} = \lambda\mathbf{v}$$

The transformation $A$ acts on $\mathbf{v}$ by simply scaling it by $\lambda$. The direction is preserved (or reversed if $\lambda < 0$).

### Finding Eigenvalues

Eigenvalues satisfy the **characteristic equation**:

$$\det(A - \lambda I) = 0$$

This is a degree-$n$ polynomial for an $n \times n$ matrix, yielding up to $n$ eigenvalues (real or complex).

### Properties

| Property | Statement |
|----------|-----------|
| Sum of eigenvalues | $\sum \lambda_i = \text{tr}(A)$ |
| Product of eigenvalues | $\prod \lambda_i = \det(A)$ |
| Symmetric matrices | All eigenvalues are real; eigenvectors are orthogonal |
| Positive definite | All eigenvalues are positive |
| Singular matrix | At least one eigenvalue is zero |

## Eigendecomposition (Spectral Decomposition)

If $A$ has $n$ linearly independent eigenvectors, it can be decomposed as:

$$A = Q\Lambda Q^{-1}$$

where:
- $Q$ = matrix of eigenvectors (columns)
- $\Lambda$ = diagonal matrix of eigenvalues

For **symmetric matrices**: $A = Q\Lambda Q^T$ (since eigenvectors are orthogonal, $Q^{-1} = Q^T$).

### Powers of Matrices

Eigendecomposition makes matrix powers trivial:

$$A^k = Q\Lambda^k Q^{-1}$$

Since $\Lambda^k$ just raises each diagonal entry to the $k$-th power, this is $O(n^2)$ instead of $O(n^3 \cdot k)$.

## Principal Component Analysis (PCA)

The most direct AI application of eigenvalues/eigenvectors.

### Algorithm

1. Center the data: $X_c = X - \bar{X}$
2. Compute the covariance matrix: $C = \frac{1}{n-1} X_c^T X_c$
3. Eigendecompose $C$: $C = Q\Lambda Q^T$
4. Sort eigenvectors by eigenvalue (descending)
5. Project data onto top-$k$ eigenvectors: $X_\text{reduced} = X_c Q_k$

### What PCA Reveals

| Component | Meaning |
|-----------|---------|
| Eigenvectors | Directions of maximum variance (principal components) |
| Eigenvalues | Amount of variance captured by each component |
| Explained variance ratio | $\lambda_i / \sum \lambda_j$ — fraction of total variance in component $i$ |

### PCA in AI

| Application | How PCA Is Used |
|-------------|----------------|
| Embedding visualization | Reduce 768-d embeddings to 2-3 dimensions for plotting |
| Feature reduction | Reduce input dimensionality before training |
| Noise reduction | Discard low-variance components (noise) |
| Embedding compression | Reduce embedding dimensions while preserving most information |
| Analyzing attention heads | Identify redundant or specialized heads |

**Limitation:** PCA only captures linear relationships. For nonlinear structure, use t-SNE or UMAP (which are not eigenvalue methods).

### PCA vs SVD

In practice, PCA is usually computed via SVD (more numerically stable than eigendecomposing the covariance matrix):

$$X_c = U\Sigma V^T$$

The right singular vectors $V$ are the principal components. The singular values in $\Sigma$ relate to eigenvalues: $\lambda_i = \sigma_i^2 / (n-1)$.

## Spectral Methods

Methods that use the eigenstructure of a matrix.

### Spectral Clustering

1. Build a similarity graph (adjacency matrix $W$)
2. Compute the graph Laplacian: $L = D - W$ (where $D$ is degree matrix)
3. Find the smallest eigenvectors of $L$
4. Cluster in the eigenvector space (e.g., with k-means)

**Why it works:** The eigenvectors of the Laplacian partition the graph into well-connected components. The number of zero eigenvalues equals the number of connected components.

### PageRank

Google's original algorithm is an eigenvalue problem. The PageRank vector is the dominant eigenvector of the modified adjacency matrix of the web graph.

### Spectral Graph Neural Networks

Graph convolution in the spectral domain uses the eigenvectors of the graph Laplacian as a basis for defining filters. ChebNet and GCN approximate these spectral filters.

## Eigenvalues in Neural Network Training

| Concept | Role of Eigenvalues |
|---------|-------------------|
| Hessian spectrum | Eigenvalues of the loss Hessian determine the curvature of the loss landscape |
| Learning rate bounds | Max eigenvalue of the Hessian sets the upper bound for stable learning rates |
| Condition number | $\kappa = \lambda_\text{max} / \lambda_\text{min}$ — high condition number = harder to optimize |
| Weight matrix spectrum | Distribution of singular values indicates training dynamics |
| Exploding/vanishing gradients | Related to eigenvalues of the recurrent weight matrix in RNNs |

## Practical Computation

| Method | When to Use |
|--------|-------------|
| `numpy.linalg.eig(A)` | General eigendecomposition |
| `numpy.linalg.eigh(A)` | Symmetric matrices (faster, more stable) |
| `scipy.sparse.linalg.eigsh(A, k)` | Top-$k$ eigenvalues of large sparse matrices |
| `torch.linalg.eigh(A)` | GPU-accelerated, symmetric |
| Power iteration | Single dominant eigenvalue; very large matrices |
| Randomized methods | Approximate top-$k$ for very large matrices |
