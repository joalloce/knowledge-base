# Matrices and Operations

Matrices as representations of linear transformations — the operations that power every layer of a neural network.

## What a Matrix Is

A matrix is a rectangular array of numbers. An $m \times n$ matrix has $m$ rows and $n$ columns.

**Two perspectives:**
1. **Data:** Each row is a data point, each column a feature (the data matrix)
2. **Transformation:** The matrix maps vectors from $\mathbb{R}^n$ to $\mathbb{R}^m$

### Matrices in AI

| Matrix | Shape | Purpose |
|--------|-------|---------|
| Weight matrix $W$ | (output_dim, input_dim) | Linear transformation in a neural network layer |
| Embedding matrix $E$ | (vocab_size, embed_dim) | Maps token IDs to embedding vectors |
| Attention scores $QK^T$ | (seq_len, seq_len) | Pairwise attention between tokens |
| Batch of inputs $X$ | (batch_size, features) | Multiple data points processed together |
| Gradient $\nabla W$ | Same shape as $W$ | Direction to update weights |

## Matrix Multiplication

The core operation of neural networks. For $A$ ($m \times n$) and $B$ ($n \times p$), the product $C = AB$ is $m \times p$:

$$C_{ij} = \sum_{k=1}^{n} A_{ik} B_{kj}$$

**Inner dimension must match:** $A$ has $n$ columns, $B$ has $n$ rows.

### Properties

| Property | Statement | Notes |
|----------|-----------|-------|
| Associative | $(AB)C = A(BC)$ | Compute in any grouping |
| Distributive | $A(B+C) = AB + AC$ | Can split sums |
| **Not commutative** | $AB \neq BA$ in general | Order matters |
| Identity | $AI = IA = A$ | $I$ is the identity matrix |

### Computational Cost

Multiplying an $m \times n$ matrix by an $n \times p$ matrix takes $O(mnp)$ operations. For a square $n \times n$ matrix, that's $O(n^3)$.

**Why this matters for AI:**
- Transformer self-attention computes $QK^T$ which is $O(n^2 d)$ where $n$ is sequence length and $d$ is head dimension
- This quadratic cost in sequence length is why long-context models are expensive
- Efficient attention variants (FlashAttention, linear attention) reduce this

### Matrix-Vector Multiplication

$A\mathbf{x}$ produces a linear combination of the columns of $A$, weighted by the entries of $\mathbf{x}$:

$$A\mathbf{x} = x_1\mathbf{a}_1 + x_2\mathbf{a}_2 + \cdots + x_n\mathbf{a}_n$$

**AI connection:** A neural network layer (without activation) is: $\mathbf{y} = W\mathbf{x} + \mathbf{b}$

## Transpose

The transpose $A^T$ swaps rows and columns: $(A^T)_{ij} = A_{ji}$.

| Property | Statement |
|----------|-----------|
| Double transpose | $(A^T)^T = A$ |
| Product transpose | $(AB)^T = B^T A^T$ (reverses order) |
| Sum transpose | $(A + B)^T = A^T + B^T$ |

**Symmetric matrix:** $A = A^T$. Covariance matrices are always symmetric.

**AI connection:** The attention score matrix $QK^T$ uses the transpose to compute dot products between query and key vectors.

## Inverse

The inverse $A^{-1}$ satisfies $A A^{-1} = A^{-1} A = I$. Only square, full-rank matrices are invertible.

### When a Matrix Is Invertible

| Condition (all equivalent) |
|---------------------------|
| $\det(A) \neq 0$ |
| $A$ has full rank ($\text{rank}(A) = n$) |
| Columns of $A$ are linearly independent |
| $A\mathbf{x} = \mathbf{0}$ only has the trivial solution |
| All eigenvalues are nonzero |

### Pseudo-Inverse

When $A$ is not square or not invertible, the **Moore-Penrose pseudo-inverse** $A^+$ provides the best least-squares solution to $A\mathbf{x} = \mathbf{b}$:

$$A^+ = (A^T A)^{-1} A^T \quad \text{(left pseudo-inverse, when } A \text{ has full column rank)}$$

**AI connection:** Least-squares regression, closed-form solutions, and some initialization schemes use the pseudo-inverse.

## Rank

The **rank** of a matrix is:
- The number of linearly independent columns (= number of linearly independent rows)
- The dimension of the column space
- The number of nonzero singular values

### Rank in AI

| Concept | Connection |
|---------|-----------|
| Full-rank weight matrix | All dimensions contribute; no redundancy |
| Low-rank weight matrix | Some dimensions are redundant or correlated |
| LoRA (Low-Rank Adaptation) | Fine-tuning update $\Delta W = BA$ where $B$ is $d \times r$ and $A$ is $r \times d$, with $r \ll d$ |
| Low-rank approximation | Truncated SVD keeps top-$k$ singular values |
| Embedding matrix rank | Effective vocabulary representation capacity |

## Determinant

The determinant $\det(A)$ for a square matrix measures:
- The scaling factor of the transformation on volume
- Whether the transformation is invertible ($\det \neq 0$)
- Whether the transformation preserves or reverses orientation (sign of det)

### Properties

| Property | Statement |
|----------|-----------|
| Product | $\det(AB) = \det(A)\det(B)$ |
| Transpose | $\det(A^T) = \det(A)$ |
| Inverse | $\det(A^{-1}) = 1/\det(A)$ |
| Scalar multiple | $\det(cA) = c^n \det(A)$ for $n \times n$ |
| Singular matrix | $\det(A) = 0 \iff A$ is not invertible |

### Computation

For $2 \times 2$: $\det \begin{bmatrix} a & b \\ c & d \end{bmatrix} = ad - bc$

For larger matrices, use cofactor expansion, LU decomposition, or (in practice) NumPy/PyTorch.

## Trace

The trace is the sum of diagonal elements: $\text{tr}(A) = \sum_i A_{ii}$

| Property | Statement |
|----------|-----------|
| Linear | $\text{tr}(A + B) = \text{tr}(A) + \text{tr}(B)$ |
| Cyclic | $\text{tr}(ABC) = \text{tr}(CAB) = \text{tr}(BCA)$ |
| Transpose | $\text{tr}(A^T) = \text{tr}(A)$ |
| Eigenvalue sum | $\text{tr}(A) = \sum_i \lambda_i$ |

**AI connection:** The Frobenius norm (used in regularization) can be written as $\|A\|_F^2 = \text{tr}(A^T A)$.

## Special Matrices

| Matrix Type | Definition | AI Relevance |
|------------|-----------|--------------|
| **Identity** $I$ | 1s on diagonal, 0s elsewhere | Skip connections (ResNet): $y = f(x) + x$ |
| **Diagonal** | Nonzero only on diagonal | Scaling operations, some efficient parameterizations |
| **Symmetric** | $A = A^T$ | Covariance matrices, kernel matrices |
| **Orthogonal** | $A^T A = I$, preserves lengths | Orthogonal initialization, some regularization |
| **Positive definite** | $\mathbf{x}^T A \mathbf{x} > 0$ for all $\mathbf{x} \neq 0$ | Covariance matrices, kernel functions |
| **Sparse** | Most entries are zero | Attention masks, graph adjacency matrices |
| **Triangular** | Upper or lower triangular | Causal attention mask, LU decomposition |
| **Block diagonal** | Blocks along diagonal | Multi-head attention (each head is a block) |

## Matrix Calculus (Preview)

Gradients of matrix expressions used in backpropagation:

| Expression | Derivative w.r.t. $\mathbf{x}$ |
|-----------|-------------------------------|
| $\mathbf{a}^T\mathbf{x}$ | $\mathbf{a}$ |
| $\mathbf{x}^T A\mathbf{x}$ | $(A + A^T)\mathbf{x}$ |
| $A\mathbf{x}$ | $A$ (Jacobian) |

**AI connection:** Backpropagation computes $\frac{\partial L}{\partial W}$ for every weight matrix $W$ via the chain rule applied to matrix operations. Frameworks like PyTorch handle this automatically via autograd.
