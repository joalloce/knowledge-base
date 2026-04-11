# Dot Product and Similarity

How vectors are compared — the operations that underlie attention, embedding search, and recommendation systems.

## Dot Product (Inner Product)

The dot product of two vectors $\mathbf{u}, \mathbf{v} \in \mathbb{R}^n$:

$$\mathbf{u} \cdot \mathbf{v} = \sum_{i=1}^{n} u_i v_i = u_1v_1 + u_2v_2 + \cdots + u_nv_n$$

### Geometric Interpretation

$$\mathbf{u} \cdot \mathbf{v} = \|\mathbf{u}\| \|\mathbf{v}\| \cos\theta$$

where $\theta$ is the angle between the vectors.

| Dot Product Value | Angle | Meaning |
|-------------------|-------|---------|
| Positive (large) | $\theta < 90°$ | Vectors point in similar directions |
| Zero | $\theta = 90°$ | Vectors are orthogonal (unrelated) |
| Negative (large) | $\theta > 90°$ | Vectors point in opposite directions |

### Properties

| Property | Statement |
|----------|-----------|
| Commutative | $\mathbf{u} \cdot \mathbf{v} = \mathbf{v} \cdot \mathbf{u}$ |
| Distributive | $\mathbf{u} \cdot (\mathbf{v} + \mathbf{w}) = \mathbf{u} \cdot \mathbf{v} + \mathbf{u} \cdot \mathbf{w}$ |
| Scalar associative | $(c\mathbf{u}) \cdot \mathbf{v} = c(\mathbf{u} \cdot \mathbf{v})$ |
| Self-dot | $\mathbf{v} \cdot \mathbf{v} = \|\mathbf{v}\|^2$ |

### Dot Product in AI

| Application | How It Uses Dot Product |
|-------------|------------------------|
| Attention scores | $\text{score}(q, k) = \mathbf{q} \cdot \mathbf{k}$ (or scaled: $\mathbf{q} \cdot \mathbf{k} / \sqrt{d_k}$) |
| Embedding similarity | Raw similarity between two embedding vectors |
| Logits | $\text{logit}_i = \mathbf{h} \cdot \mathbf{w}_i$ — hidden state dotted with output weight row |
| Recommendation | User embedding dotted with item embedding = preference score |

## Cosine Similarity

Normalized dot product — measures angle, ignoring magnitude:

$$\cos(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\| \|\mathbf{v}\|}$$

| Value | Meaning |
|-------|---------|
| 1 | Identical direction (maximally similar) |
| 0 | Orthogonal (no similarity) |
| -1 | Opposite direction (maximally dissimilar) |

### Why Cosine Over Raw Dot Product?

| Factor | Dot Product | Cosine Similarity |
|--------|-------------|-------------------|
| Magnitude sensitivity | Yes — longer vectors score higher | No — only direction matters |
| Scale invariance | No | Yes |
| Range | $(-\infty, +\infty)$ | $[-1, 1]$ |
| Use case | When magnitude is meaningful (attention) | When comparing concepts (embeddings, retrieval) |

**AI connection:** Vector databases typically use cosine similarity (or equivalently, dot product on normalized vectors) for semantic search. OpenAI and most embedding models normalize their outputs, making cosine and dot product equivalent.

### Cosine Distance

$$d_\text{cosine}(\mathbf{u}, \mathbf{v}) = 1 - \cos(\mathbf{u}, \mathbf{v})$$

Ranges from 0 (identical) to 2 (opposite). Used by vector databases as a distance metric.

## Projections

The **projection** of $\mathbf{u}$ onto $\mathbf{v}$ gives the component of $\mathbf{u}$ in the direction of $\mathbf{v}$:

$$\text{proj}_\mathbf{v}(\mathbf{u}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\mathbf{v} \cdot \mathbf{v}} \mathbf{v}$$

The scalar projection (component):

$$\text{comp}_\mathbf{v}(\mathbf{u}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{v}\|}$$

### Projection onto a Subspace

To project $\mathbf{u}$ onto the column space of matrix $A$:

$$\text{proj}(\mathbf{u}) = A(A^T A)^{-1} A^T \mathbf{u}$$

The matrix $P = A(A^T A)^{-1} A^T$ is the **projection matrix**.

### Projections in AI

| Application | How Projection Is Used |
|-------------|----------------------|
| Multi-head attention | $Q = XW_Q$, $K = XW_K$, $V = XW_V$ — project into query, key, value subspaces |
| Dimensionality reduction | PCA projects onto top-$k$ eigenvector directions |
| Skip connections | $y = f(x) + x$ can be seen as: learned transformation + projection onto identity |
| Low-rank projections | LoRA: $\Delta W = BA$ projects through a low-dimensional bottleneck |

## Orthogonality

Two vectors are **orthogonal** if their dot product is zero: $\mathbf{u} \cdot \mathbf{v} = 0$.

An **orthonormal** set has vectors that are mutually orthogonal and unit length:
- $\mathbf{u}_i \cdot \mathbf{u}_j = 0$ for $i \neq j$
- $\|\mathbf{u}_i\| = 1$ for all $i$

### Orthogonal Matrices

A square matrix $Q$ is orthogonal if $Q^T Q = QQ^T = I$.

**Properties:**
- Columns (and rows) form an orthonormal basis
- Preserves lengths: $\|Q\mathbf{x}\| = \|\mathbf{x}\|$
- Preserves angles and distances
- $Q^{-1} = Q^T$ (cheapest possible inverse)
- $|\det(Q)| = 1$

**AI connections:**
- **Orthogonal initialization** — initializing weight matrices as orthogonal prevents gradient vanishing/exploding at the start of training
- **Householder reflections** — used in QR decomposition
- **Rotary positional embeddings (RoPE)** — apply rotation matrices (orthogonal) to encode position

### Gram-Schmidt Process

Converts any set of independent vectors into an orthonormal set. Used internally by QR decomposition.

## Inner Product Spaces (Generalization)

The dot product is one specific **inner product**. An inner product $\langle \cdot, \cdot \rangle$ on a vector space satisfies:

| Property | Statement |
|----------|-----------|
| Symmetry | $\langle \mathbf{u}, \mathbf{v} \rangle = \langle \mathbf{v}, \mathbf{u} \rangle$ |
| Linearity | $\langle a\mathbf{u} + b\mathbf{v}, \mathbf{w} \rangle = a\langle \mathbf{u}, \mathbf{w} \rangle + b\langle \mathbf{v}, \mathbf{w} \rangle$ |
| Positive definite | $\langle \mathbf{v}, \mathbf{v} \rangle > 0$ for $\mathbf{v} \neq \mathbf{0}$ |

**Kernel functions** $k(\mathbf{x}, \mathbf{y})$ in ML are inner products in a (possibly infinite-dimensional) feature space. The "kernel trick" computes inner products without explicitly transforming to that space.

## Similarity Metrics Comparison

| Metric | Formula | Range | Best For |
|--------|---------|-------|----------|
| Dot product | $\sum u_i v_i$ | $(-\infty, \infty)$ | When magnitude matters (attention) |
| Cosine similarity | $\frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|\|\mathbf{v}\|}$ | $[-1, 1]$ | Semantic similarity (embeddings) |
| Euclidean distance | $\sqrt{\sum (u_i - v_i)^2}$ | $[0, \infty)$ | Spatial proximity (k-NN) |
| Manhattan distance | $\sum |u_i - v_i|$ | $[0, \infty)$ | Sparse, high-dimensional data |
| Jaccard similarity | $\frac{|A \cap B|}{|A \cup B|}$ | $[0, 1]$ | Set overlap (tokens, features) |

**Practical note:** For normalized vectors ($\|\mathbf{u}\| = \|\mathbf{v}\| = 1$), cosine similarity = dot product, and minimizing Euclidean distance is equivalent to maximizing dot product. Most embedding models produce normalized vectors, making these metrics interchangeable.
