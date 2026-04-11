# Vectors and Spaces

The foundational objects and structures of linear algebra — what vectors are, how they combine, and the spaces they inhabit.

## Vectors

A vector is an ordered list of numbers. In AI, vectors represent everything: words, images, user preferences, model parameters.

### Notation and Representations

| Representation | Example | Context |
|---------------|---------|---------|
| Column vector | $\mathbf{v} = [3, 1, 4]^T$ | Default in linear algebra and ML |
| Row vector | $\mathbf{v}^T = [3, 1, 4]$ | Used when multiplying on the left |
| Component form | $v_i$ for the $i$-th element | Indexing into embeddings |
| Geometric | Arrow in space with direction and magnitude | Intuition building |

### Vectors in AI

| AI Concept | Vector Representation |
|------------|----------------------|
| Word embedding | 768-dimensional vector (BERT) or 1536-d (OpenAI) |
| Image patch | Flattened pixel values or CNN feature vector |
| Model parameters | All weights as one giant vector (billions of elements) |
| Gradient | Same shape as parameters; points toward steepest ascent |
| Hidden state | Activation vector at a given layer |

## Vector Operations

### Addition and Scalar Multiplication

- **Addition:** $\mathbf{u} + \mathbf{v} = [u_1 + v_1, u_2 + v_2, \ldots]$ — component-wise
- **Scalar multiplication:** $c\mathbf{v} = [cv_1, cv_2, \ldots]$ — scales magnitude

These two operations define the entire structure of a vector space.

### Linear Combination

A sum of scaled vectors:

$$\mathbf{w} = c_1\mathbf{v}_1 + c_2\mathbf{v}_2 + \cdots + c_k\mathbf{v}_k$$

**AI connection:** A neural network layer computes a linear combination of inputs (plus bias), then applies a nonlinearity. The weights $c_i$ are learned during training.

## Linear Independence

Vectors $\mathbf{v}_1, \ldots, \mathbf{v}_k$ are **linearly independent** if no vector can be written as a linear combination of the others. Equivalently, the only solution to $c_1\mathbf{v}_1 + \cdots + c_k\mathbf{v}_k = \mathbf{0}$ is $c_1 = \cdots = c_k = 0$.

**Intuition:** Linearly independent vectors each contribute unique "information." Dependent vectors are redundant.

**AI connection:** 
- Embedding dimensions should ideally capture independent features
- PCA removes linear dependencies by projecting onto principal components
- Rank-deficient weight matrices indicate redundancy (motivates LoRA)

## Span

The **span** of a set of vectors is the set of all possible linear combinations of those vectors.

$$\text{span}(\mathbf{v}_1, \ldots, \mathbf{v}_k) = \{c_1\mathbf{v}_1 + \cdots + c_k\mathbf{v}_k \mid c_i \in \mathbb{R}\}$$

If vectors span $\mathbb{R}^n$, you can represent any $n$-dimensional vector using them.

## Basis

A **basis** for a vector space is a set of vectors that is:
1. Linearly independent (no redundancy)
2. Spans the entire space (complete coverage)

The number of vectors in a basis is the **dimension** of the space.

**Standard basis for $\mathbb{R}^3$:** $\mathbf{e}_1 = [1,0,0]$, $\mathbf{e}_2 = [0,1,0]$, $\mathbf{e}_3 = [0,0,1]$

**AI connection:** Choosing a different basis = changing the coordinate system. PCA finds the basis that aligns with the directions of maximum variance. Embedding spaces use learned bases.

## Vector Spaces

A **vector space** $V$ over $\mathbb{R}$ is a set of vectors closed under addition and scalar multiplication, satisfying:

| Axiom | Meaning |
|-------|---------|
| Closure (addition) | $\mathbf{u} + \mathbf{v} \in V$ |
| Closure (scalar mult.) | $c\mathbf{v} \in V$ |
| Commutativity | $\mathbf{u} + \mathbf{v} = \mathbf{v} + \mathbf{u}$ |
| Associativity | $(\mathbf{u} + \mathbf{v}) + \mathbf{w} = \mathbf{u} + (\mathbf{v} + \mathbf{w})$ |
| Zero vector | There exists $\mathbf{0}$ such that $\mathbf{v} + \mathbf{0} = \mathbf{v}$ |
| Additive inverse | For each $\mathbf{v}$, there exists $-\mathbf{v}$ |
| Distributivity | $c(\mathbf{u} + \mathbf{v}) = c\mathbf{u} + c\mathbf{v}$ |

### Common Vector Spaces in AI

| Space | Description |
|-------|-------------|
| $\mathbb{R}^n$ | Standard $n$-dimensional real space; where embeddings live |
| Column space of $A$ | All possible outputs of a linear transformation |
| Null space of $A$ | All inputs that map to zero |
| Function spaces | Where neural network function approximators operate |

## Subspaces

A **subspace** is a subset of a vector space that is itself a vector space (closed under addition and scalar multiplication, contains the zero vector).

**Examples:**
- A plane through the origin in $\mathbb{R}^3$
- The set of all solutions to a homogeneous linear system $A\mathbf{x} = \mathbf{0}$

### The Four Fundamental Subspaces

For an $m \times n$ matrix $A$:

| Subspace | Definition | Dimension |
|----------|-----------|-----------|
| Column space $C(A)$ | All linear combinations of columns | $r$ (rank) |
| Row space $C(A^T)$ | All linear combinations of rows | $r$ |
| Null space $N(A)$ | Solutions to $A\mathbf{x} = \mathbf{0}$ | $n - r$ |
| Left null space $N(A^T)$ | Solutions to $A^T\mathbf{y} = \mathbf{0}$ | $m - r$ |

**AI connection:** The rank $r$ of a weight matrix tells you its "effective dimensionality." LoRA exploits the observation that weight updates during fine-tuning are low-rank (live in a small subspace).

## Change of Basis

If $B = [\mathbf{b}_1, \ldots, \mathbf{b}_n]$ is a new basis, the **change of basis matrix** converts coordinates between the standard basis and $B$:

$$[\mathbf{v}]_B = B^{-1}\mathbf{v}$$

**AI connection:**
- Attention heads operate in different subspaces (different bases) via the $W_Q$, $W_K$, $W_V$ projection matrices
- PCA = change of basis to eigenvector coordinates
- Positional encodings project position information into the embedding basis

## Dimensionality and the Curse of Dimensionality

As dimensions increase:
- The volume of a hypersphere relative to its bounding hypercube shrinks to zero
- Data points become equidistant (distances concentrate around the mean)
- More data is needed to maintain the same density

**AI implications:**
- High-dimensional embeddings (768, 1536, 3072) require large training sets
- Cosine similarity becomes more meaningful than Euclidean distance in high dimensions
- Dimensionality reduction (PCA, t-SNE, UMAP) projects to lower dimensions for visualization or efficiency
