# NumPy Essentials

The foundation of numerical Python — arrays, broadcasting, and the linear algebra operations that underlie everything in AI.

## Why NumPy

NumPy is the bedrock of the Python scientific ecosystem. PyTorch, TensorFlow, scikit-learn, Pandas, and Polars all build on or interoperate with NumPy arrays. Understanding NumPy makes everything else click.

**Key insight:** NumPy operations run in compiled C/Fortran, not interpreted Python. A NumPy vector dot product is 100-1000x faster than a Python for-loop doing the same thing.

## ndarray Basics

### Creating Arrays

```python
import numpy as np

# From Python lists
a = np.array([1, 2, 3])                    # 1D: shape (3,)
A = np.array([[1, 2], [3, 4]])              # 2D: shape (2, 2)

# Common constructors
np.zeros((3, 4))                            # 3×4 matrix of zeros
np.ones((2, 3))                             # 2×3 matrix of ones
np.eye(3)                                   # 3×3 identity matrix
np.arange(0, 10, 2)                         # [0, 2, 4, 6, 8]
np.linspace(0, 1, 5)                        # [0, 0.25, 0.5, 0.75, 1.0]
np.full((2, 3), 7)                          # 2×3 filled with 7
np.empty((2, 3))                            # 2×3 uninitialized (fast)
```

### Key Attributes

| Attribute | Meaning | Example |
|-----------|---------|---------|
| `a.shape` | Dimensions | `(3, 4)` for a 3×4 matrix |
| `a.ndim` | Number of dimensions | `2` |
| `a.dtype` | Data type | `float64`, `int32`, `float32` |
| `a.size` | Total elements | `12` |
| `a.nbytes` | Memory usage | `96` (12 × 8 bytes for float64) |

### Data Types That Matter for AI

| dtype | Bytes | Use |
|-------|-------|-----|
| `float64` | 8 | Default; excessive for most ML |
| `float32` | 4 | Standard for training |
| `float16` | 2 | Mixed precision training |
| `bfloat16` | 2 | Preferred for Transformers (better dynamic range) |
| `int8` | 1 | Quantized inference |

```python
# Always specify dtype for ML work
weights = np.random.randn(768, 768).astype(np.float32)
```

## Indexing and Slicing

```python
A = np.arange(12).reshape(3, 4)
# array([[ 0,  1,  2,  3],
#        [ 4,  5,  6,  7],
#        [ 8,  9, 10, 11]])

A[0, :]        # First row: [0, 1, 2, 3]
A[:, 1]        # Second column: [1, 5, 9]
A[1:, :2]      # Rows 1+, first 2 cols: [[4, 5], [8, 9]]
A[A > 5]       # Boolean indexing: [6, 7, 8, 9, 10, 11]

# Fancy indexing (integer array)
idx = np.array([0, 2])
A[idx]         # Rows 0 and 2

# IMPORTANT: Slices are views (no copy), fancy indexing creates copies
view = A[1:]       # Shares memory with A
copy = A[[1, 2]]   # New memory allocation
```

### Reshaping

```python
a = np.arange(12)

a.reshape(3, 4)        # 3×4 matrix
a.reshape(3, -1)       # -1 infers the dimension: same as (3, 4)
a.reshape(-1, 1)       # Column vector: shape (12, 1)
a.flatten()            # 1D copy
a.ravel()              # 1D view (when possible)

# Adding dimensions (common for batch/channel dims)
a[np.newaxis, :]       # (1, 12) — add batch dim
a[:, np.newaxis]       # (12, 1) — add feature dim
np.expand_dims(a, 0)   # Same as np.newaxis at axis 0
```

## Broadcasting

NumPy's most powerful (and confusing) feature. Allows operations on arrays with different shapes.

### Rules

1. If arrays have different ndim, prepend 1s to the smaller shape
2. Dimensions are compatible if they're equal or one of them is 1
3. Arrays are broadcast along dimensions of size 1

### Examples

```python
# Scalar + array: scalar broadcasts to every element
np.array([1, 2, 3]) + 10
# → [11, 12, 13]

# Column vector + row vector: outer product-like expansion
col = np.array([[1], [2], [3]])    # shape (3, 1)
row = np.array([10, 20, 30])       # shape (3,) → treated as (1, 3)
col + row
# → [[11, 21, 31],
#     [12, 22, 32],
#     [13, 23, 33]]

# Common AI use: subtract mean per feature (centering)
X = np.random.randn(100, 768)      # 100 samples, 768 features
mean = X.mean(axis=0)               # shape (768,)
X_centered = X - mean               # broadcasts (100, 768) - (768,)

# Normalize embeddings to unit length
norms = np.linalg.norm(X, axis=1, keepdims=True)  # (100, 1)
X_normed = X / norms                                # broadcasts
```

### Common Broadcasting Patterns for AI

| Pattern | Shapes | Use Case |
|---------|--------|----------|
| Scalar op | `(m, n)` op `()` | Learning rate multiplication |
| Row broadcast | `(m, n)` op `(n,)` | Subtract feature means, add bias |
| Column broadcast | `(m, n)` op `(m, 1)` | Per-sample scaling |
| Outer product | `(m, 1)` op `(1, n)` | Attention-like pairwise operations |

## Linear Algebra Operations

```python
# Dot product
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
np.dot(a, b)         # 32 — same as a @ b for 1D

# Matrix multiplication
A = np.random.randn(3, 4)
B = np.random.randn(4, 5)
C = A @ B            # (3, 5) — preferred syntax
C = np.matmul(A, B)  # Same thing
C = np.dot(A, B)     # Same for 2D (but @ is clearer)

# Batched matrix multiplication
batch_A = np.random.randn(32, 3, 4)   # batch of 32 matrices
batch_B = np.random.randn(32, 4, 5)
batch_C = batch_A @ batch_B            # (32, 3, 5) — each pair multiplied

# Transpose
A.T                   # Transpose
A.transpose(1, 0)     # Explicit axis order (same for 2D)

# Norms
np.linalg.norm(a)              # L2 norm (default)
np.linalg.norm(a, ord=1)       # L1 norm
np.linalg.norm(A, 'fro')       # Frobenius norm

# Decompositions
U, S, Vt = np.linalg.svd(A)                # Full SVD
U, S, Vt = np.linalg.svd(A, full_matrices=False)  # Economy SVD
eigenvalues, eigenvectors = np.linalg.eigh(symmetric_matrix)

# Solving linear systems
x = np.linalg.solve(A_square, b)   # Solves Ax = b (faster than inv)
A_inv = np.linalg.inv(A_square)    # Explicit inverse (avoid when possible)

# Determinant and rank
np.linalg.det(A_square)
np.linalg.matrix_rank(A)
```

### Cosine Similarity (Manual)

```python
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# Batch cosine similarity: all pairs between two sets of vectors
def pairwise_cosine(X, Y):
    """X: (m, d), Y: (n, d) → (m, n) similarity matrix"""
    X_norm = X / np.linalg.norm(X, axis=1, keepdims=True)
    Y_norm = Y / np.linalg.norm(Y, axis=1, keepdims=True)
    return X_norm @ Y_norm.T
```

## Random Number Generation

```python
rng = np.random.default_rng(seed=42)   # Modern API (preferred)

# Distributions used in AI
rng.standard_normal((768, 768))         # Standard normal (0, 1)
rng.normal(0, 0.02, (768, 768))         # Custom mean/std (weight init)
rng.uniform(0, 1, (100,))              # Uniform [0, 1)
rng.integers(0, 100, (50,))            # Random integers

# Xavier/Glorot initialization
fan_in, fan_out = 768, 768
std = np.sqrt(2.0 / (fan_in + fan_out))
W = rng.normal(0, std, (fan_in, fan_out)).astype(np.float32)

# He initialization (for ReLU)
std = np.sqrt(2.0 / fan_in)
W = rng.normal(0, std, (fan_in, fan_out)).astype(np.float32)

# Shuffling and sampling
rng.shuffle(data)                       # In-place shuffle
rng.permutation(100)                    # Shuffled indices
rng.choice(data, size=32, replace=False)  # Random sample (mini-batch)
```

## Performance Patterns

### Vectorize, Don't Loop

```python
# BAD: Python loop
result = np.zeros(len(a))
for i in range(len(a)):
    result[i] = a[i] * b[i]

# GOOD: Vectorized
result = a * b
```

### Avoid Unnecessary Copies

```python
# BAD: Creates intermediate arrays
result = np.sqrt(np.sum(np.square(X - Y), axis=1))

# BETTER: In-place operations where possible
diff = X - Y
np.square(diff, out=diff)
result = np.sqrt(np.sum(diff, axis=1))
```

### Use einsum for Complex Operations

```python
# Einstein summation — flexible and often fast
# Matrix multiply
np.einsum('ij,jk->ik', A, B)

# Batch matrix multiply
np.einsum('bij,bjk->bik', batch_A, batch_B)

# Dot product of corresponding rows
np.einsum('ij,ij->i', X, Y)

# Trace
np.einsum('ii->', A)

# Outer product
np.einsum('i,j->ij', a, b)
```

## NumPy ↔ Other Libraries

```python
# NumPy ↔ PyTorch
import torch
tensor = torch.from_numpy(array)      # Shares memory!
array = tensor.numpy()                 # Shares memory (CPU only)
array = tensor.detach().cpu().numpy()  # Safe conversion from GPU

# NumPy ↔ Pandas
import pandas as pd
df = pd.DataFrame(array, columns=['a', 'b', 'c'])
array = df.values                      # or df.to_numpy()

# NumPy ↔ Polars
import polars as pl
array = df_polars.to_numpy()
```
