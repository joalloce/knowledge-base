# Linear Algebra for AI

The mathematical foundation behind neural networks, embeddings, attention mechanisms, and most AI operations.

## Why This Matters for AI

- **Embeddings** are vectors; similarity search is dot products and cosine similarity
- **Attention** is matrix multiplication (QK^T)
- **Neural networks** are chains of matrix multiplications + nonlinearities
- **Dimensionality reduction** (PCA, SVD) compresses data while preserving structure
- **Training** (backpropagation) is computing gradients through matrix operations

## Sub-Topics

| File | Description |
|------|-------------|
| `vectors-and-spaces.md` | Vectors, basis, span, linear independence, vector spaces, subspaces, change of basis |
| `matrices-and-operations.md` | Matrix multiplication, transpose, inverse, rank, determinant, trace, special matrices |
| `dot-product-and-similarity.md` | Dot product, cosine similarity, projections, orthogonality, similarity metrics |
| `eigenvalues-and-eigenvectors.md` | Eigendecomposition, PCA, spectral methods, eigenvalues in training |
| `matrix-decomposition.md` | SVD, LU, QR, Cholesky, NMF, low-rank approximation, LoRA |
| `norms-and-distances.md` | L1/L2/L∞ norms, Frobenius/spectral norms, distance metrics, regularization, gradient clipping |

## AI Connections

| Linear Algebra Concept | AI Application |
|------------------------|----------------|
| Dot product | Attention scores, cosine similarity |
| Matrix multiplication | Every layer in a neural network |
| SVD / low-rank | LoRA fine-tuning, compression |
| Eigendecomposition | PCA, spectral clustering |
| Norms | Regularization (L1/L2), gradient clipping |
| Projections | Positional encodings, multi-head attention |
