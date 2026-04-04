# Linear Algebra for AI

The mathematical foundation behind neural networks, embeddings, attention mechanisms, and most AI operations.

## Why This Matters for AI

- **Embeddings** are vectors; similarity search is dot products and cosine similarity
- **Attention** is matrix multiplication (QK^T)
- **Neural networks** are chains of matrix multiplications + nonlinearities
- **Dimensionality reduction** (PCA, SVD) compresses data while preserving structure
- **Training** (backpropagation) is computing gradients through matrix operations

## Sub-topics to Cover

- [Vectors and Spaces](vectors-and-spaces.md) — vectors, basis, span, linear independence, vector spaces, subspaces
- [Matrices and Operations](matrices-and-operations.md) — matrix multiplication, transpose, inverse, rank, determinant
- [Dot Product and Similarity](dot-product-and-similarity.md) — dot product, cosine similarity, projections, orthogonality (directly connects to embeddings)
- [Eigenvalues and Eigenvectors](eigenvalues-and-eigenvectors.md) — decomposition, PCA, spectral methods
- [Matrix Decomposition](matrix-decomposition.md) — SVD, LU, QR, low-rank approximation (connects to LoRA)
- [Norms and Distances](norms-and-distances.md) — L1, L2, Frobenius norm, distance metrics

## AI Connections

| Linear Algebra Concept | AI Application |
|------------------------|----------------|
| Dot product | Attention scores, cosine similarity |
| Matrix multiplication | Every layer in a neural network |
| SVD / low-rank | LoRA fine-tuning, compression |
| Eigendecomposition | PCA, spectral clustering |
| Norms | Regularization (L1/L2), gradient clipping |
| Projections | Positional encodings, multi-head attention |
