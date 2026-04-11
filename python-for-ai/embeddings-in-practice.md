# Embeddings in Practice

Generating, storing, searching, and visualizing vector embeddings — the workhorse representation of modern AI.

## Generating Embeddings

### Option 1: API-Based (OpenAI, Voyage, Cohere)

```python
from openai import OpenAI

client = OpenAI()

def embed_texts(texts, model="text-embedding-3-small"):
    """Embed a batch of texts. Handles batching automatically."""
    response = client.embeddings.create(
        model=model,
        input=texts,
        dimensions=512   # Optional: use Matryoshka shortening
    )
    return [item.embedding for item in response.data]

embeddings = embed_texts(["Hello world", "Goodbye world"])
```

### Option 2: Local Models (sentence-transformers)

```python
from sentence_transformers import SentenceTransformer

# Load a model (first time downloads ~100-500MB)
model = SentenceTransformer("BAAI/bge-small-en-v1.5")

# Encode
texts = ["Hello world", "Goodbye world", "Machine learning is fun"]
embeddings = model.encode(texts, normalize_embeddings=True)
# → numpy array, shape (3, 384)

# Batch processing with progress bar
embeddings = model.encode(
    large_text_list,
    batch_size=64,
    show_progress_bar=True,
    convert_to_tensor=True,  # PyTorch tensors
    device="cuda"
)
```

### Option 3: Raw Hugging Face

```python
from transformers import AutoTokenizer, AutoModel
import torch
import torch.nn.functional as F

tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
model = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5").to("cuda")
model.eval()

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output.last_hidden_state
    input_mask = attention_mask.unsqueeze(-1).float()
    return (token_embeddings * input_mask).sum(1) / input_mask.sum(1).clamp(min=1e-9)

def embed(texts, batch_size=32):
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        encoded = tokenizer(batch, padding=True, truncation=True,
                            max_length=512, return_tensors="pt").to("cuda")
        with torch.no_grad():
            outputs = model(**encoded)
        emb = mean_pooling(outputs, encoded["attention_mask"])
        emb = F.normalize(emb, p=2, dim=1)
        all_embeddings.append(emb.cpu())
    return torch.cat(all_embeddings).numpy()
```

## Model Selection

| Model | Dimensions | Context | Use Case |
|-------|-----------|---------|----------|
| `text-embedding-3-small` (OpenAI) | 1536 (shortenable) | 8192 | General purpose, cost-effective |
| `text-embedding-3-large` (OpenAI) | 3072 (shortenable) | 8192 | Highest quality |
| `voyage-3` (Voyage AI) | 1024 | 16000 | Long context, code |
| `embed-v3` (Cohere) | 1024 | 512 | Multilingual |
| `BAAI/bge-small-en-v1.5` | 384 | 512 | Fast local, English |
| `BAAI/bge-large-en-v1.5` | 1024 | 512 | Quality local, English |
| `intfloat/e5-large-v2` | 1024 | 512 | Strong local, English |
| `nomic-embed-text-v1.5` | 768 | 8192 | Long context, open-source |
| `jinaai/jina-embeddings-v3` | 1024 | 8192 | Open-source, task-specific |

**Tip:** Check the MTEB leaderboard at https://huggingface.co/spaces/mteb/leaderboard for current rankings.

## Similarity Search

### Manual (NumPy)

```python
import numpy as np

def cosine_similarity(a, b):
    """Single pair similarity."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def pairwise_similarity(query_emb, corpus_embs):
    """Query against a corpus (assumes normalized)."""
    # Normalize query
    query_norm = query_emb / np.linalg.norm(query_emb)
    # Normalize corpus
    corpus_norms = corpus_embs / np.linalg.norm(corpus_embs, axis=1, keepdims=True)
    # Dot product
    return corpus_norms @ query_norm

def top_k(query_emb, corpus_embs, corpus_docs, k=5):
    similarities = pairwise_similarity(query_emb, corpus_embs)
    top_indices = np.argsort(similarities)[::-1][:k]
    return [(corpus_docs[i], similarities[i]) for i in top_indices]

query = embed(["How do neural networks learn?"])[0]
results = top_k(query, corpus_embeddings, corpus_docs, k=5)
```

### With FAISS (for 10K+ vectors)

```python
import faiss
import numpy as np

# Assume embeddings are normalized
embeddings = embeddings.astype("float32")
dim = embeddings.shape[1]

# Exact search (flat index)
index = faiss.IndexFlatIP(dim)   # Inner product (= cosine for normalized)
index.add(embeddings)

# Search
query = query_emb.astype("float32").reshape(1, -1)
distances, indices = index.search(query, k=5)

# Approximate search (HNSW) — for large collections
index = faiss.IndexHNSWFlat(dim, 32)   # 32 = M parameter
index.hnsw.efConstruction = 200
index.add(embeddings)
index.hnsw.efSearch = 64
distances, indices = index.search(query, k=5)

# Save/load
faiss.write_index(index, "my_index.faiss")
index = faiss.read_index("my_index.faiss")
```

### With ChromaDB (simple local vector DB)

```python
import chromadb

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(
    name="docs",
    metadata={"hnsw:space": "cosine"}
)

# Add documents (Chroma embeds automatically or accepts pre-computed embeddings)
collection.add(
    documents=["First document", "Second document", "Third document"],
    metadatas=[{"source": "doc1"}, {"source": "doc2"}, {"source": "doc3"}],
    ids=["id1", "id2", "id3"]
)

# Query
results = collection.query(
    query_texts=["Tell me about the first document"],
    n_results=2,
    where={"source": "doc1"}   # Metadata filtering
)
# results["documents"], results["distances"], results["metadatas"]

# Pre-computed embeddings
collection.add(
    embeddings=embeddings.tolist(),
    documents=texts,
    ids=[f"id{i}" for i in range(len(texts))]
)
```

## Visualization

### t-SNE (small datasets)

```python
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

# Reduce to 2D
tsne = TSNE(n_components=2, perplexity=30, random_state=42)
embeddings_2d = tsne.fit_transform(embeddings)

# Plot with labels
plt.figure(figsize=(10, 8))
scatter = plt.scatter(
    embeddings_2d[:, 0],
    embeddings_2d[:, 1],
    c=labels,
    cmap="tab10",
    alpha=0.6
)
plt.colorbar(scatter)
plt.title("t-SNE of Embeddings")
plt.show()
```

### UMAP (faster, better at preserving structure)

```python
import umap

reducer = umap.UMAP(
    n_components=2,
    n_neighbors=15,
    min_dist=0.1,
    metric="cosine",
    random_state=42
)
embeddings_2d = reducer.fit_transform(embeddings)
```

### Interactive Visualization (Plotly)

```python
import plotly.express as px
import pandas as pd

df_plot = pd.DataFrame({
    "x": embeddings_2d[:, 0],
    "y": embeddings_2d[:, 1],
    "label": labels,
    "text": texts[:200],   # Hover text
})

fig = px.scatter(
    df_plot, x="x", y="y", color="label",
    hover_data=["text"],
    title="Embedding Space"
)
fig.show()
```

### t-SNE vs UMAP vs PCA

| Method | Speed | Preserves | Best For |
|--------|-------|-----------|----------|
| **PCA** | Fast | Linear global structure | Sanity checks, ML preprocessing |
| **t-SNE** | Slow | Local clusters | Visualization, < 10K points |
| **UMAP** | Medium | Both local and global | Visualization, 10K-1M points |

## Clustering Embeddings

```python
from sklearn.cluster import KMeans, HDBSCAN

# K-Means (requires specifying k)
kmeans = KMeans(n_clusters=10, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(embeddings)

# HDBSCAN (discovers number of clusters, handles noise)
hdbscan = HDBSCAN(min_cluster_size=10, metric="euclidean")
cluster_labels = hdbscan.fit_predict(embeddings)
# -1 = noise (not in any cluster)

# BERTopic (topic modeling on embeddings)
from bertopic import BERTopic
topic_model = BERTopic(embedding_model=model)
topics, probs = topic_model.fit_transform(texts)
topic_model.get_topic_info()
```

## Caching and Persistence

```python
import hashlib
import json
from pathlib import Path

class EmbeddingCache:
    def __init__(self, cache_dir="./emb_cache", model_name="bge-small"):
        self.cache_dir = Path(cache_dir) / model_name
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _key(self, text):
        return hashlib.sha256(text.encode()).hexdigest()

    def get(self, text):
        path = self.cache_dir / f"{self._key(text)}.npy"
        if path.exists():
            return np.load(path)
        return None

    def set(self, text, embedding):
        path = self.cache_dir / f"{self._key(text)}.npy"
        np.save(path, embedding)

    def embed_cached(self, texts, embed_fn):
        results = []
        to_compute = []
        to_compute_idx = []
        for i, text in enumerate(texts):
            cached = self.get(text)
            if cached is not None:
                results.append((i, cached))
            else:
                to_compute.append(text)
                to_compute_idx.append(i)

        if to_compute:
            new_embeddings = embed_fn(to_compute)
            for idx, text, emb in zip(to_compute_idx, to_compute, new_embeddings):
                self.set(text, emb)
                results.append((idx, emb))

        results.sort(key=lambda x: x[0])
        return np.array([r[1] for r in results])
```

## Common Pitfalls

| Pitfall | Symptom | Fix |
|---------|---------|-----|
| Mixing models | Similarities look random | Always use the same model for query and corpus |
| Forgetting to normalize | Dot product gives weird results | Normalize embeddings or use cosine |
| Wrong distance metric | Poor retrieval quality | Cosine for normalized, L2 for unnormalized |
| Not using batch encoding | Very slow | Always batch (batch_size=32-128) |
| CPU tensors on GPU pipeline | Slow inference | Move model to GPU, use `.cuda()` |
| No truncation | OOM or errors | Set `max_length` and `truncation=True` |
