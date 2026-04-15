# Vector Databases

Specialized databases for storing, indexing, and querying high-dimensional vectors — the backbone of semantic search and RAG systems.

## Why Vector Databases

Traditional databases search by exact match or keyword. Vector databases search by *similarity* — given a query vector, find the most similar vectors in the collection. This enables semantic search, recommendation, RAG retrieval, and deduplication.

## Database Comparison

| Database | Type | Hosting | Open Source | Filtering | Max Vectors |
|----------|------|---------|-------------|-----------|-------------|
| Pinecone | Managed | Cloud only | No | Metadata filtering | Billions |
| Weaviate | Self-hosted / Cloud | Both | Yes (BSL) | GraphQL + filters | Billions |
| ChromaDB | Embedded / Client-server | Local / self-hosted | Yes (Apache 2.0) | Metadata filtering | Millions |
| Qdrant | Self-hosted / Cloud | Both | Yes (Apache 2.0) | Rich payload filtering | Billions |
| Milvus | Self-hosted / Cloud (Zilliz) | Both | Yes (Apache 2.0) | Attribute filtering | Billions+ |
| pgvector | PostgreSQL extension | Wherever Postgres runs | Yes | Full SQL | Millions |
| FAISS | Library (not a DB) | In-process | Yes (MIT) | Manual | Billions |

## Indexing Algorithms

### HNSW (Hierarchical Navigable Small World)

The default for most vector databases. Builds a multi-layer graph where higher layers are sparser for fast navigation, lower layers are dense for accuracy.

| Parameter | Effect |
|-----------|--------|
| `M` (connections per node) | Higher = better recall, more memory |
| `ef_construction` | Higher = better index quality, slower build |
| `ef_search` | Higher = better recall at query time, slower search |

**Trade-offs**: High recall (>99%), fast search, but high memory usage (stores full vectors + graph). Best for datasets up to ~100M vectors on a single node.

### IVF (Inverted File Index)

Clusters vectors into partitions, searches only the nearest clusters at query time.

| Parameter | Effect |
|-----------|--------|
| `nlist` (clusters) | More = finer partitions |
| `nprobe` (clusters to search) | More = better recall, slower |

Often combined with **Product Quantization (PQ)** for compression: IVF-PQ gives 10-50x memory reduction at ~5% recall cost.

### Flat (Brute Force)

Exact nearest-neighbor search. Perfect recall, O(n) per query. Only viable for <100K vectors.

## Pinecone

Fully managed — no infrastructure to run. Create an index, upsert vectors, query.

### Key Features

- **Serverless**: pay per query, auto-scales
- **Namespaces**: logical partitions within an index
- **Sparse-dense vectors**: native hybrid search
- **Metadata filtering**: filter by attributes before or during search

### When to Choose

Best for: teams that don't want to manage infrastructure, fast prototyping, production workloads with variable load.

## Weaviate

Schema-aware vector database with built-in vectorization modules.

### Key Features

- **Modules**: built-in integrations with OpenAI, Cohere, Hugging Face for auto-vectorization
- **GraphQL API**: rich query language
- **Hybrid search**: BM25 + dense in a single query
- **Multi-tenancy**: native tenant isolation
- **Generative search**: LLM-powered answers over search results

### When to Choose

Best for: teams wanting built-in vectorization, hybrid search, or GraphQL-native queries.

## ChromaDB

Simple, embedded vector database. The "SQLite of vector databases."

### Key Features

- **Zero config**: `pip install chromadb` and go
- **In-process or client-server**: start embedded, scale to server mode
- **Collections**: logical grouping with per-collection embedding functions
- **Persistent storage**: local disk or cloud backends

### When to Choose

Best for: prototyping, small to medium datasets (<1M vectors), local development, notebooks.

## Qdrant

High-performance vector database with rich filtering capabilities.

### Key Features

- **Payload filtering**: complex filters on structured metadata during search
- **Quantization**: built-in scalar and product quantization for memory reduction
- **Sparse vectors**: native support for hybrid search
- **Multivector**: support for late interaction models like ColBERT
- **Rust-based**: high performance, low resource usage

### When to Choose

Best for: production deployments needing complex filtering, high performance, or ColBERT-style retrieval.

## Milvus / Zilliz

Distributed vector database designed for billion-scale deployments.

### Key Features

- **Distributed architecture**: separate storage and compute, horizontal scaling
- **Multiple index types**: HNSW, IVF, DiskANN, GPU indexes
- **Partition keys**: automatic data distribution
- **Zilliz Cloud**: managed version with serverless option

### When to Choose

Best for: billion-scale vector search, teams needing distributed architecture.

## pgvector

PostgreSQL extension that adds vector similarity search to your existing Postgres database.

### Key Features

- **Familiar**: standard SQL with `<->` (L2), `<=>` (cosine), `<#>` (inner product) operators
- **HNSW and IVF-Flat indexes**: configurable indexing
- **Transactions**: full ACID compliance, joins with relational data
- **No new infrastructure**: runs wherever Postgres runs

### When to Choose

Best for: teams already on Postgres who want vector search without a separate database, datasets <10M vectors.

## FAISS (Facebook AI Similarity Search)

Not a database — a library for efficient similarity search. Runs in-process.

### Key Features

- **GPU support**: massive speedup for batch operations
- **Index variety**: Flat, IVF, HNSW, PQ, and combinations
- **Training required**: some indexes (IVF, PQ) need a training step
- **No persistence by default**: save/load indexes manually

### When to Choose

Best for: high-performance batch search, research, custom pipelines, GPU-accelerated search.

## Selection Decision Tree

1. **< 100K vectors, prototyping?** → ChromaDB
2. **Already on Postgres?** → pgvector
3. **Don't want to manage infra?** → Pinecone
4. **Need complex filtering?** → Qdrant
5. **Need built-in vectorization?** → Weaviate
6. **Billion-scale distributed?** → Milvus
7. **In-process, max performance?** → FAISS
