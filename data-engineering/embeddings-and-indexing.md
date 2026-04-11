# Embeddings and Indexing

The data engineering behind vector search — chunking documents, generating embeddings, building and maintaining vector indexes, and keeping them fresh.

## The Embedding Pipeline

The end-to-end flow from raw documents to searchable vectors:

```
Raw Documents → Parsing → Chunking → Embedding → Indexing → Serving
      ↓            ↓          ↓           ↓           ↓         ↓
  PDFs, HTML    Extract    Split into   Vectorize   Store in   Low-latency
  Markdown      clean      semantic     via model   vector DB  retrieval
  Code, etc.    text       units                    or index
```

Each stage has engineering tradeoffs that directly affect retrieval quality.

## Document Parsing

Before chunking, you need clean text from diverse source formats.

| Format | Parsing Tools | Challenges |
|--------|--------------|------------|
| PDF | PyMuPDF, pdfplumber, Unstructured, Amazon Textract | Tables, multi-column layouts, scanned images |
| HTML | BeautifulSoup, Trafilatura, readability-lxml | Boilerplate removal, nav/footer noise |
| DOCX/PPTX | python-docx, python-pptx, Unstructured | Embedded images, complex formatting |
| Markdown | Standard parsers | Code blocks, metadata frontmatter |
| Code | Tree-sitter, language-specific parsers | Preserving semantic structure (functions, classes) |

**Unstructured.io** is a popular open-source library that provides a unified API for parsing 25+ document types into structured elements (Title, NarrativeText, Table, ListItem, etc.).

## Chunking Strategies

Chunking determines the retrieval unit. Too large = diluted relevance. Too small = lost context.

### Basic Strategies

| Strategy | Description | Pros | Cons |
|----------|-------------|------|------|
| **Fixed-size** | Split every N tokens/characters | Simple, predictable | Cuts mid-sentence/paragraph |
| **Fixed-size + overlap** | N tokens with M token overlap | Preserves boundary context | Redundant storage |
| **Sentence-based** | Split on sentence boundaries | Linguistically coherent | Variable chunk sizes |
| **Paragraph-based** | Split on paragraph/section breaks | Preserves topical units | Some paragraphs too long/short |

### Advanced Strategies

| Strategy | Description | When to Use |
|----------|-------------|-------------|
| **Recursive character splitting** | Try splitting by `\n\n`, then `\n`, then sentence, then word | General-purpose; LangChain default |
| **Semantic chunking** | Compute embeddings per sentence; split where similarity drops | High-quality retrieval needs |
| **Document-structure-aware** | Use headings, sections, and document hierarchy | Structured documents (docs, specs) |
| **Code-aware** | Split by functions, classes, or logical blocks (via AST/tree-sitter) | Code repositories |
| **Agentic chunking** | Use an LLM to decide chunk boundaries | Highest quality; highest cost |

### Chunk Size Guidelines

| Embedding Model | Recommended Chunk Size | Max Context |
|-----------------|----------------------|-------------|
| OpenAI text-embedding-3-small/large | 256-512 tokens | 8,191 tokens |
| Cohere embed-v3 | 256-512 tokens | 512 tokens |
| BGE / GTE family | 256-512 tokens | 8,192 tokens |
| Voyage AI | 256-512 tokens | 16,000 tokens |
| Jina embeddings v3 | 256-1024 tokens | 8,192 tokens |

**Empirical finding:** 256-512 tokens performs well for most retrieval tasks. Larger chunks (1024+) can help for questions requiring more context but reduce precision.

### Metadata Enrichment

Attach metadata to each chunk to enable filtered search and improve context:

| Metadata | Purpose |
|----------|---------|
| `source_url` / `file_path` | Attribution and deduplication |
| `document_title` | Contextualizes the chunk |
| `section_heading` | Narrows retrieval scope |
| `page_number` | Citation support |
| `created_at` / `updated_at` | Freshness filtering |
| `document_type` | Filter by content type |
| Custom tags | Domain-specific filtering |

### Contextual Retrieval

A technique where each chunk is prepended with a short LLM-generated summary of the document and section context before embedding. This helps the embedding capture the chunk's meaning within the broader document, improving retrieval accuracy significantly (reported ~49% reduction in retrieval failures when combined with BM25 hybrid search).

## Embedding Models

### Model Selection

| Model | Provider | Dimensions | Context | Strengths |
|-------|----------|-----------|---------|-----------|
| text-embedding-3-large | OpenAI | 3072 (or less via shortening) | 8,191 tokens | Strong general performance; dimension reduction |
| text-embedding-3-small | OpenAI | 1536 (or less) | 8,191 tokens | Cost-effective; good quality |
| embed-v3 | Cohere | 1024 | 512 tokens | Multilingual; compression support |
| BGE-large-en-v1.5 | BAAI | 1024 | 512 tokens | Open-source; strong English retrieval |
| GTE-large | Alibaba | 1024 | 8,192 tokens | Open-source; long context |
| voyage-3 | Voyage AI | 1024 | 16,000 tokens | Code retrieval specialist; long context |
| jina-embeddings-v3 | Jina AI | 1024 | 8,192 tokens | Open-source; task-specific LoRA adapters |
| nomic-embed-text-v1.5 | Nomic | 768 | 8,192 tokens | Open-source; Matryoshka dimensions |

### Embedding Pipeline Engineering

**Batching:** Always batch embedding requests. API providers and local models are significantly faster with batches of 32-256 inputs vs one at a time.

**Rate limiting:** Implement exponential backoff for API-based models. Track tokens-per-minute and requests-per-minute limits.

**Caching:** Store computed embeddings alongside their content hashes. If content hasn't changed, skip re-embedding.

**Local vs API trade-offs:**

| Factor | API (OpenAI, Cohere, Voyage) | Local (sentence-transformers, Ollama) |
|--------|------------------------------|--------------------------------------|
| Latency | Network round-trip | Local inference |
| Cost | Per-token pricing | GPU/CPU cost |
| Privacy | Data leaves your infra | Data stays local |
| Scalability | Provider handles scaling | You manage GPU fleet |
| Model updates | Provider controls | You control version |

## Vector Index Types

### Flat (Brute-Force)

Compares the query vector against every stored vector. Perfect recall but O(n) search time.

**Use when:** Dataset < 50K vectors, or as a baseline for evaluation.

### IVF (Inverted File Index)

Clusters vectors using k-means, then searches only the nearest clusters.

- **nlist** — number of clusters (typically sqrt(n) to 4*sqrt(n))
- **nprobe** — number of clusters to search (higher = better recall, slower)
- **Trade-off:** nprobe/nlist ratio controls recall vs speed

### HNSW (Hierarchical Navigable Small World)

A graph-based index where each vector is a node connected to nearby vectors across multiple layers.

- **M** — max connections per node (higher = better recall, more memory)
- **ef_construction** — search width during build (higher = better graph, slower build)
- **ef_search** — search width during query (higher = better recall, slower query)
- **Trade-off:** Best recall/speed ratio for most use cases; higher memory usage

### Product Quantization (PQ)

Compresses vectors by splitting into subvectors and quantizing each to a codebook entry. Reduces memory 4-16x with moderate recall loss.

Often combined with IVF: **IVF-PQ** clusters first, then quantizes within clusters.

### Scalar Quantization (SQ)

Simpler compression: reduce float32 to int8. 4x memory reduction with minimal recall loss. Supported natively by many vector databases.

### Index Selection Guide

| Scenario | Recommended Index |
|----------|-------------------|
| < 50K vectors | Flat (brute-force) |
| 50K - 1M vectors, RAM available | HNSW |
| 1M - 100M vectors | HNSW with SQ/PQ, or IVF-PQ |
| > 100M vectors, cost-sensitive | IVF-PQ with disk-based storage |
| Maximum recall required | HNSW with high M and ef_search |

## Vector Databases

### Comparison

| Database | Type | Index Types | Strengths |
|----------|------|-------------|-----------|
| **Pinecone** | Managed SaaS | Proprietary | Zero-ops; serverless tier; metadata filtering |
| **Weaviate** | Open-source + Cloud | HNSW | GraphQL API; modules for vectorization; hybrid search |
| **Qdrant** | Open-source + Cloud | HNSW | Rust-based; fast; rich filtering; payload indexing |
| **Milvus / Zilliz** | Open-source + Cloud | IVF, HNSW, DiskANN | Scalable distributed architecture; GPU support |
| **ChromaDB** | Open-source | HNSW (hnswlib) | Simple API; good for prototyping; embedded mode |
| **pgvector** | PostgreSQL extension | IVF, HNSW | Leverage existing Postgres infrastructure |
| **Elasticsearch** | Search engine | HNSW | Combine vector search with traditional text search |
| **LanceDB** | Open-source | IVF-PQ, Flat | Embedded; serverless; built on Lance format |

### Hybrid Search

Combining dense vector search with sparse keyword search (BM25) for better retrieval.

**Why hybrid?**
- Dense search captures semantic similarity ("car" matches "automobile")
- Sparse search captures exact matches (product IDs, technical terms, proper nouns)
- Combined: best of both worlds

**Fusion methods:**

| Method | Description |
|--------|-------------|
| **Reciprocal Rank Fusion (RRF)** | Combine rankings: score = sum(1 / (k + rank_i)). Simple, effective, no training required |
| **Linear combination** | weighted_score = α * dense_score + (1-α) * sparse_score. Requires tuning α |
| **Cross-encoder reranking** | Use a cross-encoder model to rerank the union of dense + sparse results. Best quality, highest latency |

## Incremental Updates

Keeping vector indexes fresh as source data changes.

### Update Strategies

| Strategy | Description | When to Use |
|----------|-------------|-------------|
| **Full rebuild** | Re-embed and re-index everything | Small datasets, weekly/monthly refresh |
| **Append-only** | Add new vectors, never update | Immutable data (logs, events) |
| **Upsert** | Insert or update by document ID | Mutable documents; most common |
| **CDC-driven** | Stream changes from source DB via Debezium/CDC | Near-real-time sync with source of truth |
| **Diff-based** | Compare content hashes; re-embed only changed documents | Efficient for large but slowly-changing corpora |

### Content Hashing for Change Detection

```
For each document:
  1. Compute hash of current content (SHA-256 of text)
  2. Compare with stored hash
  3. If different: re-chunk, re-embed, upsert vectors, update hash
  4. If same: skip
```

This avoids unnecessary re-embedding, which is the most expensive step.

### Handling Deletions

Vector databases don't automatically know when a source document is deleted. Strategies:

| Approach | Description |
|----------|-------------|
| **Tombstone sweep** | Periodically compare vector store IDs against source; delete orphans |
| **TTL (Time-to-Live)** | Vectors expire after a set period; re-ingestion keeps them alive |
| **Source-of-truth sync** | CDC stream includes DELETE events; process them |

## Operational Concerns

### Monitoring

| Metric | Why It Matters |
|--------|---------------|
| **Index size** | Memory and cost planning |
| **Query latency (p50, p95, p99)** | User experience |
| **Recall** | Retrieval quality (measure against a golden test set) |
| **Throughput (QPS)** | Capacity planning |
| **Embedding pipeline lag** | Freshness of the index |
| **Error rate** | Failed embeddings or upserts |

### Cost Optimization

| Technique | Savings |
|-----------|---------|
| Reduce embedding dimensions (Matryoshka, PCA) | 2-4x memory reduction |
| Scalar quantization (float32 → int8) | 4x memory reduction |
| Product quantization | 8-16x memory reduction |
| Tiered storage (hot/warm/cold) | Lower storage costs for rarely-queried data |
| Cache frequent queries | Reduce embedding + search compute |
| Batch embedding requests | Lower per-token API costs |
