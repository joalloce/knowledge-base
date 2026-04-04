# Retrieval & Knowledge Systems

A comprehensive reference covering the theory, landmark research, tooling, and practical considerations behind modern retrieval-augmented and knowledge-grounded AI systems.

---

## 1. Vector Embeddings

### Overview

Vector embeddings are dense, fixed-length numerical representations of data (text, images, audio, code, etc.) in a continuous high-dimensional space. The core idea is that semantically similar items are mapped to nearby points, enabling mathematical operations over meaning. Embeddings are the foundational primitive behind semantic search, retrieval-augmented generation, clustering, classification, and recommendation systems.

### How Embeddings Work

An embedding model is a neural network that takes a discrete input (a word, sentence, paragraph, or image) and produces a real-valued vector, typically ranging from 256 to 4096 dimensions. During training, the model learns to position items so that distance in embedding space correlates with semantic similarity. The training signal may come from:

- **Distributional co-occurrence** (Word2Vec, GloVe): words appearing in similar contexts receive similar vectors.
- **Contrastive learning** (modern sentence embedders): positive pairs (e.g., a query and its relevant passage) are pulled together while negative pairs are pushed apart.
- **Masked language modeling** (BERT-family): internal representations from pre-training capture rich semantic structure, which can be fine-tuned for embedding tasks.
- **Instruction tuning** (Instructor, E5-Mistral): the embedding model is conditioned on a task description, allowing a single model to produce embeddings tailored to different downstream uses.

### Word-Level Embeddings

#### Word2Vec (Mikolov et al., 2013)

- **Paper**: "Efficient Estimation of Word Representations in Vector Space" — Tomas Mikolov, Kai Chen, Greg Corrado, Jeffrey Dean (Google), 2013.
- **Key insight**: simple, shallow neural networks trained on massive corpora can learn word vectors that capture syntactic and semantic regularities. The famous analogy `king - man + woman ≈ queen` demonstrated that linear algebraic operations over embeddings encode relational meaning.
- **Two architectures**: Continuous Bag of Words (CBOW) predicts a target word from its context; Skip-gram predicts context words from a target word. Skip-gram with negative sampling (SGNS) became the dominant variant.
- **Impact**: Word2Vec made embeddings practical at scale and launched an entire subfield. It remains one of the most-cited papers in NLP.

#### GloVe (Pennington, Socher, Manning, 2014)

- **Paper**: "GloVe: Global Vectors for Word Representation" — Jeffrey Pennington, Richard Socher, Christopher Manning (Stanford), 2014.
- **Key insight**: instead of learning from local context windows (as in Word2Vec), GloVe factorizes the global word-word co-occurrence matrix. This combines the advantages of count-based methods (like LSA) with the learning-based approach of Word2Vec.
- **Result**: competitive or superior performance on analogy and similarity benchmarks, with more principled training dynamics.

#### FastText (Bojanowski et al., 2017)

- Extends Word2Vec by representing words as bags of character n-grams. This allows the model to generate embeddings for out-of-vocabulary words and improves performance on morphologically rich languages.

### Sentence and Document Embeddings

Word-level embeddings are insufficient for retrieval tasks that operate over sentences, paragraphs, or documents. Several approaches bridge this gap:

- **Average pooling**: take the mean of constituent word embeddings. Simple but loses word order and nuance.
- **Sentence-BERT (Reimers & Gurevych, 2019)**: fine-tunes BERT with siamese/triplet networks to produce sentence embeddings that can be compared with cosine similarity. This was a breakthrough for practical semantic search because raw BERT requires cross-encoding (processing query and document together), which is too slow for large-scale retrieval.
- **Contrastive pre-training** (SimCSE, 2021): uses contrastive learning with dropout-augmented positive pairs to improve sentence embeddings from both unsupervised and supervised signals.

### Modern Embedding Models Comparison

| Model | Provider | Dimensions | Max Tokens | MTEB Avg | Notes |
|---|---|---|---|---|---|
| **text-embedding-3-large** | OpenAI | 3072 (or truncated to 256/1536) | 8191 | ~64.6 | Matryoshka representation learning; variable dimensionality |
| **text-embedding-3-small** | OpenAI | 1536 | 8191 | ~62.3 | Cost-effective; good for many production use cases |
| **embed-v3** | Cohere | 1024 | 512 | ~64.5 | Compression-aware training; int8/binary quantization support |
| **BGE-large-en-v1.5** | BAAI | 1024 | 512 | ~64.2 | Open-source; strong baseline; instruction-following variant available |
| **BGE-M3** | BAAI | 1024 | 8192 | ~66+ | Multi-lingual, multi-granularity, multi-functionality (dense + sparse + ColBERT) |
| **E5-large-v2** | Microsoft | 1024 | 512 | ~62.0 | Trained with contrastive pre-training + fine-tuning |
| **E5-Mistral-7B-instruct** | Microsoft | 4096 | 32768 | ~66.6 | LLM-based embedder; strong across diverse tasks |
| **Instructor-large** | HKU-NLP | 768 | 512 | ~62.0 | Task-instruction conditioned; flexible for multiple use cases |
| **GTE-large** | Alibaba DAMO | 1024 | 8192 | ~63.1 | Multi-stage contrastive training |
| **Nomic-embed-text-v1.5** | Nomic AI | 768 | 8192 | ~62.3 | Open weights & data; Matryoshka support; long context |
| **Jina-embeddings-v2** | Jina AI | 768 | 8192 | ~60.4 | ALiBi position encoding for long contexts |

### Dimensionality

- **Typical ranges**: 256 to 4096 dimensions.
- **Trade-off**: higher dimensions capture more nuance but increase storage, memory, and computation costs. For many tasks, 768 or 1024 dimensions hit a strong cost-performance balance.
- **Matryoshka Representation Learning (MRL)**: a training technique (Kusupati et al., 2022) where embeddings are trained so that leading sub-dimensions remain useful. This lets you truncate from, say, 3072 to 256 dimensions at inference time with graceful degradation rather than catastrophic loss of quality. OpenAI's text-embedding-3 family uses this approach.
- **Quantization**: reducing floating-point precision (float32 to int8 or binary) can cut storage by 4-32x with modest accuracy loss. Cohere's embed-v3 is specifically trained for this.

### Distance Metrics

- **Cosine similarity**: measures the cosine of the angle between two vectors. Ranges from -1 (opposite) to 1 (identical direction). Insensitive to vector magnitude, making it the default choice for normalized embeddings.
- **Dot product (inner product)**: equivalent to cosine similarity when vectors are L2-normalized. Faster to compute than cosine similarity (no normalization step). Preferred by many vector databases for performance.
- **Euclidean distance (L2)**: measures straight-line distance. Sensitive to magnitude. Less commonly used for text embeddings but relevant in some specialized applications.
- **Practical note**: most modern embedding models produce normalized vectors, making cosine similarity and dot product functionally equivalent. Always check whether your embedding model normalizes its outputs.

### Embedding Benchmarks: MTEB

The **Massive Text Embedding Benchmark (MTEB)** (Muennighoff et al., 2023) is the standard evaluation framework for embedding models. It evaluates across 8 task categories:

1. **Classification** — using embeddings as features for downstream classifiers.
2. **Clustering** — grouping similar documents.
3. **Pair Classification** — determining if two texts are paraphrases, duplicates, etc.
4. **Reranking** — reordering candidate lists by relevance.
5. **Retrieval** — finding relevant documents for queries (the most important task for RAG).
6. **Semantic Textual Similarity (STS)** — rating sentence pair similarity.
7. **Summarization** — evaluating summary quality via embedding comparison.
8. **BitextMining** — cross-lingual parallel sentence alignment.

MTEB covers 58+ datasets across these categories. The public MTEB leaderboard on Hugging Face is the de facto comparison point for embedding models. When selecting an embedding model, prioritize the **retrieval** sub-scores if your primary use case is RAG or search.

### Practical Considerations

- **Asymmetric vs. symmetric tasks**: retrieval is asymmetric (short query vs. long document). Some models (E5, BGE) use different prefixes or instructions for queries vs. documents to handle this.
- **Domain adaptation**: general-purpose embeddings may underperform on specialized domains (medical, legal, code). Fine-tuning on domain-specific data or using domain-adapted models can significantly improve retrieval quality.
- **Multilingual needs**: BGE-M3, Cohere embed-v3, and multilingual E5 handle 100+ languages. For monolingual English workloads, English-specific models often perform better.
- **Cost at scale**: for millions of documents, embedding model inference cost, storage, and query latency all matter. Smaller dimensions and quantized representations help.

---

## 2. Vector Databases

### Overview

Vector databases are purpose-built or extended storage systems optimized for indexing, storing, and querying high-dimensional vector embeddings. Unlike traditional databases that use exact-match or range-based lookups, vector databases perform approximate nearest neighbor (ANN) search to find the most similar vectors to a query vector. The choice of vector database significantly impacts retrieval latency, accuracy (recall), scalability, and operational complexity.

### Core Indexing Methods

Before comparing databases, it is essential to understand the dominant ANN indexing algorithms they employ:

#### HNSW (Hierarchical Navigable Small World)

- **How it works**: builds a multi-layer graph where each node (vector) is connected to its approximate nearest neighbors. Upper layers have sparse, long-range connections for fast global navigation; lower layers have dense, local connections for precision. Search starts at the top layer and navigates downward.
- **Strengths**: excellent recall at high speed; in-memory performance is hard to beat; works well across dimensionalities.
- **Weaknesses**: high memory usage (stores the graph in RAM); slow index build time for very large datasets; not easily updatable without rebuilding parts of the graph.
- **Parameters**: `M` (number of connections per node), `ef_construction` (beam width during index building), `ef_search` (beam width during query).
- **Used by**: Qdrant, Weaviate, pgvector (since v0.5.0), Pinecone, ChromaDB.

#### IVF (Inverted File Index)

- **How it works**: partitions the vector space into clusters (Voronoi cells) using k-means. At query time, only the nearest clusters are searched.
- **Strengths**: scales well to very large datasets; lower memory overhead than HNSW; fast index construction.
- **Weaknesses**: requires a training step (k-means clustering); recall depends heavily on `nprobe` (number of clusters searched); less accurate than HNSW at the same latency.
- **Variants**: IVF-Flat (exact search within clusters), IVF-PQ (combines with product quantization).
- **Used by**: FAISS, Milvus.

#### PQ (Product Quantization)

- **How it works**: compresses vectors by splitting them into sub-vectors and quantizing each sub-vector independently using a small codebook. This dramatically reduces memory usage.
- **Strengths**: enables billion-scale search in limited RAM; 10-100x compression ratios.
- **Weaknesses**: lossy compression reduces recall; requires training a codebook; query accuracy degrades with aggressive compression.
- **Often combined with**: IVF (IVF-PQ) or HNSW (HNSW-PQ) for practical systems.

#### Other Notable Methods

- **ScaNN (Google, 2020)**: anisotropic vector quantization that accounts for angular error, providing better accuracy-speed trade-offs.
- **DiskANN (Microsoft, 2019)**: Vamana graph index designed for SSD-based ANN search, enabling billion-scale search without requiring all data in RAM.
- **Flat/Brute-force**: exhaustive search with perfect recall but O(n) query time. Useful for small datasets (< 50K vectors) or as a benchmark.

### Detailed Database Comparison

#### FAISS (Facebook AI Similarity Search)

- **Type**: Library (not a standalone database).
- **Developer**: Meta AI (open-source, MIT license).
- **Architecture**: C++ core with Python bindings. Runs in-process; no client-server architecture. The user is responsible for persistence, metadata management, and infrastructure.
- **Indexing**: supports Flat, IVF, PQ, HNSW, IVF-PQ, IVF-SQ, and composite indices. The most flexible indexing toolkit available.
- **GPU support**: first-class GPU acceleration for both index building and querying, making it extremely fast for batch operations.
- **Scale**: tested at billion-scale with IVF-PQ on a single machine. No built-in distributed mode (but used as the engine inside other systems like Milvus).
- **Pros**: fastest raw performance; most flexible indexing options; mature and battle-tested (used at Meta for production recommendation systems); no operational overhead of running a server.
- **Cons**: not a database — no CRUD operations, no metadata filtering, no built-in persistence, no distributed mode. Must be wrapped in application code for production use.
- **Best for**: research, prototyping, batch processing, building custom retrieval systems, or as a backend engine for other databases.

#### ChromaDB

- **Type**: Embedded or client-server database.
- **Developer**: Chroma (open-source, Apache 2.0).
- **Architecture**: Python-native, designed for developer ergonomics. Runs embedded in the application process or as a standalone server. Uses HNSW (via hnswlib) for indexing. SQLite for metadata storage.
- **Indexing**: HNSW only.
- **Scale**: designed for small to medium workloads (thousands to low millions of vectors). Not intended for billion-scale.
- **Features**: simple Python API; built-in document storage and metadata filtering; first-class LangChain/LlamaIndex integration; automatic embedding (can call embedding models for you).
- **Pros**: fastest time-to-prototype; minimal setup; excellent developer experience; good documentation and community.
- **Cons**: limited scalability; no built-in distributed mode; not suitable for high-throughput production workloads; HNSW index lives in memory.
- **Best for**: prototyping, local development, small-scale applications, tutorials, hackathons.

#### Pinecone

- **Type**: Fully managed cloud service (SaaS).
- **Developer**: Pinecone Systems (proprietary; free tier available).
- **Architecture**: serverless or pod-based. Serverless architecture (launched 2024) auto-scales and charges per query/storage. Pod-based architecture uses dedicated compute. Proprietary indexing engine.
- **Indexing**: proprietary (details not fully public); supports approximate search with metadata filtering.
- **Scale**: designed for production at scale; handles billions of vectors in serverless mode.
- **Features**: namespaces for multi-tenancy; metadata filtering; sparse-dense hybrid search; built-in reranking (via Pinecone Rerank); integrations with all major frameworks.
- **Pros**: zero operational burden; excellent uptime and reliability; strong enterprise features (SOC2, encryption); fast query latency; serverless pricing model aligns cost with usage.
- **Cons**: vendor lock-in; data leaves your infrastructure; cost can be high at scale; less flexibility for custom indexing; closed-source.
- **Best for**: production applications where operational simplicity is paramount; teams without dedicated infrastructure engineers; enterprise deployments.

#### pgvector

- **Type**: PostgreSQL extension.
- **Developer**: Andrew Kane (open-source, PostgreSQL license).
- **Architecture**: extends PostgreSQL with a `vector` data type and operators. Vectors are stored alongside relational data in regular PostgreSQL tables.
- **Indexing**: IVFFlat (IVF with flat quantization) and HNSW (added in v0.5.0). HNSW is now the recommended default.
- **Scale**: suitable for datasets up to tens of millions of vectors, depending on available RAM. Benefits from PostgreSQL's ecosystem (replication, backups, monitoring, connection pooling).
- **Features**: full SQL access; JOIN vectors with relational data; metadata filtering via standard WHERE clauses; exact and approximate search; binary and half-precision vector types (v0.7.0+).
- **Pros**: no new infrastructure — if you already run PostgreSQL, add an extension. Full ACID transactions. Combine vector search with relational queries naturally. Mature operational tooling.
- **Cons**: not as fast as purpose-built vector databases for pure ANN search. HNSW index must fit in memory for good performance. PostgreSQL's shared memory model can be limiting at very high throughput. Less optimized for pure vector workloads.
- **Best for**: applications already using PostgreSQL; moderate-scale production deployments; cases where relational + vector queries must be combined; teams that want to minimize infrastructure complexity.

#### Weaviate

- **Type**: Standalone vector database (client-server).
- **Developer**: Weaviate B.V. (open-source, BSD-3; managed cloud offering available).
- **Architecture**: Go-based; custom storage engine. Schema-based with class definitions. Supports modules for vectorization, generative AI, and reranking.
- **Indexing**: HNSW with product quantization (PQ) and binary quantization (BQ) for compression. Flat index for small collections.
- **Scale**: designed for production; supports horizontal scaling via sharding and replication. Handles hundreds of millions to billions of vectors.
- **Features**: hybrid search (BM25 + vector) built-in; GraphQL and REST APIs; multi-tenancy; generative search (RAG built into the database); modular vectorizer integration; groupBy and aggregate queries.
- **Pros**: rich feature set; hybrid search out of the box; active development and community; good documentation; managed cloud option reduces operational burden.
- **Cons**: more complex to set up than ChromaDB; resource-hungry for small workloads; schema changes can be restrictive; Go-based codebase less accessible for Python-focused ML teams.
- **Best for**: production applications needing hybrid search; teams wanting an all-in-one retrieval platform; multi-tenant SaaS applications.

#### Qdrant

- **Type**: Standalone vector database (client-server).
- **Developer**: Qdrant Solutions GmbH (open-source, Apache 2.0; managed cloud available).
- **Architecture**: written in Rust for performance and memory safety. Custom storage engine with memory-mapped files for efficient disk usage. gRPC and REST APIs.
- **Indexing**: HNSW with configurable parameters. Supports scalar quantization, product quantization, and binary quantization for compression.
- **Scale**: handles hundreds of millions of vectors on a single node; supports distributed mode with sharding and replication for larger datasets.
- **Features**: rich filtering with payload indices (filterable HNSW); named vectors (multiple embedding spaces per point); batch operations; snapshot and backup management; recommendation API; sparse vector support for hybrid search.
- **Pros**: excellent performance (Rust); low memory footprint with quantization + mmap; advanced filtering without degrading ANN quality; clean API design; active development.
- **Cons**: smaller ecosystem than Weaviate or Pinecone; distributed mode is newer and less battle-tested; fewer managed cloud regions.
- **Best for**: performance-sensitive production deployments; applications with complex filtering requirements; teams comfortable with self-hosting.

#### Milvus

- **Type**: Standalone distributed vector database.
- **Developer**: Zilliz (open-source, Apache 2.0; Zilliz Cloud is the managed offering).
- **Architecture**: cloud-native, microservice-based. Separates storage (S3/MinIO) from compute. Components: proxy, query nodes, data nodes, index nodes, coordinator services. Uses etcd for metadata and Pulsar/Kafka for log streaming.
- **Indexing**: the widest range of index types: IVF-Flat, IVF-PQ, IVF-SQ8, HNSW, DiskANN, GPU-IVF, SCANN, and more. Also supports sparse (inverted index) and hybrid search.
- **Scale**: designed for billion-scale. Horizontal scaling of all components independently. The only open-source vector database with a truly disaggregated, cloud-native architecture.
- **Features**: multi-vector search; hybrid sparse-dense search; GPU-accelerated indexing and search; time travel (query historical snapshots); role-based access control; comprehensive SDKs (Python, Java, Go, Node.js).
- **Pros**: unmatched scalability; most index type options; GPU acceleration; production-hardened at large companies; Zilliz Cloud for managed experience.
- **Cons**: complex to self-host (many components: etcd, MinIO/S3, Pulsar); overkill for small datasets; steep learning curve; resource-intensive.
- **Best for**: large-scale production systems with billions of vectors; organizations needing cloud-native, horizontally scalable vector search; teams with dedicated infrastructure support.

### Quick Comparison Matrix

| Database | License | Language | Managed Cloud | Hybrid Search | Max Scale | Ease of Setup |
|---|---|---|---|---|---|---|
| FAISS | MIT | C++/Python | No | No | Billions (single node) | Library only |
| ChromaDB | Apache 2.0 | Python | Limited | No | Millions | Very Easy |
| Pinecone | Proprietary | N/A | Yes (only) | Yes | Billions | Very Easy |
| pgvector | PostgreSQL | C | Via cloud PG | Via pg_search | Tens of millions | Easy (if PG exists) |
| Weaviate | BSD-3 | Go | Yes | Yes (native) | Billions | Moderate |
| Qdrant | Apache 2.0 | Rust | Yes | Yes (sparse vectors) | Hundreds of millions+ | Moderate |
| Milvus | Apache 2.0 | Go/C++ | Yes (Zilliz) | Yes | Billions+ | Complex |

---

## 3. Chunking Strategies

### Overview

Chunking is the process of splitting source documents into smaller segments (chunks) before embedding and indexing them for retrieval. Chunking strategy profoundly affects retrieval quality: too large and the embedding loses specificity (and may exceed model context); too small and the chunk lacks sufficient context. There is no universal best strategy — the optimal approach depends on document type, embedding model, and downstream task.

### Fixed-Size Chunking

- **Method**: split text into chunks of exactly N tokens (or characters), optionally with an overlap of M tokens.
- **Typical sizes**: 256 to 1024 tokens with 10-20% overlap.
- **Pros**: simple to implement; predictable chunk sizes; consistent embedding quality.
- **Cons**: splits can occur mid-sentence or mid-paragraph, breaking semantic coherence. A fact may be split across two chunks, reducing retrieval recall.
- **When to use**: when documents are relatively uniform and the simplicity advantage outweighs the quality loss (e.g., large-scale ingestion with limited preprocessing budget).

### Recursive Character Splitting

- **Method**: attempts to split on natural boundaries in a priority order (e.g., `\n\n` paragraph breaks first, then `\n` line breaks, then `. ` sentence boundaries, then space, then character). Falls back to the next separator if chunks are still too large.
- **Implementation**: LangChain's `RecursiveCharacterTextSplitter` is the canonical implementation.
- **Pros**: respects document structure better than fixed-size; handles diverse document formats reasonably well.
- **Cons**: still relies on surface-level heuristics rather than true semantic understanding.
- **When to use**: general-purpose default; good starting point for most applications.

### Semantic Chunking

- **Method**: uses embeddings to determine chunk boundaries. Sentences or paragraphs with high semantic similarity are grouped together; a new chunk starts when the similarity drops below a threshold.
- **Algorithm**: embed each sentence, compute cosine similarity between consecutive sentences, split at points where similarity falls below a threshold or drops sharply (breakpoint detection).
- **Pros**: produces semantically coherent chunks; adapts to content structure organically.
- **Cons**: requires running an embedding model during chunking (adds cost and latency); more complex implementation; threshold tuning can be finicky.
- **When to use**: high-quality knowledge bases where retrieval precision is critical; documents with diverse or unpredictable structure.

### Document-Aware Chunking

- **Method**: leverages document structure (headings, sections, tables, code blocks, list items) to determine chunk boundaries.
- **Implementations**:
  - **Markdown/HTML-aware splitters**: split on headers, preserving heading hierarchy as metadata.
  - **PDF-aware chunking**: uses layout analysis to identify sections, tables, figures, headers. Tools like Unstructured, LlamaParse, and Docugami specialize in this.
  - **Code-aware chunking**: splits on function/class/module boundaries using AST parsing.
- **Pros**: preserves the author's intended logical groupings; metadata (section title, page number) aids filtering and attribution.
- **Cons**: requires format-specific parsers; brittle for poorly structured documents.
- **When to use**: structured documents (technical documentation, legal contracts, research papers, codebases).

### Chunk Size Trade-offs

| Smaller Chunks (128-256 tokens) | Larger Chunks (512-1024 tokens) |
|---|---|
| More precise embeddings (less noise) | More context per chunk (better for complex questions) |
| Higher recall for specific facts | Fewer chunks to retrieve (lower latency) |
| Risk of losing context | Risk of diluting the embedding signal |
| More chunks to store and index | Embedding may average out details |
| Better for factoid QA | Better for summarization or complex reasoning |

### Overlap Strategies

- **Purpose**: overlapping consecutive chunks by N tokens ensures that information at chunk boundaries is captured in at least one chunk.
- **Typical overlap**: 10-20% of chunk size (e.g., 50-100 token overlap for 512-token chunks).
- **Trade-off**: more overlap increases storage and indexing cost but reduces the risk of splitting critical information across chunk boundaries.
- **Sliding window**: an extreme version where each chunk overlaps substantially with the next, creating many redundant chunks. Useful for very precise retrieval but expensive.

### Advanced Chunking Techniques

- **Parent-child chunking**: embed small chunks for precise retrieval, but return the larger parent chunk (or entire section) to the LLM for generation context. LlamaIndex's `SentenceWindowNodeParser` and `AutoMergingRetriever` implement this pattern.
- **Proposition-based chunking**: break documents into atomic factual propositions (Chen et al., 2023, "Dense X Retrieval"). Each proposition is independently embeddable and retrievable, maximizing precision.
- **Late chunking** (Jina AI, 2024): pass the full document through a long-context embedding model first, then chunk the token-level embeddings. This way each chunk embedding benefits from full-document context.

---

## 4. RAG Pipelines in Depth

### Overview

Retrieval-Augmented Generation (RAG) is the dominant paradigm for grounding LLM outputs in external knowledge. Rather than relying solely on parametric knowledge (what the model memorized during pre-training), RAG systems retrieve relevant documents at inference time and include them in the LLM's context. This reduces hallucination, enables knowledge updates without retraining, and provides source attribution.

### Landmark Papers

#### "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" — Lewis et al., 2020

- **Authors**: Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Kuttler, Mike Lewis, Wen-tau Yih, Tim Rocktaschel, Sebastian Riedel, Douwe Kiela (Facebook AI / UCL).
- **Contribution**: introduced the RAG framework, combining a pre-trained seq2seq model (BART) with a neural retriever (DPR). The retriever and generator are trained end-to-end. Demonstrated that RAG outperforms pure parametric models on open-domain QA, fact verification, and knowledge-intensive generation.
- **Two variants**: RAG-Sequence (uses the same set of retrieved documents for the entire output sequence) and RAG-Token (can use different documents for each output token).
- **Significance**: formalized the retrieve-then-generate paradigm and demonstrated its effectiveness, launching a major line of research.

#### "Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering" (Fusion-in-Decoder / FiD) — Izacard & Grave, 2021

- **Authors**: Gautier Izacard, Edouard Grave (Facebook AI Research).
- **Contribution**: proposed processing each retrieved passage independently through the encoder, then fusing all encoded representations in the decoder. This allows the model to reason over many retrieved passages (100+) without hitting quadratic attention costs in the encoder.
- **Impact**: FiD achieved state-of-the-art results on Natural Questions and TriviaQA, demonstrating that retrieving and using more passages (with efficient architecture) consistently improves answer quality.

#### Other Important Papers

- **DPR (Karpukhin et al., 2020)**: "Dense Passage Retrieval for Open-Domain Question Answering." Introduced dense retrieval using bi-encoder architecture, outperforming BM25 on multiple QA benchmarks.
- **REALM (Guu et al., 2020)**: "Retrieval Augmented Language Model Pre-Training." Pre-trains the retriever jointly with the language model, treating retrieval as a latent variable.
- **RETRO (Borgeaud et al., 2022)**: "Improving Language Models by Retrieving from Trillions of Tokens." DeepMind's approach to incorporating retrieval into language model pre-training at massive scale.
- **Self-RAG (Asai et al., 2023)**: "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection." Trains the LLM to decide when to retrieve and to critically evaluate its own generated content against retrieved evidence.
- **CRAG (Yan et al., 2024)**: "Corrective Retrieval Augmented Generation." Adds a lightweight retrieval evaluator to assess document relevance and triggers web search when retrieved documents are insufficient.

### Naive RAG

The simplest RAG pipeline follows three steps:

1. **Indexing (offline)**: chunk documents, generate embeddings, store in vector database.
2. **Retrieval (online)**: embed the user query, perform ANN search, return top-k chunks.
3. **Generation (online)**: construct a prompt with retrieved chunks as context, send to LLM, return the response.

**Limitations of Naive RAG**:
- Queries are used as-is for retrieval, but user queries are often poorly formed, ambiguous, or multi-faceted.
- Top-k retrieval may miss relevant documents if the query embedding does not align well with document embeddings.
- No mechanism to assess whether retrieved documents are actually relevant.
- Single-shot retrieval cannot handle questions that require multi-step reasoning or information synthesis.

### Advanced RAG

Advanced RAG techniques address naive RAG's limitations through query optimization, retrieval enhancement, and post-retrieval processing.

#### Query Transformation

- **Query rewriting**: use an LLM to rewrite the user query into a more retrieval-friendly form before embedding. For example, "What did the CEO say about revenue?" might be rewritten to "Company revenue growth CEO statement quarterly earnings."
- **Multi-query retrieval**: generate multiple reformulations of the query (from different angles), retrieve for each, and merge the results. Increases recall by covering different phrasings. LangChain's `MultiQueryRetriever` implements this.
- **Step-back prompting (Zheng et al., 2023)**: ask the LLM to generate a more abstract, high-level question before retrieval, then retrieve for both the original and step-back questions.

#### HyDE (Hypothetical Document Embeddings)

- **Paper**: "Precise Zero-Shot Dense Retrieval without Relevance Labels" — Gao et al., 2022.
- **Method**: instead of embedding the query directly, ask the LLM to generate a hypothetical document that would answer the query, then embed that hypothetical document for retrieval.
- **Intuition**: a generated answer (even if imperfect) is closer in embedding space to actual answer-containing documents than a short query would be.
- **Trade-off**: adds an LLM call before retrieval (latency and cost), but can significantly improve retrieval quality for complex queries.

#### Reranking (Post-Retrieval)

Retrieve a larger candidate set (e.g., top-50) then rerank with a more powerful model to select the final top-k:
- Initial retrieval is fast but approximate (bi-encoder).
- Reranking is slow but accurate (cross-encoder). See Section 5 for details.

#### Context Compression

- Use an LLM or specialized model to extract only the relevant sentences from each retrieved chunk, reducing noise in the generation context.
- LangChain's `ContextualCompressionRetriever` and `LLMChainExtractor` implement this.

### Modular and Agentic RAG

The most sophisticated RAG systems treat retrieval as an iterative, agent-driven process rather than a single-shot pipeline.

#### Iterative Retrieval

- The system retrieves, generates a partial answer, identifies gaps, formulates new queries, and retrieves again. This is essential for complex, multi-hop questions.
- **Example**: "Compare the economic policies of FDR and Reagan" requires separate retrievals for each president and then synthesis.

#### Self-Reflective RAG

- The LLM evaluates whether retrieved documents are sufficient and whether its generated answer is supported by evidence.
- **Self-RAG (Asai et al., 2023)**: uses special tokens to indicate retrieval necessity, relevance assessment, and support verification. The model learns when to retrieve and when it already knows the answer.
- **CRAG (Yan et al., 2024)**: uses a lightweight evaluator to score retrieved documents. If confidence is low, triggers web search; if medium, extracts only relevant parts; if high, uses them directly.

#### Agentic RAG

- Embeds retrieval as a tool within an agent framework. The agent decides when to search, what to search for, which sources to use, and when to stop.
- **Tools**: the agent has access to vector search, web search, SQL queries, knowledge graph lookups, calculators, code execution, etc.
- **Orchestration frameworks**: LangGraph, LlamaIndex Workflows, CrewAI, and AutoGen support agentic RAG patterns.
- **Key pattern — Router**: an LLM-based router examines the query and decides which retrieval strategy or data source to use (e.g., vector search for factual questions, SQL for numerical questions, web search for current events).

### Evaluation of RAG Systems

- **Retrieval metrics**: recall@k, precision@k, Mean Reciprocal Rank (MRR), Normalized Discounted Cumulative Gain (NDCG).
- **Generation metrics**: faithfulness (is the answer supported by retrieved context?), answer relevancy, context relevancy.
- **Frameworks**: RAGAS (Retrieval Augmented Generation Assessment), TruLens, DeepEval, Phoenix (Arize).
- **Human evaluation**: remains the gold standard for nuanced assessment of answer quality, hallucination, and attribution accuracy.

---

## 5. Reranking

### Overview

Reranking is a second-stage retrieval process that takes a candidate set of documents (typically 20-100 results from initial retrieval) and reorders them by relevance to the query using a more computationally expensive but more accurate model. Reranking is one of the highest-impact improvements you can make to a RAG pipeline.

### Bi-Encoders vs. Cross-Encoders

Understanding this distinction is fundamental to retrieval system design:

#### Bi-Encoders

- **Architecture**: encode the query and document independently into separate embedding vectors, then compute similarity (cosine, dot product) between them.
- **Speed**: very fast at query time because document embeddings are pre-computed. Only the query needs to be embedded online. ANN search over pre-indexed embeddings takes milliseconds.
- **Quality**: limited because the query and document never "see" each other during encoding. No cross-attention means the model cannot capture fine-grained query-document interactions.
- **Use case**: first-stage retrieval over large corpora (millions to billions of documents).
- **Examples**: Sentence-BERT, DPR, all embedding models in Section 1.

#### Cross-Encoders

- **Architecture**: take the query and document as a single concatenated input and process them jointly through a transformer. The model outputs a single relevance score.
- **Speed**: slow because every query-document pair must be processed independently. Cannot pre-compute document representations. Scoring 100 documents requires 100 forward passes.
- **Quality**: significantly more accurate than bi-encoders because full cross-attention captures fine-grained interactions (e.g., negation, coreference, implicit relevance).
- **Use case**: reranking a small candidate set (20-100 documents) after initial bi-encoder retrieval.
- **Examples**: `cross-encoder/ms-marco-MiniLM-L-6-v2`, Cohere Rerank, BGE-reranker.

The standard pattern is a **two-stage pipeline**: bi-encoder retrieval (fast, broad recall) followed by cross-encoder reranking (slow, high precision).

### Key Reranking Models and Systems

#### Cohere Rerank

- **Provider**: Cohere (API-based).
- **Models**: `rerank-english-v3.0`, `rerank-multilingual-v3.0`, `rerank-english-v2.0`.
- **Features**: supports long documents (up to 4096 tokens per document); returns calibrated relevance scores; multilingual support; simple API integration.
- **Strengths**: state-of-the-art quality; easy to integrate; no infrastructure to manage.
- **Considerations**: API cost per reranking call; adds latency (typically 100-300ms); data sent to external service.

#### ColBERT (Contextual Late Interaction over BERT)

- **Paper**: "ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT" — Khattab & Zaharia, 2020 (Stanford).
- **Architecture**: a novel middle ground between bi-encoders and cross-encoders. Both query and document are encoded independently (like a bi-encoder), but instead of compressing each to a single vector, ColBERT retains per-token embeddings. Relevance is computed via "late interaction": each query token's embedding is matched to the most similar document token embedding (MaxSim), and scores are summed.
- **Advantage**: much faster than cross-encoders (document token embeddings can be pre-computed and indexed) while capturing token-level interactions that single-vector bi-encoders miss.
- **ColBERTv2 (Santhanam et al., 2022)**: adds residual compression to reduce the storage overhead of per-token embeddings.
- **RAGatouille**: a Python library that makes ColBERT easy to use for RAG applications.
- **Best for**: applications that need better-than-bi-encoder quality without the latency cost of full cross-encoding.

#### BGE-Reranker (BAAI)

- **Models**: `bge-reranker-base`, `bge-reranker-large`, `bge-reranker-v2-m3` (multilingual).
- **Architecture**: cross-encoder based on multilingual BERT or XLM-RoBERTa.
- **Strengths**: open-source and free; competitive with commercial offerings; multilingual support in v2-m3; can be fine-tuned on domain-specific data.
- **Considerations**: requires self-hosted GPU inference; less accurate than Cohere Rerank on some benchmarks but a strong open-source alternative.

#### Other Notable Rerankers

- **RankLLM / RankGPT**: uses LLMs (GPT-4, Claude) as rerankers by providing a list of documents and asking the LLM to rank them by relevance. Surprisingly effective but expensive and slow.
- **Jina Reranker**: open-source, multilingual, optimized for production use.
- **MixedBread.ai Reranker**: open-source, trained with a novel approach combining diverse supervision signals.
- **FlashRank**: ultra-lightweight reranker for latency-critical applications.

### Practical Considerations

- **Retrieve broadly, rerank precisely**: retrieve top-50 to top-100 with a bi-encoder, then rerank to top-3 to top-10 with a cross-encoder.
- **Latency budget**: cross-encoder reranking typically adds 100-500ms depending on model size, number of candidates, and document length. For real-time applications, keep the candidate set small or use ColBERT.
- **Relevance score thresholds**: reranker scores can be used to filter out low-relevance results entirely, preventing the LLM from being distracted by irrelevant context.
- **Fine-tuning**: rerankers can be fine-tuned on domain-specific query-document pairs for significant quality gains. MS MARCO is the standard pre-training dataset.

---

## 6. Knowledge Graphs

### Overview

Knowledge graphs (KGs) are structured representations of knowledge as a network of entities (nodes) connected by typed relationships (edges), often with properties attached to both. Unlike vector embeddings, which capture fuzzy semantic similarity, knowledge graphs represent explicit, discrete facts and their interconnections. This makes them powerful for multi-hop reasoning, explainability, and maintaining structured domain knowledge.

### Structure

- **Nodes (entities)**: represent things — people, organizations, concepts, documents, events. Each node has a type/label and properties (key-value pairs).
- **Edges (relationships)**: represent connections between entities — `WORKS_AT`, `AUTHORED`, `IS_A`, `CAUSED_BY`. Edges are directed and typed, and may also carry properties (e.g., `since: 2020`).
- **Triples**: the atomic unit of a knowledge graph is a triple: `(subject, predicate, object)`, e.g., `(Albert Einstein, born_in, Ulm)`.
- **Schema/Ontology**: defines the allowed node types, relationship types, and constraints. Can be strict (enforced schema) or flexible (schema-optional).

### Knowledge Graph Databases

#### Neo4j

- **Type**: native graph database (the most widely adopted).
- **Query language**: Cypher — a declarative, SQL-like language for graph patterns. Example: `MATCH (p:Person)-[:AUTHORED]->(paper:Paper) WHERE paper.year > 2020 RETURN p.name, paper.title`.
- **Architecture**: property graph model (nodes and edges both have properties); ACID-compliant; supports both embedded and server modes.
- **Ecosystem**: Neo4j Desktop, Neo4j Aura (managed cloud), APOC library (extended procedures), Graph Data Science library (graph algorithms, community detection, centrality, embeddings).
- **Vector search**: as of Neo4j 5.11+, native vector index support allows combining graph traversals with vector similarity search.
- **Best for**: general-purpose knowledge graph applications; rich ecosystem; large community.

#### Other Graph Databases

- **Amazon Neptune**: managed graph database supporting both property graph (openCypher/Gremlin) and RDF (SPARQL).
- **TigerGraph**: distributed, high-performance graph database designed for deep-link analytics and real-time graph queries at scale.
- **ArangoDB**: multi-model database supporting graphs, documents, and key-value storage in a single system.

### Knowledge Graph Construction

#### Manual Construction

- Domain experts define the schema and populate the graph.
- High quality but extremely labor-intensive. Practical only for small, high-value domains.

#### LLM-Extracted Construction

- Use LLMs to extract entities and relationships from unstructured text at scale.
- **Process**: (1) provide the LLM with a document and a target schema; (2) the LLM extracts triples; (3) post-process for deduplication and normalization; (4) load into graph database.
- **Tools**: LlamaIndex `KnowledgeGraphIndex`, LangChain `LLMGraphTransformer`, custom prompt engineering.
- **Challenges**: extraction quality varies; entity resolution (merging "IBM", "International Business Machines", "Big Blue" into one node) is an unsolved problem; hallucinated relationships occur.
- **Key technique — Entity Resolution**: critical for KG quality. Approaches include string matching, embedding similarity, LLM-based coreference resolution, and dedicated tools like Dedupe.

#### Hybrid Approaches

- Start with a manually curated core schema and seed entities, then use LLMs to extract and extend.
- Human-in-the-loop review for high-stakes domains.

### GraphRAG (Microsoft, 2024)

- **Paper/Project**: "From Local to Global: A Graph RAG Approach to Query-Focused Summarization" — Edge et al., 2024 (Microsoft Research).
- **Core idea**: standard RAG struggles with global questions that require synthesizing information across many documents (e.g., "What are the main themes in this corpus?"). GraphRAG addresses this by:
  1. **Entity and relationship extraction**: use an LLM to extract entities and relationships from every chunk, building a knowledge graph.
  2. **Community detection**: apply graph clustering algorithms (Leiden algorithm) to identify communities of densely connected entities.
  3. **Community summaries**: generate LLM summaries for each community at multiple hierarchical levels.
  4. **Query answering**: for global queries, search over community summaries rather than individual chunks. For local queries, combine graph structure with vector search.
- **Two modes**:
  - **Local search**: combines relevant entities, their relationships, associated text chunks, and community context. Good for specific, fact-seeking queries.
  - **Global search**: uses community summaries at the appropriate hierarchical level. Good for broad, thematic, or summarization queries.
- **Trade-offs**: expensive to build (many LLM calls for extraction and summarization); significantly better than naive RAG for global/thematic questions; comparable or slightly better for local questions.

### Combining Knowledge Graphs with Vector Search

The most powerful retrieval systems combine structured graph reasoning with unstructured vector similarity:

- **Pattern 1 — Graph-enhanced retrieval**: retrieve chunks via vector search, then traverse the knowledge graph to find related entities and additional context. Enriches the context provided to the LLM.
- **Pattern 2 — Graph-guided retrieval**: use the knowledge graph to identify relevant entities first (via entity linking or graph queries), then retrieve associated text chunks.
- **Pattern 3 — Unified query**: query both the vector store and knowledge graph simultaneously, merge results. Neo4j's native vector index enables this in a single query.
- **Pattern 4 — Graph as metadata**: store graph-derived metadata (entity types, relationships, community membership) as metadata on vector store entries, enabling filtered retrieval.

### Practical Considerations

- **When to use a KG**: when explicit relationships matter (regulatory, medical, supply chain); when multi-hop reasoning is required; when explainability is critical; when the domain has a natural ontology.
- **When vector search alone suffices**: general-purpose QA; when documents are self-contained; when construction cost is not justified.
- **Maintenance**: knowledge graphs require ongoing maintenance as the underlying domain evolves. LLM-based extraction can help automate updates but requires quality monitoring.

---

## 7. Hybrid Search

### Overview

Hybrid search combines keyword-based retrieval (lexical matching) with semantic vector search (meaning-based matching) to exploit the complementary strengths of both approaches. In practice, hybrid search consistently outperforms either approach alone for most retrieval tasks.

### BM25 (Best Matching 25)

BM25 is the standard keyword retrieval algorithm and the baseline against which all modern retrieval systems are compared.

- **How it works**: a probabilistic ranking function that scores documents based on term frequency (TF), inverse document frequency (IDF), and document length normalization. It extends TF-IDF with saturation (diminishing returns for repeated terms) and tunable parameters.
- **Formula**: `score(D, Q) = Σ IDF(qi) * (f(qi, D) * (k1 + 1)) / (f(qi, D) + k1 * (1 - b + b * |D| / avgdl))` for each query term qi.
- **Parameters**: `k1` (term frequency saturation, typically 1.2-2.0) and `b` (length normalization, typically 0.75).
- **Strengths**: excellent for exact term matching (product names, error codes, acronyms, proper nouns); no embedding computation needed; fast and well-understood; handles rare/novel terms that embedding models may not have encountered during training.
- **Weaknesses**: no semantic understanding (misses synonyms, paraphrases, conceptual similarity); vulnerable to vocabulary mismatch between query and document.

### Why Combine Keyword and Semantic Search

| Scenario | BM25 | Vector Search | Hybrid |
|---|---|---|---|
| Query: "Python TypeError" (exact term) | Excellent | Good | Excellent |
| Query: "how to fix memory issues" (conceptual) | Moderate | Excellent | Excellent |
| Query: "RFC 2616" (specific identifier) | Excellent | Poor | Excellent |
| Query: "make my code run faster" (synonym for optimization) | Poor | Excellent | Excellent |

Each approach fails in predictable ways; combining them provides robust coverage across query types.

### Reciprocal Rank Fusion (RRF)

The most common method for combining results from multiple retrieval systems.

- **Method**: given ranked lists from multiple retrievers, RRF computes a combined score for each document: `RRF_score(d) = Σ 1 / (k + rank_i(d))` where `k` is a constant (typically 60) and `rank_i(d)` is the rank of document d in result list i.
- **Advantages**: does not require score normalization across retrievers (which is problematic because BM25 scores and cosine similarities have different distributions); simple to implement; robust across diverse scenarios.
- **Alternative fusion methods**:
  - **Convex Combination (CC)**: normalize scores from each retriever to [0, 1] and take a weighted average. `score = α * semantic_score + (1 - α) * keyword_score`. Requires tuning α and proper normalization.
  - **Relative Score Fusion**: normalize using min-max within each result set.

### Implementation in Vector Databases

- **Weaviate**: native hybrid search via `hybrid` query type. Combines BM25 with vector search using a configurable `alpha` parameter (0 = pure BM25, 1 = pure vector, 0.5 = balanced). Uses RRF for fusion.
- **Qdrant**: supports sparse vectors (for BM25-like retrieval using SPLADE or BM25 sparse representations) alongside dense vectors. Fusion happens at the query level.
- **Pinecone**: sparse-dense hybrid search using sparse vectors (BM25/SPLADE) and dense vectors in a single index.
- **Milvus**: supports hybrid search with dense and sparse vector fields. Built-in RRF and weighted fusion.
- **Elasticsearch**: the original full-text search engine; now supports dense vector search alongside BM25 via kNN queries. A natural fit for hybrid search.

### SPLADE (Sparse Lexical and Expansion Model)

- **Paper**: "SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking" — Formal et al., 2021.
- **Key idea**: a learned sparse retrieval model that generates sparse representations (like BM25) but with learned term weights and term expansion. A query about "automobile" will have non-zero weight for "car", "vehicle", etc.
- **Advantage**: bridges the gap between keyword and semantic search in the sparse representation space. Can be used with inverted index infrastructure (no vector database needed).
- **Growing adoption**: increasingly used as the sparse component in hybrid search systems.

### When to Use Which Approach

- **Pure vector search**: when queries are conceptual/semantic in nature; when exact terminology is unlikely to appear in queries; for cross-lingual retrieval.
- **Pure keyword search (BM25)**: when exact matches are critical (log search, code search, identifier lookup); when the corpus uses highly specific terminology.
- **Hybrid search**: the default recommendation for production RAG systems. The marginal cost of running both retrievers is small compared to the robustness gain.

---

## 8. Semantic Search

### Overview

Semantic search is the retrieval of information based on the meaning of the query rather than surface-level keyword matching. It represents a paradigm shift from the traditional information retrieval approach (TF-IDF, BM25) to one powered by neural language understanding. Semantic search is the core enabling technology behind modern RAG systems, recommendation engines, and enterprise search platforms.

### Evolution from Keyword to Semantic

1. **Boolean search (1960s-1980s)**: exact keyword matching with AND/OR/NOT operators. No ranking — a document either matches or does not.
2. **TF-IDF and BM25 (1970s-2000s)**: statistical ranking based on term frequency and document frequency. The backbone of traditional search engines. Still highly effective for exact-match retrieval.
3. **LSA/LSI (Latent Semantic Analysis, 1990s)**: applies SVD to the term-document matrix to discover latent topics. First attempt at capturing meaning beyond keywords, but limited by the linear algebra.
4. **Word2Vec and early neural methods (2013-2017)**: dense word vectors capture semantic relationships, but document-level retrieval using averaged word embeddings was crude.
5. **BERT and transformer-based encoders (2018-2020)**: deep contextualized representations dramatically improve understanding. Sentence-BERT (2019) makes it practical to encode sentences for similarity search.
6. **Modern dense retrieval (2020-present)**: purpose-built retrieval models (DPR, Contriever, E5, BGE) trained specifically for search tasks, combined with efficient ANN indexing, make semantic search production-ready at scale.

### Bi-Encoder Architecture for Semantic Search

The bi-encoder is the workhorse architecture for scalable semantic search:

1. **Offline**: pass every document through the encoder model to produce a document embedding. Store all embeddings in a vector database with an ANN index.
2. **Online**: encode the user query with the same model (or an asymmetric query encoder). Perform ANN search to find the k nearest document embeddings.
3. **Return**: the top-k documents sorted by similarity score.

**Key properties**:
- Document encoding is done once, offline. This makes the system scalable to billions of documents.
- Query encoding is fast (single forward pass, ~5-50ms depending on model size).
- ANN search is sub-linear in the number of documents (typically O(log n) to O(sqrt(n)) depending on index type).
- The total online query latency (encode + search) is typically 10-100ms.

### Approximate Nearest Neighbor (ANN) Search

Exact nearest neighbor search over millions of high-dimensional vectors is computationally prohibitive (O(n * d) where n = number of vectors, d = dimensionality). ANN algorithms trade a small amount of accuracy (recall) for massive speed improvements:

- **HNSW**: the most widely used ANN algorithm for in-memory search. See Section 2 for details.
- **IVF**: partition-based approach for very large datasets. See Section 2.
- **Locality-Sensitive Hashing (LSH)**: hash vectors into buckets such that similar vectors are likely to land in the same bucket. Fast but lower recall than HNSW.
- **Tree-based methods (Annoy)**: random projection trees for ANN search. Used by Spotify. Fast to build, moderate recall.

**Recall-speed trade-off**: every ANN algorithm allows tuning this trade-off. For example, increasing HNSW's `ef_search` parameter improves recall but slows queries. The target for production systems is typically 95-99% recall@10 (i.e., 95-99% of the true top-10 nearest neighbors appear in the ANN result).

### Key Considerations for Production Semantic Search

- **Embedding model selection**: the single most important decision. Evaluate on your domain-specific data, not just MTEB averages. A smaller model fine-tuned on your domain often outperforms a larger general-purpose model.
- **Query-document asymmetry**: queries are short and documents are long. Models trained with asymmetric objectives (E5 with "query:" and "passage:" prefixes, BGE with instruction prefixes) handle this better.
- **Index freshness**: when new documents are added, they need to be embedded and indexed. HNSW supports incremental insertion; IVF may require periodic retraining of centroids.
- **Filtering**: combining metadata filters (date range, category, access control) with ANN search is a common production requirement. Pre-filtering (filter then search) may miss results; post-filtering (search then filter) may return too few results. Filtered ANN search (Qdrant's payload-indexed HNSW, Pinecone's metadata filtering) addresses this.
- **Multimodal search**: CLIP (Radford et al., 2021) and its successors enable searching across images and text in a shared embedding space, opening up multimodal retrieval applications.
- **Latency budgets**: for interactive applications, the entire search pipeline (encoding + ANN search + optional reranking) should complete within 200-500ms. For batch applications, throughput matters more than latency.

---

## References and Further Reading

### Foundational Papers

- Mikolov, T. et al. (2013). "Efficient Estimation of Word Representations in Vector Space." arXiv:1301.3781.
- Pennington, J., Socher, R., & Manning, C. (2014). "GloVe: Global Vectors for Word Representation." EMNLP 2014.
- Reimers, N. & Gurevych, I. (2019). "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks." EMNLP 2019.
- Karpukhin, V. et al. (2020). "Dense Passage Retrieval for Open-Domain Question Answering." EMNLP 2020.
- Lewis, P. et al. (2020). "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks." NeurIPS 2020.
- Izacard, G. & Grave, E. (2021). "Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering." EACL 2021.
- Khattab, O. & Zaharia, M. (2020). "ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT." SIGIR 2020.

### Retrieval and RAG

- Gao, L. et al. (2022). "Precise Zero-Shot Dense Retrieval without Relevance Labels." (HyDE). arXiv:2212.10496.
- Asai, A. et al. (2023). "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection." arXiv:2310.11511.
- Yan, S. et al. (2024). "Corrective Retrieval Augmented Generation." arXiv:2401.15884.
- Edge, D. et al. (2024). "From Local to Global: A Graph RAG Approach to Query-Focused Summarization." (Microsoft GraphRAG). arXiv:2404.16130.

### Benchmarks and Surveys

- Muennighoff, N. et al. (2023). "MTEB: Massive Text Embedding Benchmark." EACL 2023.
- Gao, Y. et al. (2024). "Retrieval-Augmented Generation for Large Language Models: A Survey." arXiv:2312.10997.

### Tools and Frameworks

- **LangChain**: Python/JS framework for building LLM applications with retrieval. langchain.com.
- **LlamaIndex**: data framework for connecting LLMs with external data. llamaindex.ai.
- **RAGatouille**: simplified ColBERT usage for RAG. github.com/bclavie/RAGatouille.
- **Unstructured**: document parsing and chunking toolkit. unstructured.io.
- **RAGAS**: evaluation framework for RAG pipelines. ragas.io.
