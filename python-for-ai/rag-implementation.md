# RAG Implementation

Building a retrieval-augmented generation system from scratch — chunking, embedding, storage, retrieval, and generation.

## The RAG Pipeline

```
Documents → Parse → Chunk → Embed → Store in Vector DB
                                         ↓
User Query → Embed → Search → Retrieve Top-K Chunks
                                         ↓
              Construct Prompt → LLM → Generated Answer
```

Every stage has engineering decisions that affect quality. This guide walks through a complete implementation.

## Step 1: Document Parsing

```python
from pathlib import Path
from pypdf import PdfReader
import markdown

def parse_pdf(path: str) -> str:
    reader = PdfReader(path)
    return "\n\n".join(page.extract_text() for page in reader.pages)

def parse_markdown(path: str) -> str:
    with open(path) as f:
        return f.read()

def parse_text(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()

def load_documents(folder: str) -> list[dict]:
    documents = []
    for path in Path(folder).rglob("*"):
        if path.suffix == ".pdf":
            content = parse_pdf(str(path))
        elif path.suffix in {".md", ".txt"}:
            content = path.read_text()
        else:
            continue
        documents.append({
            "id": str(path.relative_to(folder)),
            "content": content,
            "source": str(path),
        })
    return documents
```

For richer parsing (tables, layouts, OCR), use **Unstructured**:

```python
from unstructured.partition.auto import partition

elements = partition(filename="document.pdf")
for el in elements:
    print(el.category, el.text[:100])
```

## Step 2: Chunking

The key tradeoff: larger chunks preserve context, smaller chunks enable precise retrieval.

```python
from dataclasses import dataclass

@dataclass
class Chunk:
    text: str
    doc_id: str
    source: str
    chunk_index: int
    metadata: dict

def chunk_by_characters(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 200
) -> list[str]:
    """Simple character-based chunking with overlap."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks
```

### Recursive Character Splitting (LangChain-style)

Tries to split on semantic boundaries first, falling back to smaller units:

```python
def recursive_split(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 200,
    separators: list[str] = None
) -> list[str]:
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    # Base case: text is small enough
    if len(text) <= chunk_size:
        return [text]

    # Try each separator in order
    for sep in separators:
        if sep == "":
            # Hard split at chunk_size
            return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size - overlap)]

        if sep in text:
            pieces = text.split(sep)
            chunks = []
            current = ""
            for piece in pieces:
                candidate = current + sep + piece if current else piece
                if len(candidate) <= chunk_size:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    # Recursively split the piece if still too large
                    if len(piece) > chunk_size:
                        chunks.extend(recursive_split(piece, chunk_size, overlap, separators))
                        current = ""
                    else:
                        current = piece
            if current:
                chunks.append(current)
            return chunks

    return [text]
```

### Token-Based Chunking (More Accurate)

Character counts don't match token counts. For LLM use, chunk by tokens:

```python
import tiktoken

encoding = tiktoken.get_encoding("cl100k_base")  # GPT-4 tokenizer

def chunk_by_tokens(text: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    tokens = encoding.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]
        chunks.append(encoding.decode(chunk_tokens))
        start += chunk_size - overlap
    return chunks
```

### Preserving Metadata

```python
def chunk_document(doc: dict, chunk_size: int = 512, overlap: int = 64) -> list[Chunk]:
    pieces = chunk_by_tokens(doc["content"], chunk_size, overlap)
    return [
        Chunk(
            text=piece,
            doc_id=doc["id"],
            source=doc["source"],
            chunk_index=i,
            metadata={"total_chunks": len(pieces)}
        )
        for i, piece in enumerate(pieces)
    ]
```

## Step 3: Embedding

```python
from sentence_transformers import SentenceTransformer

class Embedder:
    def __init__(self, model_name="BAAI/bge-small-en-v1.5"):
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed_chunks(self, chunks: list[Chunk], batch_size: int = 64):
        texts = [chunk.text for chunk in chunks]
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        return embeddings

    def embed_query(self, query: str):
        return self.model.encode(query, normalize_embeddings=True)
```

## Step 4: Vector Store

Using ChromaDB for a simple, local-first example:

```python
import chromadb

class VectorStore:
    def __init__(self, path="./chroma_db", collection_name="rag"):
        self.client = chromadb.PersistentClient(path=path)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add(self, chunks: list[Chunk], embeddings):
        ids = [f"{c.doc_id}::{c.chunk_index}" for c in chunks]
        self.collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=[c.text for c in chunks],
            metadatas=[{
                "doc_id": c.doc_id,
                "source": c.source,
                "chunk_index": c.chunk_index,
            } for c in chunks],
        )

    def search(self, query_embedding, k=5, where=None):
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=k,
            where=where,
        )
        return [
            {
                "text": doc,
                "metadata": meta,
                "score": 1 - dist,   # Convert distance to similarity
            }
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        ]
```

## Step 5: Retrieval

```python
class Retriever:
    def __init__(self, embedder: Embedder, store: VectorStore):
        self.embedder = embedder
        self.store = store

    def retrieve(self, query: str, k: int = 5):
        query_emb = self.embedder.embed_query(query)
        return self.store.search(query_emb, k=k)
```

## Step 6: Generation

```python
import anthropic

class Generator:
    def __init__(self, model="claude-sonnet-4-20250514"):
        self.client = anthropic.Anthropic()
        self.model = model

    def generate(self, query: str, contexts: list[dict]) -> str:
        context_text = "\n\n".join([
            f"[Source: {ctx['metadata']['source']}]\n{ctx['text']}"
            for ctx in contexts
        ])

        system = """You are a helpful assistant that answers questions based on provided context.
- Answer only using information from the context.
- If the context doesn't contain the answer, say so.
- Cite sources using [Source: ...] when referencing information."""

        user = f"""Context:
{context_text}

Question: {query}

Answer:"""

        message = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return message.content[0].text
```

## Step 7: Putting It All Together

```python
class RAGPipeline:
    def __init__(self):
        self.embedder = Embedder()
        self.store = VectorStore()
        self.retriever = Retriever(self.embedder, self.store)
        self.generator = Generator()

    def ingest(self, folder: str):
        documents = load_documents(folder)
        all_chunks = []
        for doc in documents:
            all_chunks.extend(chunk_document(doc, chunk_size=512, overlap=64))

        print(f"Embedding {len(all_chunks)} chunks...")
        embeddings = self.embedder.embed_chunks(all_chunks)

        print(f"Storing in vector DB...")
        self.store.add(all_chunks, embeddings)

    def query(self, question: str, k: int = 5) -> dict:
        contexts = self.retriever.retrieve(question, k=k)
        answer = self.generator.generate(question, contexts)
        return {
            "answer": answer,
            "sources": [ctx["metadata"]["source"] for ctx in contexts],
            "contexts": contexts,
        }


# Usage
rag = RAGPipeline()
rag.ingest("./my_docs")
result = rag.query("What are the key steps in training a transformer?")
print(result["answer"])
print("Sources:", result["sources"])
```

## Improving Retrieval Quality

### Hybrid Search (Dense + BM25)

```python
from rank_bm25 import BM25Okapi
import numpy as np

class HybridRetriever:
    def __init__(self, embedder, store, corpus_texts):
        self.embedder = embedder
        self.store = store
        self.bm25 = BM25Okapi([text.lower().split() for text in corpus_texts])
        self.corpus_texts = corpus_texts

    def retrieve(self, query: str, k: int = 5, alpha: float = 0.5):
        # Dense search
        query_emb = self.embedder.embed_query(query)
        dense_results = self.store.search(query_emb, k=k*3)
        dense_scores = {r["text"]: r["score"] for r in dense_results}

        # BM25 search
        bm25_scores_raw = self.bm25.get_scores(query.lower().split())
        bm25_top = np.argsort(bm25_scores_raw)[::-1][:k*3]
        bm25_max = bm25_scores_raw.max() or 1.0
        bm25_scores = {
            self.corpus_texts[i]: bm25_scores_raw[i] / bm25_max
            for i in bm25_top
        }

        # Reciprocal Rank Fusion (alternative to weighted combination)
        all_texts = set(dense_scores.keys()) | set(bm25_scores.keys())
        combined = {}
        for text in all_texts:
            combined[text] = (
                alpha * dense_scores.get(text, 0) +
                (1 - alpha) * bm25_scores.get(text, 0)
            )

        return sorted(combined.items(), key=lambda x: x[1], reverse=True)[:k]
```

### Reranking

First-stage retrieval is fast but imprecise. A cross-encoder reranks the top candidates:

```python
from sentence_transformers import CrossEncoder

class Reranker:
    def __init__(self, model_name="BAAI/bge-reranker-base"):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[dict], top_k: int = 5):
        pairs = [(query, c["text"]) for c in candidates]
        scores = self.model.predict(pairs)
        reranked = sorted(
            zip(candidates, scores),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]
        return [{**c, "rerank_score": float(s)} for c, s in reranked]
```

### Query Rewriting

For complex or ambiguous queries, have an LLM rewrite them:

```python
def rewrite_query(query: str, client) -> list[str]:
    """Generate multiple query rewrites for better retrieval."""
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=512,
        messages=[{
            "role": "user",
            "content": f"""Given this user query, generate 3 alternative phrasings that would help retrieve relevant documents. Output only the rewrites, one per line.

Query: {query}"""
        }]
    )
    return response.content[0].text.strip().split("\n")
```

## Evaluation

```python
def evaluate_retrieval(rag, test_cases: list[dict]) -> dict:
    """
    test_cases: [{"query": ..., "relevant_doc_ids": [...]}, ...]
    """
    metrics = {"hit@5": 0, "hit@10": 0, "mrr": 0}
    for case in test_cases:
        results = rag.retriever.retrieve(case["query"], k=10)
        retrieved_ids = [r["metadata"]["doc_id"] for r in results]
        relevant = set(case["relevant_doc_ids"])

        # Hit rate
        if any(rid in relevant for rid in retrieved_ids[:5]):
            metrics["hit@5"] += 1
        if any(rid in relevant for rid in retrieved_ids[:10]):
            metrics["hit@10"] += 1

        # MRR
        for rank, rid in enumerate(retrieved_ids, start=1):
            if rid in relevant:
                metrics["mrr"] += 1 / rank
                break

    n = len(test_cases)
    return {k: v / n for k, v in metrics.items()}
```

### End-to-End RAG Evaluation

```python
# Using Ragas
from ragas import evaluate
from ragas.metrics import (
    faithfulness,        # Is the answer grounded in retrieved context?
    answer_relevancy,    # Does the answer address the question?
    context_precision,   # Are retrieved contexts relevant?
    context_recall,      # Did we retrieve all necessary context?
)
from datasets import Dataset

eval_data = Dataset.from_list([
    {
        "question": q,
        "answer": result["answer"],
        "contexts": [c["text"] for c in result["contexts"]],
        "ground_truth": ground_truth_answer,
    }
    for q, result, ground_truth_answer in test_data
])

scores = evaluate(
    eval_data,
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall]
)
```

## Production Considerations

| Concern | Solution |
|---------|----------|
| Large corpora | Use production vector DB (Qdrant, Weaviate, Pinecone) |
| Incremental updates | Content hashing; only re-embed changed docs |
| Observability | Log query, retrieved docs, answer, latency, cost |
| User feedback | Thumbs up/down → dataset for fine-tuning reranker |
| Caching | Cache query embeddings and LLM responses |
| Security | Filter results by user's access permissions via metadata |
| Guardrails | Validate that answers cite retrieved context |
