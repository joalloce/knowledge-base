# Python for AI

Practical tools and libraries for hands-on experimentation with AI models — NumPy, PyTorch, Hugging Face, LLM APIs, and RAG systems.

## Why This Matters

Reading about AI concepts is useful, but running code makes them concrete. This topic covers the Python ecosystem for working with models, data, and AI applications — the tools you'll use every day when building, experimenting, and shipping.

## Sub-Topics

| File | Description |
|------|-------------|
| [numpy-essentials.md](numpy-essentials.md) | Arrays, broadcasting, linear algebra ops, random generation, performance patterns |
| [pytorch-basics.md](pytorch-basics.md) | Tensors, autograd, nn.Module, training loops, DataLoader, mixed precision |
| [huggingface-ecosystem.md](huggingface-ecosystem.md) | transformers, tokenizers, datasets, accelerate, PEFT/LoRA, quantization |
| [llm-apis.md](llm-apis.md) | Anthropic SDK, OpenAI SDK, streaming, tool use, structured outputs, async |
| [data-handling.md](data-handling.md) | Pandas, Polars, file formats (Parquet, JSONL), DuckDB, text cleaning, splits |
| [embeddings-in-practice.md](embeddings-in-practice.md) | Generating embeddings, FAISS, ChromaDB, similarity search, t-SNE/UMAP, clustering |
| [rag-implementation.md](rag-implementation.md) | Full RAG pipeline — chunking, embedding, retrieval, generation, hybrid search, reranking |

## Tool Quick Reference

| Tool | Purpose | Install |
|------|---------|---------|
| NumPy | Array/matrix operations | `pip install numpy` |
| PyTorch | Neural networks, tensors, GPU compute | `pip install torch` |
| Hugging Face Transformers | Pre-trained models, tokenizers | `pip install transformers` |
| Anthropic SDK | Claude API access | `pip install anthropic` |
| OpenAI SDK | GPT API access | `pip install openai` |
| sentence-transformers | Local embedding models | `pip install sentence-transformers` |
| ChromaDB | Local vector database | `pip install chromadb` |
| FAISS | High-performance vector search | `pip install faiss-cpu` |
| Polars | Fast DataFrame library | `pip install polars` |
| DuckDB | In-process SQL over files | `pip install duckdb` |
| Jupyter | Interactive notebooks | `pip install jupyterlab` |

## Learning Path

1. **NumPy** — understand arrays, broadcasting, and matrix ops (connects to `linear-algebra/`)
2. **PyTorch** — learn how models actually compute and train
3. **Hugging Face** — load and run real pre-trained models
4. **LLM APIs** — build applications with Claude/GPT
5. **Data Handling** — wrangle training and evaluation data at scale
6. **Embeddings + RAG** — build a retrieval system end-to-end (connects to `ai-research/retrieval-and-knowledge-systems.md`)

## Cross-References

- Mathematical foundations → `linear-algebra/` (vectors, matrices, decompositions)
- Statistical underpinnings → `probability-and-statistics/` (distributions, sampling, metrics)
- Theory these tools implement → `ai-research/` (transformers, RAG, training)
- Data pipelines and storage → `data-engineering/` (Parquet, lakehouses, orchestration)
- Prompt design for LLM APIs → `prompt-engineering/`
- Production platforms and vector DBs → `ai-tools-and-platforms/`

## How to Use This Topic

- **Reference mode:** jump directly to the file you need via `index.json`
- **Tutorial mode:** follow the learning path from NumPy → RAG
- **Copy-paste mode:** every snippet is self-contained and runnable with the listed installs
