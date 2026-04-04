# Python for AI

Practical tools and libraries for hands-on experimentation with AI models.

## Why This Matters

Reading about AI concepts is useful, but running code makes them concrete. This topic covers the Python ecosystem for working with models, data, and AI applications.

## Sub-topics to Cover

- [NumPy Essentials](numpy-essentials.md) — arrays, broadcasting, linear algebra ops, random generation
- [PyTorch Basics](pytorch-basics.md) — tensors, autograd, building simple networks, GPU usage
- [Hugging Face Ecosystem](huggingface-ecosystem.md) — transformers library, tokenizers, model hub, datasets, pipelines
- [Working with LLM APIs](llm-apis.md) — Anthropic SDK, OpenAI SDK, structured outputs, streaming, tool use
- [Data Handling](data-handling.md) — pandas basics, loading/cleaning data, file formats (JSON, CSV, Parquet)
- [Embeddings in Practice](embeddings-in-practice.md) — generating embeddings, similarity search, visualization with UMAP/t-SNE
- [RAG Implementation](rag-implementation.md) — chunking, embedding, storing in vector DB, retrieval, generation pipeline

## Tool Reference

| Tool | Purpose | Install |
|------|---------|---------|
| NumPy | Array/matrix operations | `pip install numpy` |
| PyTorch | Neural networks, tensors, GPU compute | `pip install torch` |
| Hugging Face Transformers | Pre-trained models, tokenizers | `pip install transformers` |
| Anthropic SDK | Claude API access | `pip install anthropic` |
| LangChain | RAG and agent pipelines | `pip install langchain` |
| ChromaDB | Local vector database | `pip install chromadb` |
| Jupyter | Interactive notebooks | `pip install jupyterlab` |

## Learning Path

1. **NumPy** → understand arrays and matrix ops (connects to linear-algebra/)
2. **PyTorch** → understand how models actually compute
3. **Hugging Face** → load and run real models
4. **LLM APIs** → build applications with Claude/GPT
5. **Embeddings + RAG** → build a retrieval system (connects to ai-research/retrieval-and-knowledge-systems.md)
