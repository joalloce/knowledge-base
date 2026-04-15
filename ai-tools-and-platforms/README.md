# AI Tools and Platforms

Practical landscape of tools, platforms, and services for building, deploying, and managing AI applications.

## Why This Matters for AI

- **LLM providers** determine your model capabilities, cost, and latency constraints
- **Development frameworks** (LangChain, LlamaIndex) accelerate building RAG and agent systems
- **Vector databases** are the backbone of semantic search and retrieval
- **MLOps and serving** bridge the gap between prototype and production
- **Evaluation and observability** are essential for maintaining quality at scale

## Sub-Topics

| File | Description |
|------|-------------|
| [llm-providers.md](llm-providers.md) | OpenAI, Anthropic, Google, Meta, Mistral — APIs, pricing, model comparisons |
| [development-frameworks.md](development-frameworks.md) | LangChain, LlamaIndex, Semantic Kernel, Haystack, DSPy, Vercel AI SDK |
| [vector-databases.md](vector-databases.md) | Pinecone, Weaviate, ChromaDB, Qdrant, Milvus, pgvector — setup and trade-offs |
| [mlops-and-deployment.md](mlops-and-deployment.md) | Model serving (vLLM, TGI, Ollama), monitoring, cost optimization, GPU providers |
| [fine-tuning-platforms.md](fine-tuning-platforms.md) | Together AI, Fireworks, Anyscale, OpenAI fine-tuning, Hugging Face AutoTrain |
| [evaluation-and-observability.md](evaluation-and-observability.md) | LangSmith, Braintrust, Weights & Biases, Phoenix, prompt logging, tracing |
| [local-and-open-source.md](local-and-open-source.md) | Ollama, llama.cpp, LM Studio, open-weight models, quantization (GGUF, GPTQ, AWQ) |

## AI Connections

| Concept | Relates To |
|---------|------------|
| LLM APIs | [Python hands-on usage](../python-for-ai/) |
| Vector databases | [Retrieval and knowledge systems](../ai-research/retrieval-and-knowledge-systems.md) |
| Model serving | [Training and deployment](../ai-research/training-and-data.md) |
| Evaluation platforms | [Benchmarks and evaluation](../ai-research/key-challenges.md) |
| Fine-tuning services | [LoRA, QLoRA techniques](../ai-research/training-and-data.md) |
