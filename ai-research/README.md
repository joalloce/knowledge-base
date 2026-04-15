# AI Research

Overview of core areas in AI research — from classical ML foundations through modern LLMs, retrieval systems, and open challenges.

## Why This Matters for AI

- **Foundations** provide the conceptual vocabulary: supervised vs unsupervised, CNNs vs RNNs, pre-training vs fine-tuning
- **Transformers and LLMs** are the core architecture behind modern AI applications
- **RAG and retrieval** ground LLMs in external knowledge, reducing hallucination
- **Agents and tool use** extend LLMs from text generation to autonomous task execution
- **Alignment and safety** ensure models behave as intended at scale

## Sub-Topics

| File | Description |
|------|-------------|
| [foundations.md](foundations.md) | ML paradigms, deep learning architectures (CNNs, RNNs, GANs, VAEs, diffusion), NLP evolution from BoW to BERT |
| [modern-ai.md](modern-ai.md) | Transformer architecture, LLM families (GPT, Claude, Llama, Gemini), RAG, agents, tool use, MCP, multimodal |
| [training-and-data.md](training-and-data.md) | Pre-training objectives, data sources, distributed training, scaling laws, fine-tuning (LoRA, QLoRA), RLHF, DPO, synthetic data |
| [retrieval-and-knowledge-systems.md](retrieval-and-knowledge-systems.md) | Embeddings, vector databases, chunking, RAG pipelines (naive → agentic), reranking, knowledge graphs, hybrid search |
| [key-challenges.md](key-challenges.md) | Hallucination, alignment, evaluation benchmarks, context windows, scaling laws, mechanistic interpretability, safety |

## AI Connections

| Concept | Related Topics |
|---------|---------------|
| Embeddings & vector search | [data-engineering/embeddings-and-indexing.md](../data-engineering/embeddings-and-indexing.md) |
| Training math (loss, optimization) | [probability-and-statistics/](../probability-and-statistics/), [linear-algebra/](../linear-algebra/) |
| Python implementation | [python-for-ai/](../python-for-ai/) |
| Prompt design | [prompt-engineering/](../prompt-engineering/) |
| Tool ecosystem | [ai-tools-and-platforms/](../ai-tools-and-platforms/) |
