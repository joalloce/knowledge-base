# Prompt Engineering

Techniques for designing, structuring, and optimizing prompts to get reliable, high-quality outputs from large language models.

## Why This Matters for AI

- **Prompt design** is the primary interface for controlling LLM behavior without retraining
- **Techniques like CoT and ReAct** unlock reasoning and tool-use capabilities
- **Structured output** patterns make LLMs reliable components in software systems
- **Evaluation and iteration** turn prompting from art into engineering
- **Security** (prompt injection defense) is critical for any production deployment

## Sub-Topics

| File | Description |
|------|-------------|
| [fundamentals.md](fundamentals.md) | Prompt anatomy, instruction clarity, role prompting, temperature and sampling controls |
| [techniques.md](techniques.md) | Zero-shot, few-shot, chain-of-thought, self-consistency, tree-of-thought, ReAct |
| [advanced-patterns.md](advanced-patterns.md) | System prompts, structured output (JSON mode), prompt chaining, meta-prompting |
| [evaluation-and-iteration.md](evaluation-and-iteration.md) | Prompt testing, A/B comparison, failure modes, debugging poor outputs |
| [domain-applications.md](domain-applications.md) | Code generation, summarization, extraction, classification, creative writing |
| [tools-and-frameworks.md](tools-and-frameworks.md) | LangChain prompts, DSPy, guidance, LMQL, prompt management platforms |

## AI Connections

| Concept | Relates To |
|---------|------------|
| Chain-of-thought | [Reasoning and planning in agents](../ai-research/modern-ai.md) |
| Few-shot learning | [In-context learning](../ai-research/training-and-data.md) |
| Structured output | [RAG pipelines, tool use](../ai-research/retrieval-and-knowledge-systems.md) |
| Prompt injection | [Safety and alignment](../ai-research/key-challenges.md) |
| Temperature/sampling | [Probability distributions](../probability-and-statistics/) |
