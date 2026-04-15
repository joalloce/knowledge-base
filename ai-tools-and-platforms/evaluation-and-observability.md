# Evaluation and Observability

Tools and practices for monitoring, tracing, evaluating, and debugging LLM applications in development and production.

## Why Observability Matters

LLMs are non-deterministic. The same prompt can produce different outputs. Without observability:
- You can't debug failures ("what prompt caused this bad output?")
- You can't measure quality over time
- You can't optimize costs
- You can't detect regressions when changing prompts or models

## Tool Comparison

| Tool | Type | Open Source | Tracing | Evaluation | Prompt Mgmt | Pricing |
|------|------|-----------|---------|------------|-------------|---------|
| LangSmith | Platform | No | Yes | Yes | Yes | Freemium |
| Langfuse | Platform | Yes | Yes | Yes | Yes | Free (self-host) / Cloud |
| Braintrust | Platform | No | Yes | Yes | Yes | Freemium |
| Weights & Biases | Platform | No | Yes | Yes (Weave) | No | Freemium |
| Arize Phoenix | Library | Yes | Yes | Yes | No | Free |
| Helicone | Proxy | Yes | Yes | Limited | No | Freemium |

## Tracing

Tracing captures the full execution flow of an LLM application — every LLM call, retrieval step, tool use, and transformation.

### What a Trace Contains

| Field | Description |
|-------|-------------|
| Input | The prompt or user message |
| Output | The model's response |
| Model | Which model was called |
| Tokens | Input/output token counts |
| Latency | Time to first token, total time |
| Cost | Calculated from token usage |
| Metadata | User ID, session, tags |
| Spans | Nested sub-operations (retrieval, parsing, etc.) |

### Tracing with Langfuse

```python
from langfuse.decorators import observe

@observe()
def rag_pipeline(query: str):
    docs = retrieve(query)      # auto-traced as a span
    answer = generate(query, docs)  # auto-traced as a span
    return answer
```

### Tracing with LangSmith

Automatic if using LangChain — set `LANGCHAIN_TRACING_V2=true`. For non-LangChain code, use the `@traceable` decorator.

## Evaluation Frameworks

### Offline Evaluation

Run your prompts against a test dataset and measure quality.

| Framework | Approach | Best For |
|-----------|----------|----------|
| Promptfoo | CLI-based, provider-agnostic | CI/CD integration |
| DeepEval | Pytest-style, 14+ metrics | Python-native testing |
| Ragas | RAG-specific metrics | Retrieval system evaluation |
| OpenAI Evals | Framework + benchmarks | OpenAI model evaluation |
| Braintrust | Web UI + SDK | Collaborative evaluation |

### Key Metrics

| Metric | What It Measures | Used For |
|--------|-----------------|----------|
| Faithfulness | Does the output match the retrieved context? | RAG |
| Answer relevancy | Does the answer address the question? | RAG, QA |
| Context precision | Are the retrieved docs relevant? | Retrieval |
| Toxicity | Harmful or inappropriate content | Safety |
| Coherence | Logical consistency | General |
| Correctness | Factual accuracy | Knowledge tasks |

### LLM-as-Judge

Use a strong model to evaluate a weaker model's outputs:

```python
judge_prompt = """Rate this response on a scale of 1-5 for:
- Relevance: Does it answer the question?
- Accuracy: Are the facts correct?
- Completeness: Does it cover all aspects?

Question: {question}
Response: {response}
"""
```

Common pattern: use GPT-4o or Claude as judge, evaluate cheaper model outputs.

## LangSmith

LangChain's observability and evaluation platform.

### Key Features

- **Auto-tracing**: automatic for LangChain/LangGraph applications
- **Datasets**: create eval datasets from production traces
- **Experiments**: run prompts against datasets, compare results
- **Annotation queues**: human review workflows
- **Hub**: shared prompt repository

## Langfuse

Open-source LLM engineering platform. Self-hostable.

### Key Features

- **Framework-agnostic**: works with any LLM framework or direct API calls
- **Tracing**: nested spans with full input/output capture
- **Scoring**: attach scores (manual or automated) to traces
- **Prompt management**: version and deploy prompts
- **Cost tracking**: automatic cost calculation per trace
- **Datasets**: build eval datasets from production data

## Braintrust

Evaluation-first platform with a spreadsheet-like UI for comparing outputs.

### Key Features

- **Experiments**: side-by-side comparison of prompt/model variants
- **Scoring functions**: custom evaluation logic in Python
- **Logging**: production tracing with the same SDK
- **Datasets**: reusable test sets with expected outputs

## Weights & Biases (Weave)

W&B's LLM-specific tracing and evaluation product.

### Key Features

- **Tracing**: decorator-based, captures full call graphs
- **Evaluations**: run evals with custom scorers
- **Integration**: connects to W&B experiment tracking ecosystem
- **Model registry**: version and deploy models

## Arize Phoenix

Open-source observability library for LLM applications.

### Key Features

- **Local-first**: runs as a notebook or local server
- **Embedding analysis**: visualize and cluster embeddings
- **Trace analysis**: inspect LLM calls and retrieval steps
- **Evaluation**: built-in eval functions for RAG and generation

## Helicone

Proxy-based observability — sits between your app and the LLM provider.

### Key Features

- **One-line setup**: change the base URL, everything is logged
- **Caching**: automatic response caching for repeated prompts
- **Rate limiting**: protect against runaway costs
- **User tracking**: attribute costs and usage to users

## Observability Strategy

### Development Phase

1. Use **Promptfoo** or **DeepEval** for prompt iteration against test cases
2. Log all experiments in **LangSmith** or **Langfuse**
3. Build evaluation datasets as you discover edge cases

### Production Phase

1. **Trace everything**: every LLM call, retrieval, tool use
2. **Sample for evaluation**: run automated evals on a sample of production traffic
3. **Alert on anomalies**: cost spikes, latency increases, quality drops
4. **Feedback loops**: capture user thumbs-up/down, feed back into eval datasets

### Anti-Patterns

- **No evaluation before deploy**: always measure baseline quality
- **Logging only errors**: you need the full distribution, not just failures
- **Manual-only evaluation**: automated metrics catch regressions faster
- **Ignoring costs**: LLM costs can spike unexpectedly; always track per-request cost
