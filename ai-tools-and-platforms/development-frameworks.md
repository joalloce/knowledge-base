# Development Frameworks

Frameworks and libraries for building LLM-powered applications — RAG, agents, chains, and structured workflows.

## Framework Landscape

| Framework | Language | Best For | Maturity |
|-----------|----------|----------|----------|
| LangChain | Python, JS | General-purpose LLM apps | High (large ecosystem) |
| LlamaIndex | Python, TS | RAG and data indexing | High (RAG-focused) |
| Semantic Kernel | C#, Python, Java | Enterprise / Microsoft stack | Medium |
| Haystack | Python | Production NLP/LLM pipelines | High |
| DSPy | Python | Programmatic prompt optimization | Medium |
| Vercel AI SDK | TypeScript | Frontend-first AI apps | Medium |
| CrewAI | Python | Multi-agent orchestration | Early |

## LangChain

The most widely adopted LLM framework. Provides abstractions for chains, agents, retrieval, memory, and tool use.

### Core Abstractions

- **LLM / ChatModel**: unified interface across providers
- **Chains**: composable sequences of LLM calls and transformations
- **Agents**: LLM-driven decision loops with tool access
- **Retrievers**: interface to vector stores, BM25, parent document retrieval
- **Memory**: conversation history management (buffer, summary, entity)

### LangChain Expression Language (LCEL)

Pipe-based syntax for composing chains:

```python
chain = prompt | llm | output_parser
result = chain.invoke({"topic": "quantum computing"})
```

### LangGraph

Extension for building stateful, multi-step agent workflows as directed graphs. Supports cycles, persistence, human-in-the-loop, and streaming.

### Strengths and Weaknesses

| Strengths | Weaknesses |
|-----------|------------|
| Huge ecosystem of integrations | Abstraction overhead / "framework lock-in" |
| Extensive documentation | Rapidly changing API surface |
| LangSmith for observability | Can be over-engineered for simple tasks |
| Active community | Performance overhead for simple chains |

## LlamaIndex

Data framework specialized in connecting data sources to LLMs, particularly for RAG.

### Core Concepts

- **Documents → Nodes**: automatic chunking and metadata extraction
- **Index types**: vector, keyword, knowledge graph, tree, summary
- **Query engines**: natural language interface over indexed data
- **Response synthesizers**: refine, compact, tree-summarize strategies

### When LlamaIndex vs LangChain

| Use Case | Choose |
|----------|--------|
| RAG over documents | LlamaIndex (purpose-built) |
| General agent workflows | LangChain (broader tooling) |
| Complex data pipelines | LlamaIndex (better indexing) |
| Tool-heavy agents | LangChain (more tool integrations) |
| Both RAG + agents | Use both (they integrate) |

## Semantic Kernel

Microsoft's framework for integrating LLMs into enterprise applications.

### Key Features

- **Plugins**: reusable collections of functions the LLM can call
- **Planners**: automatic multi-step plan generation
- **Memory**: built-in semantic memory with vector store support
- **Multi-language**: C#, Python, Java — strong .NET integration

### When to Choose

Best for: Microsoft-heavy stacks (Azure OpenAI, .NET), enterprise environments.

## Haystack

Production-focused NLP/LLM framework from deepset with a pipeline-first architecture.

### Core Concepts

- **Components**: modular building blocks (retrievers, readers, generators)
- **Pipelines**: DAG-based composition of components
- **Document stores**: abstraction over Elasticsearch, Pinecone, Weaviate, etc.

### Differentiators

Clean pipeline abstraction. Strong typing. Good for production deployments where you need deterministic behavior.

## DSPy

A radically different approach: instead of writing prompts, you write programs and DSPy optimizes the prompts automatically.

### Core Idea

```python
class RAG(dspy.Module):
    def __init__(self):
        self.retrieve = dspy.Retrieve(k=3)
        self.generate = dspy.ChainOfThought("context, question -> answer")

    def forward(self, question):
        context = self.retrieve(question).passages
        return self.generate(context=context, question=question)
```

DSPy compiles this into optimized prompts by evaluating against a metric on training examples.

### When to Choose

Best for: teams with evaluation datasets who want automatic prompt optimization instead of manual prompt engineering.

## Vercel AI SDK

TypeScript-first framework for building AI-powered web applications.

### Key Features

- **Streaming UI**: first-class React/Next.js streaming support
- **useChat / useCompletion hooks**: ready-made React hooks
- **Multi-provider**: unified API across OpenAI, Anthropic, Google, etc.
- **Generative UI**: LLM-driven component rendering
- **Tool calling**: with automatic UI generation for tool results

### When to Choose

Best for: full-stack TypeScript teams building web apps with AI features.

## CrewAI

Multi-agent framework where you define agents with roles, goals, and tools that collaborate.

### Core Concepts

- **Agents**: autonomous entities with specific roles and goals
- **Tasks**: units of work assigned to agents
- **Crews**: teams of agents that work together on a mission
- **Process types**: sequential, hierarchical

### When to Choose

Best for: multi-agent workflows, task decomposition, collaborative AI systems.

## Framework Selection Guide

| Scenario | Recommendation |
|----------|---------------|
| Quick prototype | LangChain (fastest to start) |
| RAG-first product | LlamaIndex |
| Production NLP pipeline | Haystack |
| Prompt optimization | DSPy |
| Web app with AI | Vercel AI SDK |
| Multi-agent system | CrewAI or LangGraph |
| Enterprise / .NET | Semantic Kernel |
| Minimal framework | Direct API calls + your own code |

## Anti-Patterns

- **Framework for everything**: using LangChain for a single API call adds unnecessary complexity
- **Premature abstraction**: don't build framework-heavy architecture before validating the LLM approach works
- **Version chasing**: frameworks change fast; pin versions and test upgrades carefully
- **Ignoring observability**: always add tracing/logging regardless of framework choice
