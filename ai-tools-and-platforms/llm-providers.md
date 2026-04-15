# LLM Providers

The major companies offering large language models via APIs and open-weight releases.

## Provider Landscape

| Provider | Flagship Model | Context Window | Multimodal | Open Weights |
|----------|---------------|----------------|------------|--------------|
| OpenAI | GPT-4o | 128K | Yes (vision, audio) | No |
| Anthropic | Claude 3.5 Sonnet / Claude 4 | 200K | Yes (vision) | No |
| Google | Gemini 1.5 Pro | 1M+ | Yes (vision, audio, video) | Gemma (small) |
| Meta | Llama 3.1 405B | 128K | Llama 3.2 (vision) | Yes |
| Mistral | Mistral Large | 128K | Pixtral (vision) | Mixtral, Mistral 7B |
| Cohere | Command R+ | 128K | No | No |

## OpenAI

The first mover in commercial LLM APIs. Models: GPT-4o (multimodal flagship), GPT-4o-mini (cost-efficient), o1/o3 (reasoning-focused).

### API Design

OpenAI established the `chat/completions` pattern that became the de facto standard. Messages are role-tagged (`system`, `user`, `assistant`). Supports function calling, JSON mode, structured outputs via JSON schema, and vision.

### Key Features

- **Structured Outputs**: native JSON schema enforcement with guaranteed valid output
- **Function Calling**: parallel function calls, strict mode
- **Batch API**: 50% cost discount for async processing (24h SLA)
- **Fine-tuning**: GPT-4o-mini and GPT-3.5 Turbo supported
- **Assistants API**: stateful threads with file search and code interpreter

### Pricing Model

Per-token pricing with input/output split. Cached input tokens are discounted. Batch API halves the cost. GPT-4o-mini is ~100x cheaper than GPT-4 (per token).

## Anthropic

Known for safety research and long-context capabilities. Models: Claude 4 Opus (most capable), Claude 4 Sonnet (balanced), Claude 3.5 Haiku (fast/cheap).

### API Design

Messages API with `system` parameter separate from message array. Supports tool use, vision, and extended thinking (visible chain-of-thought for reasoning tasks).

### Key Features

- **200K context window**: largest among closed-model providers, usable without significant degradation
- **Extended Thinking**: model shows reasoning steps, controllable with `thinking` parameter
- **Prompt Caching**: cache frequently-used prefixes for 90% cost reduction on cache hits
- **Tool Use**: structured tool definitions with auto-generated schemas
- **Computer Use**: experimental ability to interact with desktop interfaces
- **Batches API**: 50% discount for async processing

### Differentiators

Strong at code, analysis, and instruction-following. Constitutional AI approach to safety. No training on user data by default.

## Google (Gemini)

Multimodal-first architecture. Models: Gemini 1.5 Pro (long context), Gemini 1.5 Flash (fast), Gemini Ultra.

### Key Features

- **1M+ token context**: longest available, with Gemini 1.5 Pro
- **Native multimodal**: processes text, images, audio, and video natively (not bolted on)
- **Grounding with Google Search**: real-time web grounding built into the API
- **Vertex AI integration**: enterprise deployment with Google Cloud

### When to Choose

Best for: very long documents, video/audio processing, Google Cloud-heavy environments.

## Meta (Llama)

Open-weight models that can be self-hosted. Llama 3.1 (8B, 70B, 405B) and Llama 3.2 (1B, 3B, 11B-vision, 90B-vision).

### Key Features

- **Fully open weights**: download, modify, fine-tune, deploy anywhere
- **Strong performance/size ratio**: Llama 3.1 70B competitive with GPT-4-class models
- **Ecosystem**: available on Hugging Face, Ollama, Together AI, Fireworks, etc.
- **Vision models**: Llama 3.2 11B and 90B include vision capabilities

### When to Choose

Best for: self-hosting, fine-tuning, privacy-sensitive deployments, cost optimization at scale.

## Mistral

European AI lab with strong open-weight and commercial models.

### Key Models

| Model | Parameters | Architecture | Open |
|-------|-----------|--------------|------|
| Mistral 7B | 7B | Dense | Yes |
| Mixtral 8x7B | 46.7B (12.9B active) | MoE | Yes |
| Mixtral 8x22B | 176B (39B active) | MoE | Yes |
| Mistral Large | Undisclosed | Dense | No |
| Codestral | Undisclosed | Dense | API only |

### Differentiators

Mixture-of-Experts (MoE) architecture gives high capability at lower inference cost. Sliding window attention. Strong at European languages and code.

## Cohere

Enterprise-focused with emphasis on RAG and embeddings.

### Key Features

- **Command R+**: optimized for RAG with built-in citation generation
- **Embed v3**: strong multilingual embedding model with compression support
- **Rerank**: dedicated reranking API for retrieval pipelines
- **Connectors**: native data source integrations for grounded generation

### When to Choose

Best for: enterprise RAG, multilingual embeddings, retrieval-heavy applications.

## Provider Selection Guide

| Need | Recommended |
|------|-------------|
| Best overall quality | Claude 4 or GPT-4o |
| Longest context | Gemini 1.5 Pro (1M+) |
| Lowest cost (API) | GPT-4o-mini or Claude 3.5 Haiku |
| Self-hosting required | Llama 3.1 or Mixtral |
| RAG with citations | Cohere Command R+ |
| Reasoning tasks | Claude with extended thinking, or o1/o3 |
| Multimodal (video/audio) | Gemini 1.5 Pro |
| European data residency | Mistral (via La Plateforme) |

## API Design Comparison

| Feature | OpenAI | Anthropic | Google | Cohere |
|---------|--------|-----------|--------|--------|
| Message format | `messages[]` | `messages[]` + `system` | `contents[]` | `message` + `chat_history` |
| Streaming | SSE | SSE | SSE | SSE |
| Tool use | Function calling | Tool use | Function calling | Tools |
| Structured output | JSON schema | Tool use | JSON schema | JSON mode |
| Embeddings | text-embedding-3 | Voyage (partner) | text-embedding | embed-v3 |
| Rate limits | Tier-based | Tier-based | Per-project | Per-key |

## Cost Optimization Strategies

- **Prompt caching** (Anthropic, OpenAI): cache static prefixes to reduce input costs
- **Batch APIs** (OpenAI, Anthropic): 50% discount for non-real-time workloads
- **Model routing**: use cheap models for easy tasks, expensive ones for hard tasks
- **Token counting**: measure and optimize prompt length; shorter prompts = lower cost
- **Self-hosting**: amortize GPU costs for high-volume, predictable workloads with open models
