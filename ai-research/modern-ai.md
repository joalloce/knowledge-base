# Modern AI (2017-present)

## Transformers

### Overview

The Transformer architecture is the foundational building block of virtually all modern AI systems. It replaced recurrent (RNN/LSTM) and convolutional approaches to sequence modeling with a mechanism called **self-attention**, enabling massive parallelization during training and dramatically improving performance on language tasks. Since its introduction, the Transformer has been adapted far beyond NLP into vision, audio, biology, robotics, and more.

### Self-Attention Mechanism

Self-attention allows every token in a sequence to attend to every other token, computing a weighted sum of value vectors based on query-key compatibility scores. Formally:

```
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
```

- **Q (Query)**: what the current token is looking for
- **K (Key)**: what each token offers as a match signal
- **V (Value)**: the actual information each token carries
- **d_k**: dimension of the key vectors (scaling factor prevents softmax saturation)

This enables the model to capture long-range dependencies without the vanishing gradient problems of RNNs. Every position can directly attend to every other position in a single computation step, giving O(1) sequential operations (though O(n^2) memory and compute in sequence length).

### Multi-Head Attention

Rather than performing a single attention function, the Transformer uses **multi-head attention**: the Q, K, V matrices are linearly projected h times into different subspaces, attention is computed independently in each head, and results are concatenated and projected again. This allows the model to jointly attend to information from different representation subspaces at different positions. The original paper used h=8 heads.

```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
where head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)
```

### Positional Encoding

Since self-attention is permutation-invariant (it has no inherent notion of order), positional information must be injected. The original Transformer used sinusoidal positional encodings:

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

Later work introduced:
- **Learned positional embeddings** (GPT, BERT): trained as parameters
- **Rotary Position Embeddings (RoPE)** (Su et al., 2021): encodes position by rotating query/key vectors; used in Llama, Mistral, and most modern LLMs
- **ALiBi** (Press et al., 2022): adds linear bias to attention scores based on distance; no explicit position embeddings needed

### Architecture Variants

| Variant | Structure | Use Case | Examples |
|---------|-----------|----------|----------|
| **Encoder-Decoder** | Full original architecture; encoder processes input, decoder generates output with cross-attention | Translation, summarization | Original Transformer, T5, BART |
| **Encoder-Only** | Only the encoder stack; bidirectional attention | Classification, embeddings, token-level tasks | BERT, RoBERTa, DeBERTa |
| **Decoder-Only** | Only the decoder stack; causal (left-to-right) attention mask | Text generation, general-purpose LLMs | GPT series, Claude, Llama, Gemini |

The decoder-only architecture has become dominant for large language models due to its simplicity, scalability, and strong performance across diverse tasks when scaled up.

### Landmark Paper

- **"Attention Is All You Need"** - Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin (2017). Introduced the Transformer. Published at NeurIPS 2017. One of the most cited papers in computer science history.

### Key Figures

- **Ashish Vaswani** and **Noam Shazeer** - lead authors of the Transformer paper (both at Google Brain at the time; Shazeer later co-founded Character.AI)
- **Jakob Uszkoreit** - co-author, later co-founded Inceptive (RNA design)
- The "eight authors" of the Transformer paper have collectively gone on to found or co-found at least five major AI companies

---

## Large Language Models (LLMs)

### Overview

Large Language Models are neural networks (almost universally decoder-only Transformers) trained on massive text corpora to predict the next token. When scaled to billions or hundreds of billions of parameters and trained on trillions of tokens, they exhibit emergent capabilities: in-context learning, chain-of-thought reasoning, code generation, and more. LLMs have become the most impactful technology in AI, powering chatbots, coding assistants, search engines, and enterprise applications.

### GPT Series (OpenAI)

| Model | Year | Parameters | Context | Key Advances |
|-------|------|-----------|---------|--------------|
| **GPT-1** | Jun 2018 | 117M | 512 tokens | Demonstrated unsupervised pre-training + supervised fine-tuning paradigm. 12-layer Transformer decoder. |
| **GPT-2** | Feb 2019 | 1.5B | 1024 tokens | Showed zero-shot task transfer. Initially withheld due to misuse concerns (staged release). |
| **GPT-3** | Jun 2020 | 175B | 2048 tokens | Demonstrated few-shot in-context learning. API-based access. Landmark Brown et al. paper. |
| **GPT-3.5 / ChatGPT** | Nov 2022 | ~175B (fine-tuned) | 4K-16K tokens | RLHF-tuned GPT-3.5. Launched the "ChatGPT moment" that brought LLMs to mass adoption. Fastest consumer app to 100M users. |
| **GPT-4** | Mar 2023 | Undisclosed (rumored MoE, ~1.8T total) | 8K-128K tokens | Multimodal (text+image input). Major reasoning improvements. Passed bar exam (90th percentile). |
| **GPT-4o** | May 2024 | Undisclosed | 128K tokens | "Omni" model: native multimodal input/output (text, vision, audio). Faster and cheaper than GPT-4. |
| **GPT-4o mini** | Jul 2024 | Undisclosed (smaller) | 128K tokens | Cost-efficient smaller model replacing GPT-3.5 Turbo. |
| **o1 / o1-mini** | Sep 2024 | Undisclosed | 128K tokens | "Reasoning" models using chain-of-thought at inference time. Stronger on math, coding, science. |
| **o3 / o3-mini** | Early 2025 | Undisclosed | 200K tokens | Next-generation reasoning models with improved performance. |
| **GPT-4.5** | Feb 2025 | Undisclosed | 128K tokens | Improved "EQ" and knowledge breadth. |

### Claude Family (Anthropic)

Anthropic, founded in 2021 by former OpenAI researchers (Dario Amodei, Daniela Amodei, and others), focuses on AI safety and builds the Claude family of models.

| Model | Year | Key Characteristics |
|-------|------|-------------------|
| **Claude 1** | Mar 2023 | Initial release. Constitutional AI training. |
| **Claude 2** | Jul 2023 | 100K context window. Improved reasoning and reduced harmful outputs. |
| **Claude 3 (Haiku, Sonnet, Opus)** | Mar 2024 | Three-tier family. Opus: frontier performance. Sonnet: balanced. Haiku: fast and cheap. All multimodal (image input). 200K context. |
| **Claude 3.5 Sonnet** | Jun 2024 | Surpassed Claude 3 Opus at lower cost. Strong coding performance. Computer use capability (Oct 2024 update). |
| **Claude 3.5 Haiku** | Nov 2024 | Fast, cheap model matching Claude 3 Sonnet performance. |
| **Claude Opus 4** | 2025 | Latest frontier model. State-of-the-art on coding, reasoning, and agentic tasks. Extended thinking capability. |
| **Claude Sonnet 4** | 2025 | Strong balanced model with improved instruction following. |

Key differentiators: Constitutional AI alignment approach, long context windows (200K tokens), strong coding and analysis capabilities, honest/harmless/helpful design philosophy.

### Llama Series (Meta)

Meta's open-weight LLM family, released for research and commercial use.

| Model | Year | Parameters | Notes |
|-------|------|-----------|-------|
| **LLaMA 1** | Feb 2023 | 7B, 13B, 33B, 65B | Open-weight. Showed smaller models trained on more data can match larger models. Trained on 1.4T tokens. |
| **Llama 2** | Jul 2023 | 7B, 13B, 70B | Commercial license. Chat-tuned variants. Trained on 2T tokens. 4K context. |
| **Code Llama** | Aug 2023 | 7B, 13B, 34B, 70B | Specialized for code generation. |
| **Llama 3** | Apr 2024 | 8B, 70B | Major quality jump. 8K context. Trained on 15T tokens. |
| **Llama 3.1** | Jul 2024 | 8B, 70B, 405B | 128K context. The 405B model approached frontier closed-model performance. |
| **Llama 3.2** | Sep 2024 | 1B, 3B, 11B, 90B | Added vision capabilities (11B, 90B). Lightweight models (1B, 3B) for edge/mobile. |
| **Llama 4** | Apr 2025 | Scout, Maverick variants | Mixture-of-Experts architecture. 10M token context (Scout). |

### Gemini (Google DeepMind)

| Model | Year | Notes |
|-------|------|-------|
| **Gemini 1.0** (Ultra, Pro, Nano) | Dec 2023 | Natively multimodal (text, image, audio, video, code). Ultra matched/exceeded GPT-4 on benchmarks. |
| **Gemini 1.5 Pro** | Feb 2024 | 1M token context window (later 2M). MoE architecture. Breakthrough in long-context processing. |
| **Gemini 1.5 Flash** | May 2024 | Lightweight, fast variant. |
| **Gemini 2.0 Flash** | Dec 2024 | Agentic capabilities, native tool use. |
| **Gemini 2.5 Pro** | Mar 2025 | "Thinking" model with strong reasoning. |

### Other Notable LLMs

- **Mistral** (Mistral AI, France): Mistral 7B (Sep 2023), Mixtral 8x7B MoE (Dec 2023), Mistral Large, Mistral Medium. Known for strong open-weight models punching above their weight class.
- **Cohere Command**: Command R and Command R+ (2024). Optimized for enterprise RAG and tool use. Multilingual focus.
- **Qwen** (Alibaba): Qwen 1.5, Qwen 2, Qwen 2.5 series. Strong multilingual open-weight models.
- **DeepSeek** (China): DeepSeek-V2, DeepSeek-V3, DeepSeek-R1. MoE architecture. R1 introduced open-weight reasoning models.
- **Phi series** (Microsoft): Phi-1, Phi-2, Phi-3, Phi-4. Small models (1.3B-14B) trained on high-quality/synthetic data achieving outsized performance.
- **Grok** (xAI): Grok-1 (open-weight, 314B MoE), Grok-2.

---

## Retrieval-Augmented Generation (RAG)

### Overview

RAG combines information retrieval with generative models to produce answers grounded in external knowledge. Instead of relying solely on parametric knowledge (what the model memorized during training), RAG systems retrieve relevant documents at inference time and include them in the model's context. This reduces hallucination, enables up-to-date information access, and allows domain-specific grounding without fine-tuning.

### Architecture (Text Diagram)

```
                        RAG Pipeline
                        
User Query
    |
    v
+-------------------+
| Query Processing  |  (rewriting, expansion, HyDE)
+-------------------+
    |
    v
+-------------------+     +------------------------+
|    Retriever      |<--->|   Knowledge Store       |
| (dense/sparse/    |     | (vector DB, documents,  |
|  hybrid search)   |     |  structured data)       |
+-------------------+     +------------------------+
    |
    | Top-k relevant chunks
    v
+-------------------+
| Context Assembly  |  (reranking, deduplication, compression)
+-------------------+
    |
    v
+-------------------+
| LLM Generator    |  (query + retrieved context -> answer)
+-------------------+
    |
    v
  Response (with citations)
```

### Naive RAG

The simplest RAG pipeline:
1. **Index**: chunk documents, embed with a model (e.g., OpenAI `text-embedding-3-small`, Cohere Embed), store in vector database (Pinecone, Weaviate, Chroma, Qdrant, pgvector)
2. **Retrieve**: embed the user query, perform nearest-neighbor search (cosine similarity), return top-k chunks
3. **Generate**: concatenate retrieved chunks into the LLM prompt, generate answer

Limitations: poor with complex queries, no query refinement, no verification, chunk boundaries may split relevant information, retrieval quality bottlenecks generation quality.

### Advanced RAG

Improvements over naive RAG:
- **Query transformation**: query rewriting, step-back prompting, HyDE (Hypothetical Document Embeddings - Gao et al., 2022)
- **Hybrid search**: combining dense (vector) retrieval with sparse (BM25/keyword) retrieval
- **Reranking**: using cross-encoder models (e.g., Cohere Rerank, BGE Reranker) to reorder retrieved chunks by relevance
- **Chunking strategies**: semantic chunking, parent-child chunks, sliding windows with overlap
- **Metadata filtering**: pre-filtering by source, date, category before vector search
- **Multi-index**: routing queries to specialized indexes based on intent
- **Recursive retrieval**: iteratively retrieving and refining

### Agentic RAG

RAG systems where an LLM agent orchestrates the retrieval process:
- The agent decides **when** to retrieve, **what** to retrieve, and **whether** the retrieved information is sufficient
- Can perform multi-step retrieval: retrieve, read, reason, retrieve again
- Can route between different data sources (vector DB, SQL database, web search, APIs)
- Can self-evaluate and retry with reformulated queries
- Frameworks: LlamaIndex agents, LangChain agents, custom implementations

### Key RAG Concepts

- **Embedding models**: convert text to dense vectors. Key models: OpenAI text-embedding-3, Cohere Embed v3, BGE, E5, GTE, Jina Embeddings
- **Vector databases**: purpose-built for similarity search. Pinecone, Weaviate, Chroma, Qdrant, Milvus, pgvector
- **Chunking**: splitting documents into retrievable units. Typical sizes: 256-1024 tokens with overlap
- **Evaluation**: metrics include faithfulness, answer relevance, context relevance (RAGAS framework), precision@k, recall@k

### Landmark Papers

- **"Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"** - Lewis, Perez, Piktus, Petroni, Karpukhin, Goyal, Kuttler, Lewis, Yih, Rocktaschel, Riedel, Kiela (2020). The paper that coined "RAG." Proposed an end-to-end model combining a pre-trained retriever (DPR) with a pre-trained generator (BART).
- **"Dense Passage Retrieval for Open-Domain Question Answering"** - Karpukhin et al. (2020). DPR: the dense retriever that made neural retrieval practical.
- **"Hypothetical Document Embeddings (HyDE)"** - Gao et al. (2022). Generate a hypothetical answer, embed it, and use that for retrieval.

---

## Agents

### Overview

AI agents are systems where an LLM acts as a reasoning engine that can plan, take actions, observe results, and iterate. Unlike simple prompt-response interactions, agents can break down complex tasks, use external tools, maintain working memory across steps, and adapt their strategy based on intermediate results. Agents represent the shift from LLMs as "text generators" to LLMs as "autonomous problem solvers."

### ReAct Pattern

The **ReAct** (Reasoning + Acting) framework (Yao et al., 2022) interleaves reasoning traces with actions:

```
Thought: I need to find the population of France.
Action: search("population of France 2024")
Observation: France has a population of approximately 68.4 million.
Thought: I now have the answer.
Action: finish("The population of France is approximately 68.4 million.")
```

Key insight: reasoning traces help the model plan and track progress, while actions let it gather information and affect the world. This outperforms both pure reasoning (chain-of-thought alone) and pure acting (tool use without reasoning).

### Planning Approaches

- **Chain-of-Thought (CoT)** (Wei et al., 2022): prompting the model to reason step-by-step before answering. "Let's think step by step." Dramatically improves performance on math, logic, and multi-step reasoning.
- **Tree-of-Thought (ToT)** (Yao et al., 2023): explores multiple reasoning paths as a tree, evaluating and pruning branches. Enables deliberate planning with lookahead and backtracking.
- **Graph-of-Thought**: generalizes ToT to allow merging and recombining reasoning paths.
- **Plan-and-Solve**: generate a high-level plan first, then execute each step.
- **Reflexion** (Shinn et al., 2023): agent reflects on failures and stores reflections in memory for future attempts.

### Tool Use

Agents interact with external systems through tools:
- **Code execution**: running Python, JavaScript, shell commands (e.g., ChatGPT Code Interpreter, Claude computer use)
- **Web search**: querying search engines for up-to-date information
- **API calls**: interacting with external services (email, calendar, databases)
- **File operations**: reading, writing, editing files
- **Browser automation**: navigating websites, filling forms, clicking buttons

Function calling / tool use is now a standard LLM capability, with structured schemas (JSON) defining available tools and their parameters.

### Agent Frameworks

- **LangChain / LangGraph**: popular framework for building LLM applications and agents with composable components and graph-based orchestration
- **LlamaIndex**: originally focused on RAG, expanded to agent capabilities
- **AutoGen** (Microsoft): multi-agent conversation framework
- **CrewAI**: role-based multi-agent orchestration
- **OpenAI Assistants API**: managed agent infrastructure with built-in tools
- **Claude Code** (Anthropic): agentic coding assistant in the terminal
- **Semantic Kernel** (Microsoft): enterprise-focused orchestration layer

### MCP (Model Context Protocol)

The **Model Context Protocol** is an open standard (introduced by Anthropic in late 2024) that provides a universal interface for connecting LLMs to external data sources and tools. Key aspects:

- **Standardized protocol**: defines how AI models discover and interact with external capabilities, analogous to how HTTP standardized web communication
- **Client-server architecture**: MCP hosts (AI applications) connect to MCP servers (tool/data providers) via a defined protocol
- **Three primitives**: Tools (actions the model can invoke), Resources (data the model can read), and Prompts (templated interactions)
- **Transport-agnostic**: works over stdio (local) or HTTP+SSE / streamable HTTP (remote)
- **Ecosystem**: rapidly adopted across the industry. Servers exist for GitHub, Slack, databases, file systems, browsers, and hundreds of other integrations
- **Goal**: eliminate the "M x N" integration problem where every AI app must build custom connectors for every data source

### Multi-Agent Systems

Multiple agents collaborating or competing to solve complex tasks:
- **Debate**: agents argue opposing positions to improve reasoning
- **Division of labor**: specialized agents handle sub-tasks (researcher, coder, reviewer)
- **Hierarchical**: manager agent delegates to worker agents
- **Emergent behaviors**: complex capabilities emerging from simple agent interactions

### Landmark Papers

- **"ReAct: Synergizing Reasoning and Acting in Language Models"** - Yao, Zhao, Yu, Du, Shafran, Narasimhan, Cao (2022)
- **"Chain-of-Thought Prompting Elicits Reasoning in Large Language Models"** - Wei, Wang, Schuurmans, Bosma, Xia, Chi, Le, Zhou (2022)
- **"Tree of Thoughts: Deliberate Problem Solving with Large Language Models"** - Yao, Yu, Zhao, Shafran, Griffiths, Cao, Narasimhan (2023)
- **"Reflexion: Language Agents with Verbal Reinforcement Learning"** - Shinn, Cassano, Gopinath, Narasimhan, Yao (2023)
- **"Toolformer: Language Models Can Teach Themselves to Use Tools"** - Schick, Dwivedi-Yu, Dessi, Raileanu, Lomeli, Zettlemoyer, Cancedda, Scialom (2023)

---

## Multimodal AI

### Overview

Multimodal AI refers to systems that can process and generate across multiple data types (modalities): text, images, audio, video, and more. The trend in modern AI has been toward unified models that handle multiple modalities natively rather than stitching together separate specialist systems. This enables richer understanding (e.g., answering questions about images) and more natural interaction (e.g., voice conversations with AI).

### Vision-Language Models

Models that jointly process text and images:

| Model | Organization | Year | Capabilities |
|-------|-------------|------|-------------|
| **CLIP** | OpenAI | 2021 | Contrastive image-text pre-training. Learns visual concepts from natural language supervision. Zero-shot image classification. |
| **DALL-E 2/3** | OpenAI | 2022/2023 | Text-to-image generation. DALL-E 3 integrated with ChatGPT. |
| **GPT-4V** | OpenAI | Oct 2023 | GPT-4 with vision input. Can analyze images, charts, diagrams, screenshots. |
| **GPT-4o** | OpenAI | May 2024 | Native multimodal: text, image, and audio in a single model. |
| **Claude 3 Vision** | Anthropic | Mar 2024 | All Claude 3 models accept image input. Strong at document analysis, chart reading, visual reasoning. |
| **Gemini** | Google DeepMind | Dec 2023 | Natively multimodal from the ground up (text, image, audio, video). Gemini 1.5 Pro processes up to 1 hour of video. |
| **LLaVA** | UW/Microsoft | 2023 | Open-source visual instruction tuning. LLaVA-1.5, LLaVA-NeXT. |
| **Stable Diffusion** | Stability AI | 2022 | Open-source text-to-image diffusion model. Enabled massive community ecosystem. |
| **Midjourney** | Midjourney | 2022 | High-quality text-to-image generation, particularly strong in artistic/aesthetic outputs. |
| **Flux** | Black Forest Labs | 2024 | Next-gen open image generation from former Stable Diffusion creators. |

### Speech and Audio Models

- **Whisper** (OpenAI, 2022): open-source speech recognition trained on 680K hours of multilingual audio. Near-human accuracy.
- **GPT-4o audio**: native speech-in, speech-out with emotional expression and real-time conversation.
- **Google Gemini audio**: native audio understanding and generation.
- **Bark** (Suno): open-source text-to-speech with multilingual support and sound effects.
- **Eleven Labs**: high-quality voice synthesis and cloning.
- **NotebookLM Audio Overviews** (Google): generates podcast-style audio discussions from documents.

### Video Understanding and Generation

- **Gemini 1.5 Pro**: can process up to 1 hour of video natively, understanding visual content, audio, and on-screen text simultaneously.
- **Sora** (OpenAI, 2024): text-to-video generation producing realistic videos up to 60 seconds. Based on diffusion transformer architecture.
- **Runway Gen-2/Gen-3** (2023-2024): commercial text-to-video and image-to-video generation.
- **Kling** (Kuaishou), **Veo** (Google DeepMind): additional video generation models.

### The Trend Toward Unified Models

Modern frontier models (GPT-4o, Gemini) are moving toward single models that natively handle all modalities. This is more efficient than pipeline approaches and enables cross-modal reasoning that wouldn't be possible with separate systems. The endgame vision is "any-to-any" models that can accept and produce any combination of text, images, audio, video, and actions.

---

## Timeline of Major Milestones (2017-2026)

| Date | Milestone |
|------|-----------|
| Jun 2017 | "Attention Is All You Need" paper introduces the Transformer architecture |
| Jun 2018 | GPT-1 released by OpenAI (117M parameters) |
| Oct 2018 | BERT released by Google (bidirectional pre-training) |
| Feb 2019 | GPT-2 released (1.5B parameters); staged release due to misuse concerns |
| Jun 2020 | GPT-3 released (175B parameters); demonstrates few-shot in-context learning |
| Oct 2020 | Lewis et al. publish "Retrieval-Augmented Generation" paper |
| Jan 2021 | CLIP and DALL-E released by OpenAI (contrastive vision-language learning) |
| Mar 2022 | InstructGPT paper (Ouyang et al.) describes RLHF pipeline |
| Apr 2022 | DALL-E 2 released |
| Aug 2022 | Stable Diffusion released (open-source text-to-image) |
| Sep 2022 | Whisper released by OpenAI (open-source speech recognition) |
| Nov 2022 | ChatGPT launched, reaching 100M users in 2 months |
| Dec 2022 | Constitutional AI paper published by Anthropic |
| Feb 2023 | Meta releases LLaMA (open-weight LLMs); Bing Chat launched |
| Mar 2023 | GPT-4 released (multimodal); Claude 1 released by Anthropic |
| May 2023 | Google announces PaLM 2 and Bard |
| Jul 2023 | Claude 2 released (100K context); Llama 2 released with commercial license |
| Oct 2023 | GPT-4V (vision) available to all ChatGPT Plus users |
| Dec 2023 | Gemini 1.0 released by Google DeepMind; Mixtral 8x7B released by Mistral |
| Feb 2024 | Gemini 1.5 Pro with 1M token context window |
| Mar 2024 | Claude 3 family released (Haiku, Sonnet, Opus) |
| Apr 2024 | Llama 3 released (8B, 70B) |
| May 2024 | GPT-4o released (omni model) |
| Jun 2024 | Claude 3.5 Sonnet released |
| Jul 2024 | Llama 3.1 released (8B, 70B, 405B) |
| Sep 2024 | OpenAI o1 reasoning models released; Llama 3.2 with vision |
| Oct 2024 | Claude 3.5 Sonnet updated with computer use capability |
| Nov 2024 | Anthropic launches MCP (Model Context Protocol) |
| Dec 2024 | Gemini 2.0 Flash released |
| Jan 2025 | DeepSeek-R1 released (open-weight reasoning model) |
| Feb 2025 | GPT-4.5 released; OpenAI deep research launched |
| Mar 2025 | Gemini 2.5 Pro (thinking model); Claude Opus 4 / Sonnet 4 era begins |
| Apr 2025 | Llama 4 released (MoE architecture, 10M context) |
