# Training & Data

## Pre-training

### Overview

Pre-training is the first and most expensive phase of building a large language model. The model learns general knowledge, language understanding, reasoning patterns, and world knowledge from vast amounts of text. This phase is what gives the model its foundational capabilities before any task-specific adaptation.

### Training Objectives

**Next-Token Prediction (Causal Language Modeling)**

The dominant pre-training objective for decoder-only models (GPT, Claude, Llama, etc.). The model learns to predict the next token given all previous tokens:

```
Loss = -sum( log P(token_t | token_1, ..., token_{t-1}) )
```

This deceptively simple objective, when applied at scale, produces models that learn grammar, facts, reasoning, code, mathematics, and more. The key insight (from the scaling laws literature) is that performance improves predictably as a power law in model size, dataset size, and compute.

**Masked Language Modeling (MLM)**

Used by encoder-only models (BERT, RoBERTa). Randomly mask ~15% of tokens and train the model to predict them using bidirectional context:

```
Input:  "The [MASK] sat on the [MASK]"
Target: "The cat sat on the mat"
```

Produces strong representations for classification and retrieval but is less suitable for text generation. BERT (Devlin et al., 2018) popularized this approach.

**Other objectives**: span corruption (T5), denoising (BART), mixture of denoisers (UL2).

### Training Data Sources

| Source | Description | Scale |
|--------|------------|-------|
| **Common Crawl** | Web crawl data, petabytes of raw HTML. Must be heavily filtered and deduplicated. Basis for most training datasets. | ~250B pages, petabytes raw |
| **The Pile** (EleutherAI, 2020) | 825GB curated dataset from 22 diverse sources: academic papers (PubMed, ArXiv), code (GitHub), books (Gutenberg, Books3), Wikipedia, StackExchange, legal texts, etc. Open-source. | 825 GB |
| **RedPajama** (Together AI, 2023) | Open reproduction of LLaMA's training data. RedPajama-v1: 1.2T tokens. RedPajama-v2: 30T+ tokens from 84 Common Crawl snapshots with quality signals. | 1.2T - 30T+ tokens |
| **RefinedWeb** (Falcon team, 2023) | Massive filtered Common Crawl dataset. Showed that properly filtered web data alone can match curated datasets. | 5T+ tokens |
| **FineWeb** (HuggingFace, 2024) | 15T tokens of deduplicated, filtered English web data from Common Crawl. State-of-the-art open pre-training dataset. | 15T tokens |
| **C4** (Google, 2019) | Colossal Clean Crawled Corpus. Filtered Common Crawl used to train T5. | 750 GB |
| **StarCoder data** (BigCode, 2023) | The Stack: permissively licensed code from GitHub in 350+ languages. | 6.4T tokens |
| **Wikipedia** | High-quality encyclopedic text. Used in virtually all training mixtures. | ~4B words (English) |
| **Books** | Books3, Gutenberg, and other book corpora. Important for long-form coherence. | Varies |
| **Academic papers** | ArXiv, Semantic Scholar, PubMed. Critical for scientific knowledge. | Tens of millions of papers |

### Data Processing Pipeline

1. **Collection**: crawling or acquiring raw data
2. **Language identification**: filtering to target languages
3. **Deduplication**: removing exact and near-duplicate documents (MinHash, suffix arrays)
4. **Quality filtering**: classifier-based (trained on high-quality vs low-quality text), heuristic-based (length, perplexity, character ratios), toxic content removal
5. **PII removal**: scrubbing personally identifiable information
6. **Tokenization**: converting text to tokens (BPE: Byte Pair Encoding is standard; SentencePiece, tiktoken)
7. **Mixing**: combining data from different sources in specific ratios (more weight on high-quality sources)

### Compute Requirements

Training frontier LLMs requires enormous compute:

| Model | Estimated Compute | Hardware | Training Duration |
|-------|------------------|----------|------------------|
| GPT-3 (175B) | ~3.6x10^23 FLOPs | ~10,000 V100 GPUs | Weeks |
| LLaMA 1 (65B) | ~1.4x10^23 FLOPs | 2,048 A100 80GB | 21 days |
| LLaMA 3 (70B) | Not disclosed | 16,384 H100 GPUs | Weeks |
| Llama 3.1 (405B) | ~3.8x10^25 FLOPs | 16,384 H100 GPUs | ~54 days |
| Frontier models (2024-2025) | 10^25 - 10^26 FLOPs | 10K-100K+ H100/B200 GPUs | Weeks to months |

Estimated costs for frontier model training runs: $50M-$500M+ (2024-2025 estimates). Costs include hardware, electricity, cooling, and engineering.

### Distributed Training Techniques

- **Data parallelism**: same model replicated across GPUs, each processing different data batches. Gradients averaged.
- **Tensor parallelism** (Megatron-LM): splits individual layers across GPUs. Necessary when a single layer doesn't fit on one GPU.
- **Pipeline parallelism**: different layers on different GPUs, with micro-batching to keep all GPUs busy.
- **ZeRO (Zero Redundancy Optimizer)** (DeepSpeed, Microsoft): partitions optimizer states, gradients, and parameters across GPUs. ZeRO stages 1-3 progressively reduce memory redundancy.
- **FSDP (Fully Sharded Data Parallelism)** (PyTorch/Meta): PyTorch-native implementation similar to ZeRO-3.
- **Expert parallelism**: for Mixture-of-Experts models, different experts on different GPUs.
- **3D parallelism**: combining data, tensor, and pipeline parallelism simultaneously.

### Scaling Laws

**Chinchilla scaling laws** (Hoffmann et al., 2022, "Training Compute-Optimal Large Language Models"): demonstrated that many LLMs were significantly undertrained. For compute-optimal training, model parameters and training tokens should be scaled roughly equally. A model with N parameters should be trained on ~20N tokens. This shifted the field toward training smaller models on more data (Chinchilla 70B trained on 1.4T tokens outperformed the much larger Gopher 280B).

**Kaplan et al. (2020)** (OpenAI): earlier scaling laws showing power-law relationships between loss and model size, dataset size, and compute.

---

## Fine-tuning

### Overview

Fine-tuning adapts a pre-trained model to specific tasks, domains, or behaviors using a smaller, targeted dataset. It is far cheaper than pre-training (typically 100-10,000x less compute) and is the primary mechanism for turning a base model into a useful assistant.

### Full Fine-tuning

Updates all model parameters on the new dataset. Provides maximum flexibility but:
- Requires storing a full copy of model weights (hundreds of GB for large models)
- Risk of catastrophic forgetting (losing pre-training knowledge)
- Computationally expensive relative to parameter-efficient methods
- Still used when maximum quality is needed and compute is available

### Parameter-Efficient Fine-tuning (PEFT)

Methods that update only a small fraction of parameters, dramatically reducing compute and memory requirements while achieving near-full-fine-tuning quality.

**LoRA (Low-Rank Adaptation)** - Hu, Houlsby, Matena, Ghazvininejad, Salimans, van den Berg, Chen (2021)

The most widely adopted PEFT method. Core idea: instead of updating the full weight matrix W, learn a low-rank decomposition of the update:

```
W' = W + BA

Where:
  W is the original frozen weight matrix (d x k)
  B is a learned matrix (d x r)
  A is a learned matrix (r x k)
  r << min(d, k) is the "rank" (typically 4-64)
```

Benefits:
- Trainable parameters reduced by 10,000x (e.g., from 7B to ~700K)
- No additional inference latency (BA can be merged into W)
- Multiple LoRA adapters can be swapped on the same base model
- Memory-efficient: only the small A and B matrices need gradient computation

**QLoRA** (Dettmers et al., 2023): combines LoRA with 4-bit quantization of the base model. Enables fine-tuning a 65B parameter model on a single 48GB GPU. Uses a novel "NormalFloat4" data type and double quantization. Made fine-tuning large models accessible to researchers with limited hardware.

**Other PEFT Methods:**
- **Adapters** (Houlsby et al., 2019): small bottleneck layers inserted between Transformer layers. 2-4% of parameters trained.
- **Prefix tuning** (Li & Liang, 2021): learns continuous "virtual tokens" prepended to the input at each layer.
- **Prompt tuning** (Lester et al., 2021): learns soft prompt embeddings prepended to the input (only at the embedding layer). The simplest PEFT approach.
- **IA3** (Liu et al., 2022): rescales activations with learned vectors. Even fewer parameters than LoRA.
- **DoRA** (Liu et al., 2024): decomposes weight into magnitude and direction, applying LoRA to the direction component. Improves on LoRA quality.

### Instruction Tuning

Training models to follow instructions by fine-tuning on (instruction, response) pairs. This is what transforms a base model (which merely completes text) into a helpful assistant (which answers questions and follows instructions).

**Key Instruction Tuning Datasets and Models:**

- **FLAN** (Wei et al., 2021; Chung et al., 2022): Google's instruction-tuning collection. FLAN-T5 and FLAN-PaLM. The "Flan Collection" aggregated 1,800+ tasks with instructions. Showed that instruction tuning improves zero-shot performance on unseen tasks.
- **InstructGPT** (Ouyang et al., 2022): OpenAI's instruction-following model. Combined instruction tuning (SFT) with RLHF. Foundation for ChatGPT.
- **Alpaca** (Stanford, 2023): 52K instruction-following examples generated by GPT-3.5 (text-davinci-003). Used to fine-tune LLaMA 7B. Showed surprisingly good results from synthetic instruction data.
- **Vicuna** (LMSYS, 2023): fine-tuned LLaMA on 70K ShareGPT conversations. Achieved ~90% of ChatGPT quality.
- **WizardLM** (Microsoft, 2023): used "Evol-Instruct" to generate complex instructions.
- **OpenHermes**, **Orca** (Microsoft), **Tulu** (AI2): other notable instruction-tuned models and datasets.

### Preference Tuning

Training models to align with human preferences, typically after instruction tuning.

**DPO (Direct Preference Optimization)** - Rafailov, Sharma, Mitchell, Manning, Ermon, Finn (2023)

A simpler alternative to RLHF that directly optimizes the policy from preference data without training a separate reward model:

```
Loss = -log sigmoid(beta * (log pi(y_w|x)/pi_ref(y_w|x) - log pi(y_l|x)/pi_ref(y_l|x)))

Where:
  y_w = preferred (winning) response
  y_l = dispreferred (losing) response
  pi = the policy being trained
  pi_ref = the reference (initial) policy
  beta = temperature parameter
```

Advantages over RLHF:
- No separate reward model needed
- No reinforcement learning (PPO) complexity
- More stable training
- Comparable or better results
- Much simpler to implement

DPO and its variants (IPO, KTO, ORPO, SimPO) have become the dominant approach for preference alignment in open-source models.

**KTO (Kahneman-Tversky Optimization)** (Ethayarajh et al., 2024): works with unpaired preference data (just good/bad labels, not pairwise comparisons). Named after prospect theory.

**ORPO** (Hong et al., 2024): combines instruction tuning and preference alignment in a single stage.

---

## RLHF (Reinforcement Learning from Human Feedback)

### Overview

RLHF is the alignment technique that transformed base language models into helpful, harmless, and honest assistants. It was the key innovation behind ChatGPT and InstructGPT, enabling models to follow instructions and align with human preferences in ways that supervised fine-tuning alone could not achieve.

### The Full RLHF Pipeline

```
Stage 1: Supervised Fine-Tuning (SFT)
  Base Model --> Fine-tune on demonstration data --> SFT Model
  (Human-written examples of ideal assistant behavior)

Stage 2: Reward Model Training  
  SFT Model generates multiple responses to each prompt
  --> Human annotators rank responses (e.g., A > B > C > D)
  --> Train a reward model to predict human preferences
  --> Reward Model outputs a scalar score for any (prompt, response) pair

Stage 3: RL Optimization (PPO)
  SFT Model --> Generate responses to prompts
  --> Score with Reward Model
  --> Update policy using PPO (Proximal Policy Optimization)
  --> KL divergence penalty prevents straying too far from SFT model
  --> Iterate
  --> RLHF Model (aligned)
```

### Stage 1: Supervised Fine-Tuning (SFT)

The starting point. Human demonstrators write high-quality responses to a set of prompts, and the model is fine-tuned on these examples. This teaches the model the basic format and style of helpful responses but is limited by the quality and diversity of demonstrations.

### Stage 2: Reward Model

A separate model (often the same architecture as the LLM) trained to predict which of two responses a human would prefer. Key considerations:
- Training data: thousands to hundreds of thousands of human comparisons
- The reward model learns to generalize human preferences beyond the specific examples seen
- Quality of human annotations is critical; inter-annotator agreement is typically only 60-75%
- Common failure modes: reward hacking (model exploits reward model weaknesses), verbosity bias

### Stage 3: PPO (Proximal Policy Optimization)

The reinforcement learning step that optimizes the LLM to maximize reward:
- The LLM is the "policy" being optimized
- The reward model provides the "reward signal"
- KL divergence constraint prevents the model from deviating too far from the SFT model (prevents mode collapse and reward hacking)
- PPO (Schulman et al., 2017) is used because it is relatively stable for RL

### Constitutional AI (Anthropic)

Introduced by Bai et al. (2022) at Anthropic. A variant of RLHF that reduces reliance on human feedback:

1. **Red teaming**: the model generates harmful outputs
2. **Self-critique**: the model critiques its own outputs based on a set of principles (the "constitution") - e.g., "Choose the response that is most helpful while being harmless"
3. **Revision**: the model revises its response based on the critique
4. **RLAIF**: instead of human comparisons, the model itself (guided by the constitution) generates preference labels
5. Train using these AI-generated labels

Benefits: scalable (less human labor), transparent (principles are explicit), adaptable (change the constitution to change behavior). The constitution includes principles about helpfulness, harmlessness, and honesty.

### RLAIF (RL from AI Feedback)

Generalization of Constitutional AI where AI-generated feedback replaces or supplements human feedback:
- An LLM judges response quality and provides preference labels
- Can be combined with human feedback (hybrid approaches)
- Google research (2023) showed RLAIF can match RLHF quality in some settings
- Enables rapid iteration on alignment without constant human annotation

### Key Papers

- **"Training language models to follow instructions with human feedback" (InstructGPT)** - Ouyang, Wu, Jiang, Almeida, Wainwright, Mishkin, Zhang, Agarwal, Slama, Ray, Schulman, Hilton, Kelton, Miller, Simens, Askell, Welinder, Christiano, Leike, Lowe (2022). The foundational RLHF paper describing the InstructGPT pipeline. Basis for ChatGPT.
- **"Constitutional AI: Harmlessness from AI Feedback"** - Bai, Kadavath, Kundu, Askell, Kernion, Jones, Chen, Goldie, Mirhoseini, McKinnon, Chen, Olsson, Olah, Hernandez, Drain, Ganguli, Li, Tran-Huy, Perez, Kerr, Mueller, Ladish, Landau, Ndousse, Lukosuite, Lovitt, Sellitto, Elhage, Schiefer, Mercado, DasSarma, Lasenby, Larson, Ringer, Johnston, Kravec, El Showk, Fort, Lanham, Telleen-Lawton, Conerly, Henighan, Hume, Bowman, Hatfield-Dodds, Mann, Amodei, Joseph, McCandlish, Brown, Kaplan (2022). Anthropic's Constitutional AI.
- **"Proximal Policy Optimization Algorithms"** - Schulman, Wolski, Dhariwal, Radford, Klimov (2017). The RL algorithm used in RLHF.

---

## Synthetic Data

### Overview

Synthetic data is AI-generated data used to train or improve AI models. As frontier models become more capable, their outputs become increasingly valuable as training data for other models. Synthetic data has emerged as a key strategy for overcoming data scarcity, improving quality, and reducing costs.

### Distillation

Training a smaller "student" model on the outputs of a larger "teacher" model:
- The student learns from the teacher's soft probability distributions (richer signal than hard labels)
- Enables deploying capable but efficient models
- Examples: Alpaca (distilled from GPT-3.5), Vicuna (distilled from ChatGPT conversations), Orca (distilled from GPT-4 with detailed reasoning)
- Controversial: some model providers (OpenAI) prohibit using their outputs to train competing models

### Self-Play and Self-Improvement

Models generating training data through interaction with themselves:
- **Self-Instruct** (Wang et al., 2022): model generates its own instruction-following training examples
- **Evol-Instruct** (WizardLM): iteratively making instructions more complex using the model itself
- **SPIN** (Self-Play Fine-Tuning): model plays against previous versions of itself
- **STaR** (Self-Taught Reasoner) (Zelikman et al., 2022): model generates chain-of-thought rationales, filters for correct answers, and trains on the successful rationales

### The Phi Series (Microsoft Research)

A landmark demonstration that data quality can compensate for model size:

| Model | Year | Parameters | Key Innovation |
|-------|------|-----------|---------------|
| **Phi-1** | Jun 2023 | 1.3B | Trained on "textbook quality" synthetic data for code. Achieved strong code generation despite tiny size. |
| **Phi-1.5** | Sep 2023 | 1.3B | Extended to natural language with synthetic "textbook" data. |
| **Phi-2** | Dec 2023 | 2.7B | Matched/exceeded models 25x its size. Combined web data with synthetic data. |
| **Phi-3** | Apr 2024 | 3.8B (mini), 7B, 14B | Phi-3-mini matched Mixtral 8x7B and GPT-3.5 on many benchmarks. Heavily filtered and synthetic data. |
| **Phi-4** | Dec 2024 | 14B | Synthetic data central to training. Strong reasoning performance. |

Key insight from the Phi series: a carefully curated mix of synthetic "textbook" data plus filtered web data produces models that dramatically outperform their size class. This challenged the assumption that scale (parameter count) is the primary driver of capability.

### Data Quality vs Quantity

The field has shifted from "more data is always better" to "better data is often more important than more data":

- **LIMA** (Zhou et al., 2023, "Less Is More for Alignment"): showed that just 1,000 carefully curated examples can produce surprisingly strong instruction-following. Suggests that pre-training provides most knowledge and alignment needs only surface-level pattern adjustment.
- **Deduplication matters**: Lee et al. (2021) showed that deduplication improves training efficiency and model quality.
- **Data mixing**: the ratio of different data sources significantly impacts model capabilities. Code data improves reasoning even for non-code tasks.
- **Filtering**: quality classifiers (trained on high-quality vs low-quality text) can dramatically improve dataset value. FineWeb-Edu filtered for educational content and produced better models.
- **Data contamination**: overlap between training data and benchmarks inflates evaluation scores. Increasingly a concern for benchmark validity.

### Emerging Approaches

- **Persona-driven synthesis**: generating data from diverse simulated perspectives
- **Constitutional data generation**: using principles to guide synthetic data creation
- **Multimodal synthetic data**: generating image-text pairs, video descriptions, etc.
- **Reinforcement learning data**: using models to generate and filter reasoning traces (as in DeepSeek-R1's training)
- **Critique and revision**: generating initial outputs, critiquing them, and using the revised versions for training

---

## Landmark Papers Reference

### Architecture and Scaling

- **"Attention Is All You Need"** - Vaswani et al. (2017). The Transformer.
- **"BERT: Pre-training of Deep Bidirectional Transformers"** - Devlin, Chang, Lee, Toutanova (2018). Masked language modeling.
- **"Language Models are Unsupervised Multitask Learners"** - Radford et al. (2019). GPT-2.
- **"Language Models are Few-Shot Learners"** - Brown et al. (2020). GPT-3.
- **"Scaling Laws for Neural Language Models"** - Kaplan et al. (2020). Power-law scaling relationships.
- **"Training Compute-Optimal Large Language Models"** - Hoffmann et al. (2022). Chinchilla scaling laws.

### Alignment and Fine-tuning

- **"Training language models to follow instructions with human feedback"** - Ouyang et al. (2022). InstructGPT / RLHF.
- **"Constitutional AI: Harmlessness from AI Feedback"** - Bai et al. (2022). CAI.
- **"LoRA: Low-Rank Adaptation of Large Language Models"** - Hu et al. (2021). Parameter-efficient fine-tuning.
- **"QLoRA: Efficient Finetuning of Quantized Language Models"** - Dettmers et al. (2023). Fine-tuning with 4-bit quantization.
- **"Direct Preference Optimization: Your Language Model is Secretly a Reward Model"** - Rafailov et al. (2023). DPO.
- **"Scaling Instruction-Finetuned Language Models" (Flan-PaLM)** - Chung et al. (2022). Instruction tuning at scale.

### Data and Training

- **"The Pile: An 800GB Dataset of Diverse Text for Language Modeling"** - Gao et al. (2020). Open training data.
- **"Textbooks Are All You Need"** - Gunasekar et al. (2023). Phi-1 and synthetic data.
- **"LIMA: Less Is More for Alignment"** - Zhou et al. (2023). Data quality over quantity for alignment.
- **"Self-Instruct: Aligning Language Models with Self-Generated Instructions"** - Wang et al. (2022). Synthetic instruction generation.
- **"Deduplicating Training Data Makes Language Models Better"** - Lee et al. (2021). Deduplication.

### Retrieval and Reasoning

- **"Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"** - Lewis et al. (2020). RAG.
- **"Chain-of-Thought Prompting Elicits Reasoning in Large Language Models"** - Wei et al. (2022). CoT.
- **"ReAct: Synergizing Reasoning and Acting in Language Models"** - Yao et al. (2022). Agents.
- **"Tree of Thoughts: Deliberate Problem Solving with Large Language Models"** - Yao et al. (2023). ToT.
