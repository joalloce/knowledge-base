# Sampling and Decoding

How language models generate text — the algorithms that convert a probability distribution over tokens into actual output sequences.

## The Generation Problem

At each step, an autoregressive language model produces a probability distribution over the vocabulary:

$$P(x_t \mid x_1, \ldots, x_{t-1})$$

The **decoding strategy** determines how to select $x_t$ from this distribution. This choice dramatically affects output quality, diversity, and coherence.

## Greedy Decoding

Pick the most probable token at each step:

$$x_t = \arg\max_x P(x \mid x_1, \ldots, x_{t-1})$$

| Advantage | Disadvantage |
|-----------|-------------|
| Deterministic, fast | Repetitive, boring output |
| Optimal per-step choice | Not globally optimal (no backtracking) |
| Good for factual/structured output | Misses high-probability sequences that start with a low-probability token |

## Beam Search

Maintains $k$ candidate sequences ("beams") at each step and expands all of them, keeping the top $k$ by cumulative probability.

### Algorithm

1. Start with $k$ copies of the prompt
2. At each step, expand each beam by all vocabulary tokens
3. Score each candidate: $\log P(x_1, \ldots, x_t) = \sum_{i=1}^t \log P(x_i \mid x_{<i})$
4. Keep top $k$ candidates
5. Stop when all beams produce an end-of-sequence token

### Length Normalization

Raw beam search favors shorter sequences (fewer log-probability terms to sum). Fix with length normalization:

$$\text{score} = \frac{1}{t^\alpha} \sum_{i=1}^t \log P(x_i \mid x_{<i})$$

where $\alpha \in [0.5, 1.0]$ is a hyperparameter.

### Beam Search Properties

| Beam Width $k$ | Behavior |
|----------------|----------|
| $k = 1$ | Greedy decoding |
| $k = 4\text{-}10$ | Typical for translation/summarization |
| Large $k$ | Diminishing returns; can degrade quality (high-probability but generic) |

**AI connection:** Beam search is standard for machine translation and structured generation. For open-ended text generation (chatbots, creative writing), sampling methods are preferred.

## Temperature Sampling

Scale the logits before softmax to control randomness:

$$P(x_t = w) = \frac{\exp(z_w / T)}{\sum_j \exp(z_j / T)}$$

| Temperature $T$ | Effect |
|-----------------|--------|
| $T \to 0$ | Approaches greedy (all mass on top token) |
| $T = 1$ | Original model distribution |
| $T > 1$ | Flatter distribution (more random) |
| $T \to \infty$ | Approaches uniform distribution |

### Choosing Temperature

| Use Case | Typical $T$ |
|----------|-------------|
| Code generation | 0.0-0.2 (low randomness, correctness matters) |
| Factual Q&A | 0.0-0.3 |
| General conversation | 0.7-1.0 |
| Creative writing | 0.8-1.2 |
| Brainstorming / exploration | 1.0-1.5 |

## Top-k Sampling

Restrict sampling to the $k$ most probable tokens. Redistribute probability mass among only these tokens.

### Algorithm

1. Sort tokens by probability (descending)
2. Keep only the top $k$ tokens
3. Renormalize their probabilities to sum to 1
4. Sample from this truncated distribution

### Properties

| $k$ Value | Behavior |
|-----------|----------|
| $k = 1$ | Greedy decoding |
| $k = 10\text{-}50$ | Common range for generation |
| $k = |V|$ | Full sampling (no truncation) |

**Problem:** Fixed $k$ is suboptimal. When the model is confident, even $k = 10$ includes low-quality tokens. When uncertain, $k = 10$ may exclude reasonable options.

## Top-p (Nucleus) Sampling

Dynamically select the smallest set of tokens whose cumulative probability exceeds $p$:

### Algorithm

1. Sort tokens by probability (descending)
2. Accumulate probabilities until the sum $\geq p$
3. Include only these tokens in the candidate set
4. Renormalize and sample

### Properties

| $p$ Value | Behavior |
|-----------|----------|
| $p = 0.0$ | Greedy (approximately) |
| $p = 0.9\text{-}0.95$ | Common range |
| $p = 1.0$ | Full sampling |

**Advantage over top-k:** Adaptive. When the model is confident (one token has 95% probability), nucleus sampling uses only 1-2 tokens. When uncertain (probability spread across many tokens), it uses more.

### Combining Temperature, Top-k, and Top-p

Common practice: apply multiple strategies in sequence:

1. Apply temperature to logits
2. Apply top-k filtering
3. Apply top-p filtering
4. Sample from the remaining distribution

Most API providers (OpenAI, Anthropic) expose temperature and top-p. top-k is less common but available in some frameworks.

## Min-p Sampling

A newer alternative to top-p that scales the probability threshold relative to the top token:

$$\text{threshold} = p_\text{min} \cdot p_\text{top}$$

where $p_\text{top}$ is the probability of the most likely token and $p_\text{min}$ is the parameter (e.g., 0.1).

**Advantage:** Automatically adapts to the model's confidence level. When the model is very confident, the threshold is high; when uncertain, it's low.

## Repetition Penalties

Techniques to reduce the common problem of repetitive text:

| Technique | How It Works |
|-----------|-------------|
| **Frequency penalty** | Subtract a penalty proportional to how often a token has appeared |
| **Presence penalty** | Flat penalty for any token that has appeared at all |
| **Repetition penalty** (multiplicative) | Divide logits of previously-seen tokens by a factor > 1 |
| **No-repeat n-gram** | Forbid any n-gram that has already appeared |

## Constrained Decoding

Force the output to satisfy structural constraints:

| Constraint | Method |
|-----------|--------|
| JSON output | Mask tokens that would violate JSON syntax at each step |
| Grammar-based | Use a context-free grammar to define valid token sets |
| Regex | Only allow tokens matching a regex pattern |
| Tool use / function calling | Structure output to match a function call schema |

**Tools:** Outlines, Guidance, llama.cpp grammars, instructor, LMQL.

## Speculative Decoding

A technique to speed up inference without changing the output distribution:

### Algorithm

1. A small, fast **draft model** generates $k$ candidate tokens
2. The large **target model** verifies all $k$ tokens in a single forward pass (parallel)
3. Accept tokens from the draft model as long as they match the target's distribution
4. Reject at the first mismatch, resample from the adjusted distribution

**Result:** 2-3x faster generation with mathematically identical output distribution.

**AI connection:** Used in production at Google (PaLM), Meta (Llama), and others. The draft model can be a smaller version of the same architecture or a separate lightweight model.

## Decoding Strategy Comparison

| Strategy | Deterministic? | Quality | Diversity | Best For |
|----------|---------------|---------|-----------|----------|
| Greedy | Yes | Moderate | None | Debugging, structured output |
| Beam search | Yes | High (translation) | Low | Translation, summarization |
| Temperature sampling | No | Varies with $T$ | Controllable | General text generation |
| Top-k | No | Good | Moderate | When a fixed vocabulary slice is OK |
| Top-p (nucleus) | No | Good | Adaptive | Open-ended generation (standard) |
| Min-p | No | Good | Adaptive | Open-ended generation (newer) |

## Practical API Parameters

When calling LLM APIs, common parameter combinations:

| Task | temperature | top_p | Notes |
|------|-------------|-------|-------|
| Deterministic extraction | 0 | 1 | Greedy; most reproducible |
| Factual Q&A | 0-0.3 | 0.9 | Low creativity |
| Conversational | 0.7 | 0.9-0.95 | Balanced |
| Creative writing | 1.0+ | 0.95 | High diversity |
| Code generation | 0-0.2 | 0.95 | Correctness priority |

**Note:** Setting temperature=0 is not always identical to greedy — some implementations add tiny noise for numerical stability. For perfect determinism, use a fixed seed where available.
