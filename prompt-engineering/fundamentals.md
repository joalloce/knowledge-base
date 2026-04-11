# Prompt Engineering Fundamentals

The vocabulary, mental model, and core controls behind every prompt — what they're made of, how the model interprets them, and which knobs actually matter.

## What Prompting Actually Is

A "prompt" is not magic. It's the input string (or structured message list) that conditions an autoregressive model's next-token distribution. Everything you write — instructions, examples, formatting, even whitespace — becomes context the model uses to predict the next token.

**The core insight:** the model has no goal beyond producing a likely continuation. Good prompting is the art of arranging context so that the most likely continuation is *also* the answer you want.

## Anatomy of a Prompt

Modern prompts are usually structured into discrete components:

| Component | Purpose | Example |
|-----------|---------|---------|
| **System message** | Persistent role, rules, persona | "You are a senior Python reviewer." |
| **Context / data** | Facts the model needs but doesn't know | Retrieved docs, user history, file contents |
| **Examples** | Shape format and style via demonstration | Few-shot input/output pairs |
| **Instruction** | What you want done | "Summarize the following email in one sentence." |
| **Input** | The thing being processed | The actual email text |
| **Output cue** | A nudge into the desired format | "Summary:" or `<answer>` |

A well-formed prompt rarely needs all six, but knowing the inventory helps you debug *which* part is failing.

### Minimal Template

```
[System]
You are a {role}. {behavioral rules}.

[Context]
{retrieved docs / background facts}

[Examples]
Input: {example input}
Output: {example output}

[Task]
{instruction}

Input: {actual input}
Output:
```

## Instruction Clarity

LLMs are surprisingly literal. Most prompt failures come from instructions that are ambiguous, contradictory, or missing implicit constraints.

### Rules of Thumb

| Bad | Better | Why |
|-----|--------|-----|
| "Make it good" | "Rewrite for a 10-year-old reader, max 100 words" | Define "good" with measurable criteria |
| "Don't be verbose" | "Answer in 1-2 sentences" | Positive constraints work better than negatives |
| "Summarize this" | "Extract the 3 key decisions from this meeting transcript" | Specify the abstraction level |
| "Use JSON" | "Output JSON matching schema {...}" | Show the exact shape |
| "Be accurate" | "If unsure, respond with 'unknown'" | Give a fallback action, not just a wish |

### Positive Framing Beats Negative

"Don't include URLs" tends to be less reliable than "Output only plain text without any URLs." Models often treat negation poorly because the salient token ("URLs") is still present in context.

## Role Prompting

Assigning a role establishes a probability prior. "You are a cybersecurity expert" doesn't grant the model new knowledge — it shifts the distribution toward responses that resemble how cybersecurity experts write.

### When Role Prompting Helps

- **Style and register:** technical vs. casual, terse vs. expansive
- **Implicit standards:** "as a code reviewer" enables conventions you'd otherwise need to enumerate
- **Domain anchoring:** signals which corpus of training data to weight toward

### When It Doesn't Help (or Hurts)

- For *factual recall*, role prompting has little measurable effect
- For *pure reasoning tasks* (math, logic), it can distract
- Overly elaborate personas ("You are the world's greatest...") add noise without measurable gain

**Empirical finding:** modern instruction-tuned models respond more to clear task instructions than to elaborate personas. Use roles to set tone, not to "unlock" capability.

## The Sampling Knobs

What the model produces depends not just on the prompt but on how tokens are sampled from its output distribution.

| Parameter | Range | Effect |
|-----------|-------|--------|
| `temperature` | 0.0 – 2.0 | Sharpens (low) or flattens (high) the next-token distribution |
| `top_p` | 0.0 – 1.0 | Nucleus sampling — sample from smallest set whose cumulative probability ≥ p |
| `top_k` | 1 – ∞ | Sample only from k highest-probability tokens |
| `max_tokens` | 1 – ∞ | Hard cap on output length |
| `stop` | list of strings | Halt generation at these substrings |
| `frequency_penalty` | -2.0 – 2.0 | Discourage tokens that already appeared (OpenAI-style) |
| `presence_penalty` | -2.0 – 2.0 | Discourage *any* repetition of seen tokens |

### Choosing Temperature

| Task | Temperature | Why |
|------|------------|-----|
| Classification, extraction, structured output | 0.0 | Determinism; minimize hallucinated formatting |
| Code generation (single best answer) | 0.0 – 0.2 | Slight noise can help escape bad local solutions |
| Q&A over retrieved context | 0.0 – 0.3 | Faithfulness > diversity |
| Brainstorming, creative writing | 0.7 – 1.0 | Reward exploration |
| Self-consistency / multi-sample reasoning | 0.5 – 0.8 | Need diverse samples to vote |

**Common mistake:** using temperature 0.7 for an extraction task and blaming the model when fields shift between runs.

## Tokens, Length, and Cost

Models don't see characters — they see tokens. A token is roughly 3-4 English characters or about ¾ of a word. This has practical implications:

- **Context windows are measured in tokens**, not characters. A 200K-token window ≈ 150K English words.
- **You pay per token** (input and output, often at different rates).
- **Long prompts are slow**: latency scales roughly linearly with input tokens, sometimes quadratically with attention.
- **Truncation is silent**: if you exceed the context window, the model just sees less. Always know your budget.

### Estimating Tokens

```python
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")  # GPT-4 family
n_tokens = len(enc.encode(my_prompt))
```

For Claude, divide character count by ~3.5 as a rough estimate, or use Anthropic's `count_tokens` API.

## Determinism Is Not Free

Even at `temperature=0`, LLM outputs are not always bit-identical across runs — floating-point non-determinism in matrix kernels, GPU batching, and provider-side load balancing all introduce small variations. For truly reproducible outputs:

- Fix the model version (`claude-sonnet-4-5-20250929`, not just `sonnet`)
- Set `seed` if your provider supports it (OpenAI does)
- Cache responses by prompt hash for repeated calls
- For evaluation, average over multiple runs rather than treating any single run as ground truth

## A Mental Model for Debugging

When a prompt isn't working, ask in this order:

1. **Is the instruction unambiguous?** Could a careful human follow it without guessing?
2. **Does the model have the information it needs?** No model can answer "what does my user prefer?" without being told.
3. **Is the output format pinned down?** Provide either a schema, an example, or both.
4. **Are sampling settings appropriate?** Temperature 0 for deterministic tasks, higher for creative ones.
5. **Is the model capable?** Some tasks require a more powerful model — no amount of prompting fixes that.

If none of the above resolves it, the issue is usually solved by techniques in [techniques.md](techniques.md) (few-shot, chain-of-thought) or [advanced-patterns.md](advanced-patterns.md) (chaining, decomposition).

## Universal Principles

| Principle | Practical Application |
|-----------|----------------------|
| **Be specific** | Replace adjectives with measurable constraints |
| **Show, don't tell** | One good example > three sentences of description |
| **Constrain the output space** | Schemas, enums, max lengths, allowed values |
| **Give an out** | Let the model say "I don't know" instead of fabricating |
| **Separate context from instruction** | Use delimiters (`---`, XML tags, headings) |
| **Put the most important content last** | Recent context has stronger influence in many models |
| **Iterate empirically** | Don't trust intuition — test on real examples |
