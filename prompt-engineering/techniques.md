# Prompting Techniques

The named techniques that form the vocabulary of modern prompt engineering — when to use each, what they cost, and how they actually work under the hood.

## Technique Landscape

| Technique | Extra Calls | Main Benefit | Main Cost |
|-----------|-------------|--------------|-----------|
| Zero-shot | 1 | Simplicity | Hit-or-miss on novel tasks |
| Few-shot (in-context) | 1 | Format/style control | Token bloat, example selection |
| Chain-of-thought (CoT) | 1 | Reasoning accuracy | More output tokens, slower |
| Zero-shot CoT | 1 | Reasoning with no examples | Less reliable than few-shot CoT |
| Self-consistency | N (typically 5-40) | Robustness on reasoning | N× cost and latency |
| Tree-of-thought (ToT) | Many | Search over reasoning paths | Complexity, cost |
| Least-to-most | Sequential chain | Decomposition of hard problems | Orchestration overhead |
| ReAct | Interleaved | Tool use + reasoning | Needs tool harness |
| Generated knowledge | 2 | Factuality on trivia/common-sense | Double call |
| Analogical prompting | 1 | Novel problems without hand-crafted examples | Quality of generated analogs |
| Step-back prompting | 2 | Abstraction before solving | Extra call |

## Zero-Shot Prompting

Ask the model to do the task with instructions only, no examples.

```
Classify the sentiment of this review as positive, negative, or neutral.

Review: "The shipping was fast but the product broke on day 2."
Sentiment:
```

**When it works:**
- Common tasks the model has seen thousands of times during training
- Tasks where the output space is small and unambiguous (yes/no, classification with named classes)
- Modern instruction-tuned models (Claude, GPT-4) on well-specified tasks

**When it fails:**
- Uncommon output formats
- Tasks with implicit conventions ("extract in our company's standard schema")
- Edge cases the instruction doesn't cover

## Few-Shot (In-Context) Learning

Show the model several input/output examples before the real input.

```
Input: "The shipping was fast but the product broke on day 2."
Output: {"sentiment": "mixed", "aspects": {"shipping": "positive", "product": "negative"}}

Input: "Absolutely love this. Worth every penny."
Output: {"sentiment": "positive", "aspects": {"overall": "positive"}}

Input: "The shipping was fast but the product broke on day 2."
Output:
```

**Key findings from the literature:**
- 2-5 examples usually captures most of the gain; more has diminishing returns
- **Example order matters** — models are biased toward the last example's label (recency bias)
- **Label distribution matters** — imbalanced example sets bias predictions
- Models copy *format* from examples more reliably than they copy *reasoning*
- Randomizing example order between runs can smooth out order effects

### Choosing Good Examples

| Strategy | When |
|----------|------|
| **Static curated set** | Stable tasks; easy to version and audit |
| **Nearest-neighbor retrieval** | Large example pool; examples retrieved by similarity to the query |
| **Diverse coverage** | When the task has multiple modes or edge cases to signal |
| **Hard negatives** | When you're trying to disambiguate subtle distinctions |

### Retrieval-Augmented Few-Shot

```python
# Pseudo-code: pick the k most similar examples to the query
def build_few_shot_prompt(query, example_pool, k=3):
    query_emb = embed(query)
    pool_embs = embed([ex["input"] for ex in example_pool])
    top_k = nearest(query_emb, pool_embs, k=k)
    examples = [example_pool[i] for i in top_k]
    return format_prompt(examples, query)
```

This often matches or beats static few-shot with far fewer tokens at inference time.

## Chain-of-Thought (CoT)

Ask the model to reason step-by-step before producing the final answer. The core paper (Wei et al., 2022) showed that this dramatically improves reasoning on arithmetic, commonsense, and symbolic tasks — but mainly in models above a certain scale.

### Few-Shot CoT

Each example in the prompt includes the reasoning trace:

```
Q: A shop has 23 apples. They use 20 to make pies and buy 6 more. How many do they have?
A: They start with 23 apples. After using 20 for pies, they have 23 - 20 = 3. After buying 6 more, they have 3 + 6 = 9.
The answer is 9.

Q: Sarah has 5 boxes. Each box has 8 pencils. She gives away 12 pencils. How many are left?
A:
```

### Zero-Shot CoT ("Let's think step by step")

Kojima et al. (2022) showed that a simple phrase unlocks much of the benefit without curated examples:

```
Q: Sarah has 5 boxes with 8 pencils each. She gives away 12. How many are left?
A: Let's think step by step.
```

This is weaker than few-shot CoT but nearly free and requires no example curation.

### Why CoT Works

One lens: the final answer is a hard-to-predict token. Producing intermediate reasoning tokens gives the model "scratch space" — each step's output conditions the next step, allowing a kind of computational depth that a single forward pass can't replicate. On modern reasoning-tuned models (Claude with extended thinking, o1-family), this is explicit and handled internally.

### Cost Warning

CoT can 3-10× your output tokens. For latency- or cost-sensitive deployments, consider:
- Hiding the reasoning inside a tag (e.g., `<thinking>...</thinking>`) and extracting only the final answer
- Using a cheaper model for CoT and a more expensive one for the final answer synthesis
- Applying CoT only on the hardest subset via an initial classifier

## Self-Consistency

Sample N independent CoT completions at non-zero temperature, then take the majority vote on the final answer.

```python
def self_consistency(prompt, n=10, temperature=0.7):
    answers = [llm(prompt, temperature=temperature).final_answer for _ in range(n)]
    return Counter(answers).most_common(1)[0][0]
```

**Key results (Wang et al., 2023):** on GSM8K, PaLM-540B jumped from ~56% (greedy CoT) to ~74% with self-consistency at N=40.

**When to use:** high-stakes reasoning, benchmark evaluation, tasks where you can verify the final answer has a discrete canonical form.

**When not to:** open-ended generation (no "answer" to vote on), real-time applications (N× latency), cost-sensitive deployments.

## Tree-of-Thought (ToT)

Instead of sampling flat reasoning chains, explore a *tree* of partial thoughts, using the model itself to evaluate which branches are promising.

```
1. Generate k candidate "first steps" for the problem
2. Score each (via the model acting as evaluator)
3. Expand the top-m into candidate next steps
4. Repeat until solved or budget exhausted
```

Yao et al. (2023) showed ToT beating CoT dramatically on puzzles like Game of 24 (74% vs 4% for GPT-4 with CoT).

**Practical considerations:**
- Drastically more expensive — dozens of calls per problem
- Requires a domain-specific notion of "promising partial solution"
- Much of the benefit has been absorbed into modern reasoning models (extended thinking)

## Least-to-Most Prompting

Decompose a hard problem into sub-problems, solve them in order, each step's answer feeding the next.

```
Original: "In a room of 30 people, what's the probability that at least two share a birthday?"

Step 1: What's the probability that all 30 have different birthdays?
  → (365/365) * (364/365) * ... * (336/365)
Step 2: How does P(at least 2 share) relate to P(all different)?
  → P(at least 2 share) = 1 - P(all different)
Step 3: Compute the final answer.
  → ~0.706
```

Often implemented as a two-prompt pipeline: first prompt decomposes, second prompt executes.

## ReAct (Reasoning + Acting)

Interleave reasoning steps with tool calls. The model produces "thought" tokens, then an action, observes the result, and thinks again.

```
Thought: I need to find when Einstein died.
Action: search("Albert Einstein death date")
Observation: April 18, 1955
Thought: Now I need his birth date.
Action: search("Albert Einstein birth date")
Observation: March 14, 1879
Thought: He lived from 1879 to 1955, so he was 76.
Final Answer: 76 years old
```

This is the conceptual ancestor of most modern agent loops. In current APIs, it's implemented via tool use: the model produces a `tool_use` block, the harness executes the tool, and the result is fed back as a `tool_result`. See `ai-research/modern-ai.md` for the agent connection.

## Generated Knowledge Prompting

For knowledge-intensive questions, first have the model generate relevant facts, then answer with those facts in context.

```
Step 1:
  Question: Would a ripe banana sink in water?
  Generate 3 relevant facts about bananas and density.

Step 2:
  Facts: [results from step 1]
  Question: Would a ripe banana sink in water?
```

Often outperforms asking directly, because it forces the model to surface relevant context before committing to an answer. In modern workflows, this is typically replaced by *real* retrieval (RAG) rather than generated knowledge.

## Analogical Prompting

Ask the model to generate its own few-shot examples — similar problems with solutions — before tackling the target problem. Useful when a hand-curated example set doesn't exist.

```
Problem: [target problem]

First, recall 3 similar problems you've seen and briefly solve each.
Then use the techniques to solve the target problem.
```

## Step-Back Prompting

Before answering a specific question, ask for the general principle.

```
Step 1: What are the general principles of ideal gas behavior?
Step 2: [Use those principles to answer the specific question.]
```

Zheng et al. (2023) showed meaningful gains on STEM and knowledge-heavy benchmarks.

## Chaining vs. Single-Prompt

Many of these techniques can be implemented as either a single prompt (cheaper, simpler) or as a multi-call chain (more controllable, often more accurate).

| Single Prompt | Chain |
|---------------|-------|
| One API call | Multiple API calls |
| Hard to inspect intermediate state | Easy to log each step |
| Cheaper, lower latency | More expensive |
| Failure mode is opaque | Failure can be localized to a stage |
| Limited by context window | Each stage has its own budget |

As a rule of thumb: start with the single-prompt version, move to a chain if you need observability, partial failure handling, or the task exceeds what one prompt can reliably do. See [advanced-patterns.md](advanced-patterns.md) for chaining patterns.

## Technique Selection Cheat Sheet

| Symptom | Try |
|---------|-----|
| Model ignores format instructions | Few-shot with exact output shape |
| Wrong answers on multi-step arithmetic | CoT or self-consistency |
| Hallucinated facts | Generated-knowledge → RAG |
| Task is too big for one prompt | Least-to-most / chaining |
| Task requires current info | ReAct / tool use |
| Need highest accuracy on reasoning, cost is OK | Self-consistency or ToT |
| Novel task with no examples | Zero-shot CoT or analogical |
| Subtle category distinctions | Few-shot with hard negatives |
