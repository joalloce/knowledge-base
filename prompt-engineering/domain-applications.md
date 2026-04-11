# Domain Applications

Prompt recipes for the most common real-world tasks — the patterns that work, the pitfalls to avoid, and concrete templates to adapt.

## Classification

Assigning inputs to a fixed set of categories.

### Template

```
Classify the following text into exactly one of these categories:
- billing: questions about charges, invoices, subscriptions, refunds
- technical: bugs, errors, installation, how-to questions
- account: login, password, profile, permissions
- other: anything not matching the above

Rules:
- Pick the single best fit.
- If ambiguous, prefer the more specific category.
- Output only the category name, nothing else.

Text: "I can't log in after I changed my password yesterday."
Category:
```

### Tips

| Tip | Why |
|-----|-----|
| **Define categories explicitly** | "technical support" vs "how-to" is ambiguous until you say so |
| **Include an "other" or "unknown" class** | Prevents forced miscategorization |
| **Use few-shot examples for edge cases** | Especially for hard-to-describe boundaries |
| **Set temperature=0** | Classification should be deterministic |
| **Return structured output for multi-label** | JSON `{"labels": ["A", "C"]}` |

### Multi-Label with Confidence

```
For each label, respond with "yes" or "no" and a confidence 0-1.
Output JSON: {"labels": [{"name": "billing", "applies": "yes", "confidence": 0.9}, ...]}
```

**Caution:** LLM confidence scores are poorly calibrated. Treat them as relative signals, not probabilities.

## Information Extraction

Pulling structured fields from unstructured text.

### Template (Tool-Use Flavor)

```python
tools = [{
    "name": "extract_invoice",
    "description": "Extract invoice data from the provided text.",
    "input_schema": {
        "type": "object",
        "properties": {
            "invoice_number": {"type": "string"},
            "date": {"type": "string", "description": "ISO 8601 format (YYYY-MM-DD)"},
            "total_amount": {"type": "number"},
            "currency": {"type": "string", "enum": ["USD", "EUR", "GBP", "JPY"]},
            "line_items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "description": {"type": "string"},
                        "quantity": {"type": "integer"},
                        "unit_price": {"type": "number"},
                    },
                    "required": ["description", "quantity", "unit_price"],
                },
            },
        },
        "required": ["invoice_number", "date", "total_amount", "currency", "line_items"],
    },
}]
```

### Handling Missing Fields

Don't let the model hallucinate. Make missing fields explicit:

```
If a field is not present in the text, return null for that field.
Never infer values you don't see in the source.
```

For required-but-missing cases, add a separate error channel:

```json
{"extracted": {...}, "warnings": ["date was not found in source"]}
```

### Grounding

For high-stakes extraction (legal, medical, financial), return the source span for each field:

```json
{"total_amount": 1250.00, "_source": "Total due: $1,250.00"}
```

This lets you verify extractions against the original text.

## Summarization

Condensing a longer text into a shorter one that preserves what matters.

### Key Decisions Before Writing the Prompt

| Decision | Example |
|----------|---------|
| **Length target** | 1 sentence, 3 bullets, 200 words |
| **Abstraction level** | Key facts, gist, decisions, action items |
| **Audience** | Expert, layperson, executive, downstream LLM |
| **Style** | Neutral, bullet points, first-person |
| **What to preserve** | Numbers, names, timeline, conclusions |
| **What to drop** | Examples, caveats, tangents |

### Template

```
Summarize the following article for {audience}.

Requirements:
- Maximum {length} words
- Include all named people, dates, and numerical figures
- Focus on {focus} — drop tangential examples
- Use a neutral tone
- Do not add information not present in the source

Article:
<article>
{text}
</article>

Summary:
```

### Variants

| Variant | Description |
|---------|-------------|
| **Abstractive** | Model rewrites in its own words (default LLM behavior) |
| **Extractive** | Pull verbatim sentences — use when faithfulness is critical |
| **Query-focused** | "Summarize this document *with respect to* the following question" |
| **Progressive** | For very long docs: map-reduce (summarize chunks, then summarize summaries) |
| **Bullet-point** | Enforced structure — easier to parse downstream |

### Map-Reduce for Long Documents

```python
def summarize_long(doc: str, chunk_size: int = 4000) -> str:
    chunks = split(doc, chunk_size)
    chunk_summaries = [llm_summarize(c) for c in chunks]
    return llm_summarize_summaries(chunk_summaries)
```

## Question Answering (with Context)

Answering questions using provided reference text — the core of RAG.

### Template

```
Answer the question using ONLY the information in the context below.

Rules:
- If the context doesn't contain the answer, respond: "I don't have enough information to answer that."
- Cite sources by including [source_id] after each claim.
- Do not use any knowledge outside the provided context.
- Keep the answer under 150 words unless more detail is explicitly needed.

<context>
{retrieved_chunks_with_source_ids}
</context>

Question: {user_question}
Answer:
```

### Anti-Hallucination Measures

- Explicit "I don't know" fallback — gives the model permission to abstain
- Require citations — forces grounding
- Temperature = 0 — reduces creative drift
- Post-generation verification pass: "does every claim appear in the context?"
- Distinct delimiters for context vs instruction vs question

### Citation Formats

```
The report was filed on March 15 [doc_3]. It cited rising costs as the primary factor [doc_7, doc_12].
```

For UI rendering, use IDs that map back to source chunks — not the text of the source itself (which wastes tokens and may hallucinate).

## Code Generation

Producing code from natural language requirements.

### Template

```
You are a Python engineer writing production-quality code.

Requirements:
- Target: Python 3.11+
- Use type hints
- No external dependencies beyond the standard library
- Include a one-line docstring
- Handle the edge case: empty input

Task: Write a function that takes a list of (name, score) tuples and returns
the names of the top 3 scorers, sorted by score descending, with ties broken alphabetically.

Return ONLY the code inside a single Python code block. No explanation.
```

### Tips

| Tip | Why |
|-----|-----|
| **Specify the language version and runtime** | "Python 3.11" is more reliable than "Python" |
| **State dependencies explicitly** | "use only stdlib" prevents pip-requiring answers |
| **Include edge cases** | Empty input, unicode, large input |
| **Ask for one thing at a time** | "Write the function *and* tests *and* explain" usually degrades all three |
| **Provide interface examples** | Show a signature, a test input, an expected output |
| **For bug fixes: give the error message** | The stack trace is invaluable context |

### Code Review Pattern

```
Review the following code for:
1. Correctness bugs
2. Security issues (especially SQL injection, path traversal, unvalidated input)
3. Performance problems
4. Style violations per PEP 8

For each finding, output:
- Severity (critical / high / medium / low)
- Location (line number)
- Description
- Suggested fix

Format as JSON. If no issues, return an empty array.

<code>
{code}
</code>
```

## Translation

Converting text from one language to another.

### Template

```
Translate the following text from {source_language} to {target_language}.

Requirements:
- Preserve tone and register (this is a {formal/informal} text)
- Keep proper nouns unchanged unless there's a standard localized form
- Preserve formatting (line breaks, lists, code blocks)
- For idioms, prefer meaning over literal translation
- Do not add commentary or notes

Text:
{source}

Translation:
```

### Edge Cases

- **Untranslatable terms** — instruct how to handle (keep in source, add gloss, transliterate)
- **Code and markup** — must pass through unchanged
- **Pluralization and grammatical gender** — may need an instruction for the target language
- **Right-to-left scripts** — check that punctuation and numbers render correctly

## Creative Writing

Generating stories, copy, marketing text, or any open-ended creative output.

### Template

```
Write a {length} {genre} about {topic}.

Style requirements:
- Tone: {tone}
- Audience: {audience}
- Point of view: {pov}
- Key elements to include: {elements}
- Things to avoid: {avoid}

Do not add a title unless explicitly requested.
```

### Tips

| Tip | Why |
|-----|-----|
| **Higher temperature (0.7-1.0)** | Reward exploration and surprise |
| **Constrain the shape, not the content** | "Exactly 3 paragraphs" beats "make it interesting" |
| **Provide exemplar style** | "In the voice of author X" or paste a reference paragraph |
| **Avoid negative instructions** | Models latch onto the content of what you told them to avoid |
| **Iterate in the same conversation** | "Make it darker" works well turn-by-turn |

## Content Moderation / Classification of Sensitive Content

### Template

```
You are a content moderator. Classify the text below.

Categories:
- safe: no concerning content
- harassment: insults, threats, targeted abuse
- sexual: sexually explicit content
- self_harm: content promoting self-harm
- violence: graphic violence or incitement
- other_unsafe: other policy violations

For each category, output "yes" or "no". Also output an overall verdict: safe | unsafe.

Output JSON only.

Text: {input}
```

### Notes

- Always pair LLM moderation with a deterministic allowlist/denylist as a first pass
- LLM-based moderation has false positives and false negatives — never use as the sole gate
- Log all decisions for audit
- Consider using specialized moderation APIs (OpenAI Moderation, Perspective API) for policy alignment

## Data Transformation

Converting between formats or cleaning messy data.

### Template

```
Convert the following data from {input_format} to {output_format}.

Rules:
- Preserve all fields exactly
- Normalize dates to ISO 8601 (YYYY-MM-DD)
- Trim whitespace from string fields
- Set missing fields to null (not empty strings)
- If a row is malformed, include it in an "errors" array with a reason

Input:
{raw_data}

Output:
```

### When to Use an LLM vs Code

| Task | Tool |
|------|------|
| Parsing a well-specified format | Code (regex, AST, library) |
| Cleaning inconsistent human-entered data | LLM |
| Schema mapping with fuzzy field names | LLM |
| Exact arithmetic or aggregation | Code |
| Extracting entities from free text | LLM |
| Format conversion between CSV ↔ JSON ↔ XML | Code |

LLMs are best at the "fuzzy" parts. Don't use them for what a parser can do deterministically.

## Reasoning Tasks

Math, logic, word problems, multi-step analytical questions.

### Template

```
Solve the following problem step by step. Show your reasoning before giving the final answer.

Problem: {problem}

Reasoning:
...

Final answer: {answer}
```

### Tips

| Tip | Why |
|-----|-----|
| **Explicit CoT trigger** | "Let's think step by step" or "Show your reasoning" |
| **Separate thinking from answer** | Use XML tags or clear labels so you can parse just the answer |
| **Self-consistency for high-stakes** | Run 5-40 samples, majority vote |
| **Use a reasoning-optimized model** | Extended thinking modes are worth the cost for hard problems |
| **Verify symbolically when possible** | For math: plug the answer back into the problem |

### Verifier Pattern

```
First solve the problem. Then verify the answer by:
1. Re-reading the problem
2. Checking each reasoning step
3. Substituting the answer back into the original constraints

If verification fails, try again.
```

## Agent / Tool Use

Giving the model tools to interact with the world. Covered in depth in `ai-research/modern-ai.md`; prompt-level considerations here:

### System Prompt Template

```
You are an assistant with access to the following tools:
- search_docs(query): search internal documentation
- read_file(path): read a file from the codebase
- run_tests(path): run tests for a given path

Guidelines:
- Call tools when you need information you don't have. Don't guess.
- Chain tool calls as needed — for example, search for a relevant file before reading it.
- After each tool call, reflect on the result before deciding the next action.
- When you have enough information, provide the final answer to the user.
- Never call a tool with a fabricated argument; if you're unsure, ask the user.
```

### Loop Budget

Always cap the number of tool-use iterations. Without a budget, an agent can loop indefinitely on a task it can't solve.

```python
MAX_STEPS = 10
for step in range(MAX_STEPS):
    response = llm(history)
    if response.stop_reason == "end_turn":
        return response
    for tool_call in response.tool_calls:
        result = execute_tool(tool_call)
        history.append(result)
raise BudgetExceeded(f"Agent did not finish within {MAX_STEPS} steps")
```

## Meta-Table: Domain → Technique Mapping

| Domain | Best Techniques | Temperature | Key Gotcha |
|--------|-----------------|-------------|------------|
| Classification | Few-shot, structured output | 0 | Ambiguous class boundaries |
| Extraction | Tool use / JSON schema | 0 | Hallucinated fields |
| Summarization | Explicit length + audience | 0.2-0.5 | Dropping important details |
| QA over context | RAG + citations + "say unknown" | 0 | Hallucinated facts |
| Code gen | Interface examples + constraints | 0-0.2 | Wrong language version |
| Translation | Style constraints | 0.2 | Losing tone/register |
| Creative writing | High temp + style exemplars | 0.7-1.0 | Generic output |
| Moderation | Classification + deterministic rules | 0 | False negatives |
| Data transform | Clear rules + error channel | 0 | Silent corruption |
| Reasoning | CoT + self-consistency | 0-0.7 (consistency) | Subtle arithmetic errors |
| Agents | System prompt + tool use + loop budget | 0-0.3 | Infinite loops, runaway tool calls |
