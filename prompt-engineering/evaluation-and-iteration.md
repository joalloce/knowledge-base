# Evaluation and Iteration

Prompts are code. They should be tested, versioned, and improved empirically — not by vibes. This file covers how to evaluate prompts, diagnose failures, and iterate without regressions.

## The Iteration Loop

```
┌─────────────────────────────────────────────────┐
│  1. Define the task and success criteria        │
│  2. Build an evaluation set                     │
│  3. Write an initial prompt                     │
│  4. Run prompt → measure → diagnose failures    │
│  5. Form a hypothesis → edit → re-evaluate      │
│  6. Compare old vs new → ship or revert         │
│  7. Monitor in production → expand the eval set │
└─────────────────────────────────────────────────┘
```

Skipping step 2 is the single biggest mistake in prompt engineering. Without a fixed eval set, "it seems better" is all you have — which means you're just picking the prompt that happens to pass the last example you tried.

## Defining Success Criteria

Before writing a prompt, answer these questions:

| Question | Example |
|----------|---------|
| What's the input distribution? | "Customer support emails, 50-500 tokens, 60% product questions, 30% billing, 10% complaints" |
| What does a perfect output look like? | "A JSON object with `intent`, `sentiment`, and `needs_escalation` fields" |
| What does a failure look like? | "Missing field, wrong intent class, hallucinated field, format broken" |
| Which failures are critical vs. acceptable? | "Wrong escalation flag is critical; mis-classified sub-intent is acceptable" |
| What's the target metric? | "F1 on intent ≥ 0.90, escalation precision ≥ 0.95" |
| What's the budget? | "<500ms p50 latency, <$0.005 per request" |

If you can't answer these, stop and figure them out — the prompt itself is a secondary problem.

## Building an Evaluation Set

An eval set is a fixed collection of `(input, expected_output)` pairs (or `(input, rubric)` for open-ended tasks) that you run every prompt variant against.

### Good Eval Sets Are:

- **Fixed** — same inputs every run, so results are comparable
- **Diverse** — cover common cases *and* edge cases, not just easy ones
- **Adversarial** — include inputs that have broken past prompts
- **Versioned** — committed to your repo, not floating in a notebook
- **Graded** — each example has an expected answer, a rubric, or both

### Size Guidance

| Eval set size | Good for |
|---------------|----------|
| 5-10 | Quick sanity checks during early iteration |
| 30-50 | Catching most regressions during development |
| 100-500 | Deciding whether to ship a new prompt version |
| 1000+ | Reliable A/B comparisons and benchmark-style reporting |

You rarely need thousands. A well-curated 50-example set with good coverage beats 10,000 random samples.

### Sources of Eval Data

| Source | Pros | Cons |
|--------|------|------|
| **Real production logs** | Realistic distribution | Privacy, labeling cost |
| **Handwritten examples** | Full control, good coverage | Bias toward easy cases |
| **Synthetic (LLM-generated)** | Cheap, scalable | May miss real failure modes |
| **Edge cases from bug reports** | Directly address known failures | Small |
| **Public benchmarks** | Standardized comparison | Rarely match your task exactly |

**Recommended pattern:** start with 20 handwritten examples, add real failures as they come in, occasionally use synthetic generation to fill coverage gaps.

## Evaluation Metrics

How you score a prompt depends on what the task produces.

### Structured / Classification Outputs

Use standard ML metrics:

| Metric | When |
|--------|------|
| **Exact match** | JSON extraction, single-answer QA |
| **Field-level accuracy** | Structured extraction with multiple fields |
| **Precision / recall / F1** | Classification (especially imbalanced) |
| **Confusion matrix** | To see *which* classes the prompt confuses |
| **Schema validity rate** | % of outputs that parse as valid JSON against the schema |

```python
def evaluate_extraction(preds: list[dict], golds: list[dict]) -> dict:
    n = len(preds)
    schema_valid = sum(1 for p in preds if is_valid(p))
    field_correct = {f: 0 for f in golds[0].keys()}
    for p, g in zip(preds, golds):
        for f in g:
            if p.get(f) == g[f]:
                field_correct[f] += 1
    return {
        "schema_valid_rate": schema_valid / n,
        "field_accuracy": {f: c / n for f, c in field_correct.items()},
    }
```

### Open-Ended Outputs

Exact match doesn't work for summaries, answers, or generated text. Options:

| Method | Description | Notes |
|--------|-------------|-------|
| **Reference-based (BLEU, ROUGE, BERTScore)** | Compare to a reference output | Weak signal for creative/open-ended tasks |
| **LLM-as-judge** | Another LLM scores the output against a rubric | Fast, cheap, scalable, but biased |
| **Pairwise preference** | LLM picks A vs B given the same rubric | More reliable than absolute scoring |
| **Human review** | Ground truth | Slow, expensive, but irreplaceable for high stakes |
| **Code-based checks** | Programmatic verifiers (compiles? passes tests? valid URL?) | Best signal when applicable |

### LLM-as-Judge

The workhorse of modern prompt evaluation.

```python
JUDGE_PROMPT = """
You are evaluating whether an assistant's answer meets these criteria:
{rubric}

Question: {question}
Answer: {answer}

Rate the answer on a scale of 1-5:
1 = completely wrong or off-topic
2 = partially correct but major issues
3 = mostly correct with minor issues
4 = correct with trivial issues
5 = fully correct and well-formed

Respond with JSON: {{"score": <int>, "reasoning": "<brief justification>"}}
"""
```

**Best practices:**
- Use a *different* (usually larger/better) model as the judge than the one being evaluated
- Break criteria into multiple binary checks instead of one 1-5 score ("is it factually correct?" + "is it on-topic?" + "is it the right format?")
- Include a few calibration examples in the judge prompt
- Validate the judge against human labels periodically
- Log judge reasoning so you can audit its decisions

### Pairwise Preference

```python
PAIRWISE_PROMPT = """
Given the question, which answer is better?

Question: {question}
Answer A: {answer_a}
Answer B: {answer_b}

Respond with one of: A, B, or TIE.
Consider: factual accuracy, relevance, clarity, completeness.
"""
```

**Key trick:** randomize which answer is labeled "A" vs "B" across runs. LLM judges are known to be biased toward position-A or position-B depending on the model.

## A/B Comparison

When you change a prompt, you want to know: does the new version actually improve things, and does it cause any regressions?

```python
def compare_prompts(prompt_v1: str, prompt_v2: str, eval_set: list) -> dict:
    results_v1 = [run(prompt_v1, ex) for ex in eval_set]
    results_v2 = [run(prompt_v2, ex) for ex in eval_set]

    score_v1 = score_all(results_v1, eval_set)
    score_v2 = score_all(results_v2, eval_set)

    regressions = [
        ex for ex, r1, r2 in zip(eval_set, results_v1, results_v2)
        if r1.correct and not r2.correct
    ]
    improvements = [
        ex for ex, r1, r2 in zip(eval_set, results_v1, results_v2)
        if not r1.correct and r2.correct
    ]

    return {
        "v1_score": score_v1,
        "v2_score": score_v2,
        "regressions": regressions,     # Examples v1 got right but v2 broke
        "improvements": improvements,    # Examples v2 fixed
    }
```

**The regression set is the most valuable output.** A prompt change that raises overall accuracy from 82% → 85% but silently breaks 3 examples that v1 handled correctly might not be a net win — especially if those 3 cover a critical user segment.

## Diagnosing Failures

When a prompt fails, resist the urge to immediately tweak it. First, classify the failure.

### Failure Taxonomy

| Category | Symptom | Typical Fix |
|----------|---------|-------------|
| **Instruction miss** | Model ignores a requirement | Move instruction later, use positive framing, add example |
| **Format drift** | Valid content, wrong shape | Use structured output / tool calling |
| **Hallucination** | Model invents a fact | Add RAG, add "say unknown" fallback, lower temperature |
| **Over-refusal** | Model refuses safe content | Clarify scope, add "it's OK to answer X" guidance |
| **Under-refusal** | Model answers unsafe content | Add explicit refusal examples, tighten rules |
| **Reasoning error** | Math/logic mistake | Add CoT, increase model size, use self-consistency |
| **Context overload** | Misses info in long prompts | Compress context, restructure positions |
| **Example leakage** | Model copies example verbatim | Use more diverse examples, add "do not copy examples" |
| **Temperature noise** | Outputs vary between runs | Set temperature=0 |
| **Tokenization artifact** | Weirdness at word boundaries | Rephrase the input or target token |

### The "Minimal Change" Principle

When iterating, change *one thing at a time*. If you edit the role, the examples, and the instruction order all in one pass, you can't tell which change helped and which hurt. Small, attributable edits compound; big rewrites lose institutional knowledge.

## Versioning Prompts

Prompts should be version-controlled artifacts, not strings floating in application code.

### What to Version

- The full prompt template (with placeholders for variables)
- The model ID (`claude-sonnet-4-5-20250929`, not `sonnet`)
- Sampling parameters (temperature, max_tokens, top_p)
- Tool definitions if tools are used
- Any post-processing code (parsers, validators)

### Storage Patterns

| Pattern | Good For |
|---------|----------|
| **YAML / JSON files in repo** | Small teams, simple prompts, git-based audit trail |
| **Dedicated prompt management platform** | Many prompts, non-engineers editing, A/B rollout |
| **Database-backed with migration tooling** | Runtime updates without deploys |

### Naming Versions

Use semantic versioning-style names tied to the eval set they pass:

```
support_router/v3.2
  - base: claude-sonnet-4-5-20250929, temp=0
  - eval: eval_set_v2 — F1 0.924, escalation precision 0.967
  - notes: added JSON schema tool call; fixes billing vs refund confusion
```

## Regression Testing

Treat prompt changes like code changes. CI runs the eval set on every commit.

```python
# Example: pytest-style prompt test
def test_support_router():
    eval_set = load("eval_set_v2.jsonl")
    results = [run_prompt("support_router", ex["input"]) for ex in eval_set]
    f1 = compute_f1(results, [ex["expected"] for ex in eval_set])
    assert f1 >= 0.92, f"Regression: F1 dropped to {f1:.3f}"
```

Run this on every PR that touches a prompt file. Fail loudly on regressions.

## Monitoring in Production

Evaluation doesn't stop at ship time. Real users will surface failures your eval set missed.

### What to Log

| Field | Use |
|-------|-----|
| Input / output | Debugging, building future eval examples |
| Prompt version ID | Which version produced this output |
| Model ID and parameters | Reproducibility |
| Token counts and cost | Budget tracking |
| Latency | SLOs |
| User feedback (thumbs up/down) | Signal for hard examples |
| Downstream outcome | Did the support ticket close? Was the email sent? |

### Alerting

- Sudden drop in JSON validity rate → schema drift, provider change, or prompt regression
- Sudden spike in "I don't know" outputs → retrieval is broken
- Sudden spike in output length → repetition loop or formatting breakage
- Sudden spike in cost → unintended verbose output or looping agent

### Closing the Loop

Each production failure should feed back into the eval set:
1. User flags a bad output
2. Engineer reproduces it, adds to eval set with expected output
3. Prompt is iterated until it passes
4. Regression test ensures this exact failure never reappears

## Anti-Patterns

| Anti-pattern | Why it fails | Better |
|--------------|--------------|--------|
| "Let me try this tweak real quick" | No baseline, no regression check | Run eval set before and after |
| Manually judging on 3 examples | Sample size too small to generalize | Use fixed eval set |
| Adding text because "it felt weak" | Prompts drift and bloat with no owner | Edit only in response to observed failures |
| Using the same model as judge as is being evaluated | Biased scoring, gaming | Use a stronger/different judge |
| Optimizing a single metric | Pareto fronts exist | Track multiple metrics; look at regression set |
| "Fixing" by rewriting from scratch | Loses all past institutional knowledge | Iterate from current best version |
| No version control on prompts | Can't reproduce past performance | YAML files in git, tied to eval results |
| Evaluating only on happy-path inputs | Production has edge cases | Include adversarial and rare cases |
