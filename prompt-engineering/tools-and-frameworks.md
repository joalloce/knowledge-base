# Tools and Frameworks

The ecosystem of libraries, platforms, and techniques for building, managing, and optimizing prompts programmatically.

## The Landscape

| Category | Examples | Main Value |
|----------|----------|------------|
| **Orchestration frameworks** | LangChain, LlamaIndex, Haystack | Chains, agents, retrieval, tool use |
| **Programming models** | DSPy, Outlines, LMQL | Treat prompts as compilable programs |
| **Constrained generation** | Outlines, Guidance, Instructor, jsonformer | Enforce output schemas at the token level |
| **Prompt management** | Langfuse, Helicone, PromptLayer, Humanloop, Weights & Biases Prompts | Version, test, monitor prompts in production |
| **Evaluation** | Ragas, DeepEval, Promptfoo, OpenAI Evals, TruLens | Systematic prompt testing |
| **Optimization** | DSPy compilers, OPRO, APE, TextGrad | Automated prompt improvement |
| **Playgrounds** | Anthropic Console, OpenAI Playground, Vercel AI Playground | Interactive iteration |

You rarely need all of them. Start with the minimum and add tools when you feel specific pain.

## Orchestration Frameworks

### LangChain

The most popular LLM framework. Provides abstractions for prompts, chains, agents, memory, retrievers, and tool use.

```python
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful {role}."),
    ("user", "{question}"),
])
llm = ChatAnthropic(model="claude-sonnet-4-5-20250929")

chain = prompt | llm | StrOutputParser()
result = chain.invoke({"role": "Python expert", "question": "What is a decorator?"})
```

**Strengths:** massive ecosystem, integrations with everything, active community, rich agent patterns.

**Criticisms:** high abstraction overhead, frequent breaking changes, debugging can be painful when chains get deep. Many teams start with LangChain and later drop it for direct SDK calls once their patterns stabilize.

### LlamaIndex

Focused specifically on connecting data to LLMs — strong on indexing, retrieval, and RAG patterns.

```python
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader

docs = SimpleDirectoryReader("./data").load_data()
index = VectorStoreIndex.from_documents(docs)
query_engine = index.as_query_engine()
response = query_engine.query("What are the key findings?")
```

**Strengths:** RAG-first design, rich query engines (sub-question, hierarchical, multi-step), excellent for document-heavy applications.

**When to prefer over LangChain:** if your main use case is retrieval over structured and unstructured data.

### Haystack

Production-oriented NLP/LLM framework from deepset. Emphasizes composable pipelines and production observability.

```python
from haystack import Pipeline
from haystack.components.builders import PromptBuilder
from haystack.components.generators import AnthropicGenerator

pipeline = Pipeline()
pipeline.add_component("prompt", PromptBuilder(template="Summarize: {{ doc }}"))
pipeline.add_component("llm", AnthropicGenerator(model="claude-sonnet-4-5-20250929"))
pipeline.connect("prompt", "llm")
```

**When to prefer:** teams coming from traditional NLP backgrounds; strong pipeline/DAG mental model.

## Programming Models

### DSPy

Treats prompts as *programs* that can be compiled and optimized against metrics — a paradigm shift from string-wrangling.

```python
import dspy

class GenerateAnswer(dspy.Signature):
    """Answer the question using the retrieved context."""
    context = dspy.InputField()
    question = dspy.InputField()
    answer = dspy.OutputField(desc="often between 1 and 5 words")

class RAG(dspy.Module):
    def __init__(self, num_passages=3):
        self.retrieve = dspy.Retrieve(k=num_passages)
        self.generate_answer = dspy.ChainOfThought(GenerateAnswer)

    def forward(self, question):
        context = self.retrieve(question).passages
        return self.generate_answer(context=context, question=question)

# Compile — DSPy finds few-shot examples and prompt tweaks that maximize your metric
compiled_rag = dspy.BootstrapFewShot(metric=accuracy_metric).compile(
    RAG(), trainset=train_examples
)
```

**Key idea:** you write the *structure* (signatures and modules), the compiler searches for the best prompt realization. This replaces a lot of manual prompt engineering with optimization.

**When to use:** complex pipelines where you can define a numeric metric and have labeled examples.

### Outlines

Constrained generation at the token level. Forces the model to produce outputs that match a regex, grammar, or Pydantic schema.

```python
from outlines import models, generate
from pydantic import BaseModel

class Character(BaseModel):
    name: str
    age: int
    class_: str

model = models.transformers("meta-llama/Llama-3.1-8B-Instruct")
generator = generate.json(model, Character)
result = generator("Create a fantasy character.")
# → Character(name="...", age=..., class_="...")
```

**How it works:** at each generation step, Outlines masks out tokens that would violate the constraint. Output is *guaranteed* to match the schema — not just statistically likely to.

**Limitation:** requires access to token logits, so it works with open-source models or providers that expose logit biasing. Not available through most hosted APIs.

### LMQL

A query language for LLMs — SQL-like syntax for multi-step prompting with constraints.

```
argmax
    "Analyze this review: {review}\n"
    "Sentiment: [SENTIMENT]\n"
    "Reasoning: [REASONING]"
where
    SENTIMENT in ["positive", "negative", "neutral"]
    and len(TOKENS(REASONING)) < 50
```

**Use case:** research prototyping of complex constrained prompts. Less common in production.

### Instructor

A lightweight wrapper around OpenAI/Anthropic SDKs that validates responses against Pydantic models with automatic retries.

```python
import instructor
from pydantic import BaseModel
from anthropic import Anthropic

class UserInfo(BaseModel):
    name: str
    age: int

client = instructor.from_anthropic(Anthropic())

user = client.messages.create(
    model="claude-sonnet-4-5-20250929",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Extract: Sarah is 32 years old"}],
    response_model=UserInfo,
)
```

**When to use:** you want Pydantic validation + automatic retry on parse failure + minimal boilerplate. Much smaller footprint than LangChain for structured output use cases.

## Constrained Generation

Covered briefly above — the core idea deserves its own section because it's one of the highest-leverage techniques in production.

### Why Constrain

Without constraints, models produce invalid JSON ~5-15% of the time even with good prompts. Constrained generation drops this to 0%. For high-volume extraction pipelines, this is the difference between "add retry logic and error handling" and "it just works."

### Approaches

| Approach | Where It Runs | Works With |
|----------|---------------|------------|
| **Token-level masking** (Outlines, Guidance) | Local inference or providers with logit bias | Open-source models, some API providers |
| **Provider-native structured output** (OpenAI Structured Outputs, Anthropic tool use) | Provider backend | Major hosted APIs |
| **Post-hoc validation + retry** (Instructor) | Client-side | Any provider |
| **Grammar-constrained decoding** (llama.cpp GBNF, vLLM) | Local inference | Open-source models |

For most production work on hosted APIs, use **tool use as structured output** (Claude) or **native structured outputs** (OpenAI). For local models, **Outlines** or **Guidance**.

## Prompt Management Platforms

Once you have more than ~5 prompts in production, storing them as strings in application code becomes painful. Dedicated platforms provide:

- Version history and rollback
- A/B testing and gradual rollout
- Environment promotion (dev → staging → prod)
- Non-engineer editing (PMs, SMEs)
- Usage analytics (cost, latency, failure rates)
- Tracing and debugging

### Langfuse

Open-source LLM engineering platform. Tracing, prompts, evals, metrics.

```python
from langfuse import Langfuse

langfuse = Langfuse()
prompt = langfuse.get_prompt("support_router", version=3)
compiled = prompt.compile(user_message="I can't log in")
```

**Strengths:** open-source, self-hostable, comprehensive tracing, good eval integration.

### Helicone

Proxy-based observability — drop in as a base URL and get logging, caching, rate limiting.

```python
from openai import OpenAI
client = OpenAI(base_url="https://oai.helicone.ai/v1", default_headers={"Helicone-Auth": "Bearer ..."})
```

**Strengths:** zero-code integration for observability; not primarily a prompt manager but adjacent.

### PromptLayer, Humanloop, Weights & Biases Prompts

Similar categories — each has its own strengths around collaboration, evaluation, and integration with training pipelines. Choice often comes down to team preference and existing tooling.

### Roll-Your-Own

For small teams, a git repository of YAML prompt files with a simple loader is often enough:

```yaml
# prompts/support_router.yaml
version: 3
model: claude-sonnet-4-5-20250929
temperature: 0
system: |
  You are a routing assistant...
template: |
  User message: {{ user_message }}
  Category:
```

Pair with a `prompts.py` loader, unit tests, and CI that runs the eval set on every commit. No extra infra, full git history, easy to audit.

## Evaluation Frameworks

### Promptfoo

CLI-based prompt testing. Write test cases as YAML, run them against multiple prompts and providers.

```yaml
prompts:
  - "Classify this: {{input}}. Category:"
  - "file://prompts/v2.txt"

providers:
  - anthropic:messages:claude-sonnet-4-5-20250929
  - openai:chat:gpt-4o

tests:
  - vars:
      input: "I need a refund"
    assert:
      - type: contains
        value: "billing"
  - vars:
      input: "How do I install?"
    assert:
      - type: equals
        value: "technical"
```

**Strengths:** fast, git-friendly, built for A/B comparison, integrates with CI.

### Ragas

RAG-specific evaluation. Metrics for faithfulness, answer relevancy, context precision, context recall.

```python
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy

scores = evaluate(dataset, metrics=[faithfulness, answer_relevancy])
```

See `python-for-ai/rag-implementation.md` for a full example.

### DeepEval

Pytest-style LLM testing. Define test cases, assert on LLM-as-judge metrics.

```python
from deepeval import assert_test
from deepeval.metrics import AnswerRelevancyMetric

def test_case():
    metric = AnswerRelevancyMetric(threshold=0.7)
    test_case = LLMTestCase(input="...", actual_output="...", expected_output="...")
    assert_test(test_case, [metric])
```

### OpenAI Evals

OpenAI's open-source framework for building and running evals. General-purpose but tilted toward OpenAI models.

### TruLens

Focused on RAG and agent evaluation, with instrumentation and tracing baked in.

## Automated Prompt Optimization

A newer category: frameworks that treat the prompt as a variable and optimize it against a metric, the way you'd train a model.

### DSPy Compilers

Given a module, a metric, and a training set, DSPy searches over few-shot example selections and prompt rewrites to maximize the metric.

```python
from dspy.teleprompt import BootstrapFewShot, MIPRO

teleprompter = BootstrapFewShot(metric=my_metric)
compiled = teleprompter.compile(student=my_module, trainset=examples)
```

**Result:** a module with optimized few-shot examples and prompts baked in.

### OPRO (Optimization by PROmpting)

Yang et al. (2023) — use an LLM to iteratively propose better prompts given previous prompt scores.

```
Meta-prompt to the optimizer LLM:
  I want to find a prompt that maximizes accuracy on the task.
  Previous prompts and their scores:
    "Let's think step by step." → 78%
    "Think carefully and show your work." → 81%
    "Let's solve this problem carefully, step by step." → 83%
  Propose a new prompt likely to score higher.
```

### APE (Automatic Prompt Engineer)

Zhou et al. (2022) — generates candidate prompts from examples, scores them, selects the best.

### TextGrad

Treats text as a differentiable quantity — uses LLM "gradients" (textual critique) to iteratively improve prompts.

**State of the art (as of 2026):** these techniques can beat hand-tuned prompts on well-defined tasks with good metrics. They're less useful for creative or open-ended tasks where "better" is hard to quantify.

## Playgrounds and Interactive Tools

Essential for early iteration — you don't want to run a full eval loop to try a single prompt tweak.

| Tool | Good For |
|------|----------|
| **Anthropic Console** | Claude-specific features (tool use, thinking, vision), built-in prompt generator |
| **OpenAI Playground** | GPT models, structured outputs, function calling |
| **Vercel AI Playground** | Side-by-side comparison across providers |
| **Jupyter / Colab** | Full flexibility, reproducibility, can export to scripts |

**Anti-pattern:** doing extensive prompt engineering in a playground and then pasting the result into application code with no version history. Always commit the final prompt to your repo with tests.

## Choosing Your Stack

You don't need every tool. A reasonable starter stack for a serious production application:

| Concern | Tool |
|---------|------|
| **Prompts** | YAML files in git |
| **SDK** | Anthropic / OpenAI direct (no framework) |
| **Structured output** | Tool use (Claude) or Instructor |
| **Retrieval** | LlamaIndex or direct vector DB client |
| **Evaluation** | Promptfoo in CI + custom pytest with LLM-as-judge |
| **Observability** | Langfuse or Helicone |
| **RAG metrics** | Ragas |

Add DSPy, Outlines, or dedicated prompt management only when you feel specific pain they'd solve.

## Anti-Patterns

| Anti-pattern | Why it hurts |
|--------------|--------------|
| **Framework-first design** | You end up contorting your problem to fit the framework's abstractions |
| **Using LangChain for a single API call** | Direct SDK is shorter and clearer |
| **Writing prompts in Python f-strings with no template layer** | No versioning, no testing, no non-engineer edits |
| **Optimizing prompts with no eval set** | You're overfitting to whatever example you last looked at |
| **Ignoring observability until something breaks** | You can't debug what you didn't log |
| **Mixing prompt logic into business logic** | Makes prompts untestable in isolation |

## Cross-References

- SDK usage patterns → `python-for-ai/llm-apis.md`
- RAG implementation end-to-end → `python-for-ai/rag-implementation.md`
- Vector DBs and retrieval infra → `ai-tools-and-platforms/`
- Evaluation mindset → [evaluation-and-iteration.md](evaluation-and-iteration.md)
