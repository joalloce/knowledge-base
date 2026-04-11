# Working with LLM APIs

Using the Anthropic SDK, OpenAI SDK, and related tools for building AI applications — structured outputs, streaming, tool use, and best practices.

## Anthropic SDK (Claude)

### Setup

```bash
pip install anthropic
```

```python
import anthropic

client = anthropic.Anthropic()   # Uses ANTHROPIC_API_KEY env var
```

### Basic Completion

```python
message = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    messages=[
        {"role": "user", "content": "Explain gradient descent in one paragraph."}
    ]
)
print(message.content[0].text)
```

### System Prompts and Multi-Turn

```python
message = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    system="You are a senior ML engineer. Be concise and technical.",
    messages=[
        {"role": "user", "content": "What's the difference between Adam and AdamW?"},
        {"role": "assistant", "content": "AdamW decouples weight decay from the gradient update..."},
        {"role": "user", "content": "When should I prefer one over the other?"}
    ]
)
```

### Streaming

```python
with client.messages.stream(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Write a Python function for cosine similarity."}]
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
```

### Tool Use (Function Calling)

```python
import json

tools = [
    {
        "name": "get_weather",
        "description": "Get the current weather for a location",
        "input_schema": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "City and state, e.g. 'San Francisco, CA'"
                },
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature unit"
                }
            },
            "required": ["location"]
        }
    }
]

message = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    tools=tools,
    messages=[{"role": "user", "content": "What's the weather in Tokyo?"}]
)

# Check if the model wants to use a tool
for block in message.content:
    if block.type == "tool_use":
        tool_name = block.name
        tool_input = block.input      # {"location": "Tokyo, Japan"}
        tool_use_id = block.id

        # Execute the tool (your implementation)
        result = get_weather(**tool_input)

        # Send the result back
        followup = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1024,
            tools=tools,
            messages=[
                {"role": "user", "content": "What's the weather in Tokyo?"},
                {"role": "assistant", "content": message.content},
                {"role": "user", "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": json.dumps(result)
                    }
                ]}
            ]
        )
```

### Vision (Image Input)

```python
import base64

# From file
with open("chart.png", "rb") as f:
    image_data = base64.standard_b64encode(f.read()).decode()

message = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    messages=[{
        "role": "user",
        "content": [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": image_data
                }
            },
            {"type": "text", "text": "Describe this chart."}
        ]
    }]
)
```

### Async Client

```python
import asyncio

async_client = anthropic.AsyncAnthropic()

async def generate(prompt):
    message = await async_client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}]
    )
    return message.content[0].text

# Run multiple in parallel
async def main():
    prompts = ["Explain PCA", "Explain SVD", "Explain LoRA"]
    results = await asyncio.gather(*[generate(p) for p in prompts])
    return results
```

## OpenAI SDK

### Setup

```bash
pip install openai
```

```python
from openai import OpenAI

client = OpenAI()   # Uses OPENAI_API_KEY env var
```

### Basic Completion

```python
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain attention in transformers."}
    ],
    temperature=0.7,
    max_tokens=1024
)
print(response.choices[0].message.content)
```

### Structured Outputs

```python
from pydantic import BaseModel

class Step(BaseModel):
    explanation: str
    output: str

class Solution(BaseModel):
    steps: list[Step]
    final_answer: str

response = client.beta.chat.completions.parse(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Solve 8x + 7 = -23"}],
    response_format=Solution
)
solution = response.choices[0].message.parsed
print(solution.final_answer)
```

### Embeddings

```python
response = client.embeddings.create(
    model="text-embedding-3-small",
    input=["Hello world", "Goodbye world"],
    dimensions=512           # Optional: reduce dimensions
)
embeddings = [e.embedding for e in response.data]
```

### Tool Use

```python
tools = [{
    "type": "function",
    "function": {
        "name": "search_database",
        "description": "Search the product database",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "category": {"type": "string", "enum": ["electronics", "clothing"]}
            },
            "required": ["query"]
        }
    }
}]

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Find me wireless headphones"}],
    tools=tools
)

if response.choices[0].message.tool_calls:
    tool_call = response.choices[0].message.tool_calls[0]
    args = json.loads(tool_call.function.arguments)
    # Execute and continue conversation...
```

## API Comparison

| Feature | Anthropic (Claude) | OpenAI (GPT) |
|---------|-------------------|--------------|
| Auth | `ANTHROPIC_API_KEY` | `OPENAI_API_KEY` |
| System prompt | Separate `system` parameter | System message in messages array |
| Response format | `message.content[0].text` | `response.choices[0].message.content` |
| Streaming | `.messages.stream()` context manager | `stream=True` parameter |
| Tool use | `tools` parameter, `tool_use` blocks | `tools` parameter, `tool_calls` |
| Vision | Base64 or URL in message content | Base64 or URL in message content |
| Structured output | Tool use with schema | `response_format` with Pydantic |

## Best Practices

### Retry Logic

```python
import anthropic
from tenacity import retry, wait_exponential, retry_if_exception_type

@retry(
    wait=wait_exponential(min=1, max=60),
    retry=retry_if_exception_type((
        anthropic.RateLimitError,
        anthropic.APIConnectionError,
        anthropic.InternalServerError,
    ))
)
def call_claude(prompt):
    return client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}]
    )
```

### Cost Management

| Strategy | Implementation |
|----------|---------------|
| Track token usage | Log `message.usage.input_tokens` and `output_tokens` |
| Use cheaper models first | Route simple tasks to Haiku, complex to Opus |
| Cache responses | Hash the prompt + model, cache in Redis/SQLite |
| Limit max_tokens | Set appropriate limits per use case |
| Batch requests | Use async for parallel calls |

### Prompt Caching (Anthropic)

```python
# Mark reusable content with cache_control
message = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    system=[{
        "type": "text",
        "text": long_system_prompt,
        "cache_control": {"type": "ephemeral"}
    }],
    messages=[{"role": "user", "content": "Short question about the system prompt"}]
)
# Subsequent calls with the same cached prefix are cheaper and faster
```

## LiteLLM (Universal Interface)

A single interface for 100+ LLM providers:

```python
from litellm import completion

# Same interface, different providers
response = completion(model="claude-sonnet-4-20250514", messages=[...])
response = completion(model="gpt-4o", messages=[...])
response = completion(model="ollama/llama3.1", messages=[...])

# Built-in retry, fallback, and load balancing
from litellm import Router
router = Router(model_list=[
    {"model_name": "main", "litellm_params": {"model": "claude-sonnet-4-20250514"}},
    {"model_name": "fallback", "litellm_params": {"model": "gpt-4o"}},
])
```

## Local Models (Ollama)

```bash
# Install and run
ollama pull llama3.1
ollama serve
```

```python
# Use via OpenAI-compatible API
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

response = client.chat.completions.create(
    model="llama3.1",
    messages=[{"role": "user", "content": "Hello!"}]
)
```
