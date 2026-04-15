# Fine-Tuning Platforms

Services and tools for customizing LLMs on your own data — from managed API-based fine-tuning to self-hosted training.

## Platform Comparison

| Platform | Supported Techniques | Models | Infrastructure | Pricing |
|----------|---------------------|--------|----------------|---------|
| OpenAI | Full fine-tune (SFT) | GPT-4o-mini, GPT-3.5 | Managed | Per-training-token |
| Together AI | LoRA, full fine-tune | Llama, Mistral, others | Managed | Per-GPU-hour |
| Fireworks AI | LoRA | Llama, Mistral, others | Managed | Per-GPU-hour |
| HF AutoTrain | LoRA, full, DPO | Any HF model | Managed or local | Pay-per-use or free |
| Axolotl | LoRA, QLoRA, full, DPO | Any HF model | Self-hosted | GPU cost only |
| Unsloth | LoRA, QLoRA | Llama, Mistral, Phi, Gemma | Self-hosted | Free (open source) |

## When to Fine-Tune

Fine-tuning is appropriate when:

| Signal | Fine-Tune? |
|--------|-----------|
| Model doesn't know your domain vocabulary | Yes |
| Need consistent output format | Maybe (try structured output first) |
| Need to change model behavior/tone | Yes |
| Need to add knowledge | No (use RAG instead) |
| Prompting gets you 90% there | Usually not worth it |
| Need to distill a large model's behavior into a smaller one | Yes |

## Data Preparation

### Format

Most platforms expect JSONL with conversation format:

```json
{"messages": [
  {"role": "system", "content": "You are a helpful assistant."},
  {"role": "user", "content": "What is X?"},
  {"role": "assistant", "content": "X is..."}
]}
```

### Data Quality Guidelines

| Guideline | Why |
|-----------|-----|
| 50-1000 high-quality examples | More data isn't always better; quality matters most |
| Diverse examples | Avoid overfitting to narrow patterns |
| Realistic system prompts | Match what you'll use in production |
| Consistent formatting | The model learns format from examples |
| No contradictions | Conflicting examples confuse the model |

## OpenAI Fine-Tuning

Fully managed. Upload a JSONL file, create a fine-tuning job, get a custom model endpoint.

### Process

1. Prepare data in chat format (JSONL)
2. Upload file via API
3. Create fine-tuning job (specify model, hyperparameters)
4. Monitor training metrics
5. Use the fine-tuned model via the same API

### Supported Models

- GPT-4o-mini (recommended starting point)
- GPT-3.5 Turbo

### Key Features

- **Epoch control**: set number of training epochs
- **Learning rate multiplier**: adjust training speed
- **Evaluation**: built-in validation loss tracking
- **Inference**: same API, just change model name

## Together AI

Cloud platform for fine-tuning open-weight models with LoRA or full fine-tuning.

### Key Features

- **Wide model support**: Llama 3, Mistral, CodeLlama, and more
- **LoRA and full fine-tune**: choose based on budget and requirements
- **Custom evaluation**: integrate your own eval metrics
- **Inference hosting**: serve fine-tuned models directly

## Fireworks AI

Fast inference platform that also supports LoRA fine-tuning.

### Key Features

- **LoRA fine-tuning**: quick adapter training
- **LoRA serving**: serve multiple LoRA adapters on a single base model
- **Fast inference**: optimized serving after fine-tuning

## Hugging Face AutoTrain

Low-code fine-tuning that works in the browser or via CLI.

### Key Features

- **No-code UI**: upload data, select model, train
- **CLI/API**: `autotrain llm --model meta-llama/Llama-3.1-8B --data ./data`
- **Techniques**: SFT, DPO, ORPO, reward modeling
- **Push to Hub**: trained model goes directly to your HF account

## Axolotl

Open-source tool for fine-tuning LLMs with a YAML configuration file.

### Key Features

- **Config-driven**: define everything in a YAML file
- **Techniques**: LoRA, QLoRA, full fine-tune, DPO, RLHF
- **Flash Attention**: automatic optimization
- **Deduplication**: built-in training data deduplication
- **Multi-GPU**: supports FSDP and DeepSpeed

### Example Config

```yaml
base_model: meta-llama/Meta-Llama-3.1-8B
model_type: LlamaForCausalLM
load_in_4bit: true
adapter: qlora
lora_r: 32
lora_alpha: 16
datasets:
  - path: ./data.jsonl
    type: sharegpt
micro_batch_size: 2
num_epochs: 3
learning_rate: 0.0002
optimizer: adamw_bnb_8bit
```

## Unsloth

Optimized training library that dramatically speeds up LoRA/QLoRA fine-tuning.

### Key Features

- **2x faster**: custom CUDA kernels for attention and MLP
- **70% less memory**: optimized memory management
- **Simple API**: wraps Hugging Face Transformers

### Supported Models

Llama 3, Mistral, Phi-3, Gemma, Qwen2 — optimized per-architecture.

```python
from unsloth import FastLanguageModel
model, tokenizer = FastLanguageModel.from_pretrained("unsloth/llama-3-8b-bnb-4bit")
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=16)
```

## Fine-Tuning Techniques Comparison

| Technique | Trainable Params | Memory | Quality | Speed |
|-----------|-----------------|--------|---------|-------|
| Full fine-tune | 100% | Very high (multi-GPU) | Best | Slowest |
| LoRA | ~0.1-1% | Moderate | Very good | Fast |
| QLoRA | ~0.1-1% | Low (4-bit base) | Good | Fast |
| DPO | ~0.1-1% (w/ LoRA) | Moderate | Good (for alignment) | Medium |

## Evaluation After Fine-Tuning

- **Held-out test set**: measure loss on unseen examples
- **Task-specific evals**: run your actual use case against the fine-tuned model
- **Regression testing**: compare against the base model on general tasks
- **Human evaluation**: have domain experts rate outputs
- **A/B testing**: deploy alongside base model and compare in production
