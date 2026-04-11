# Hugging Face Ecosystem

The central hub for open-source AI — models, datasets, tokenizers, and the libraries that tie them together.

## The Ecosystem

| Library | Purpose |
|---------|---------|
| `transformers` | Load and run pre-trained models (text, vision, audio) |
| `tokenizers` | Fast tokenization (Rust-backed) |
| `datasets` | Load, process, and stream datasets |
| `accelerate` | Distributed training with minimal code changes |
| `peft` | Parameter-efficient fine-tuning (LoRA, etc.) |
| `trl` | Training with reinforcement learning (RLHF, DPO) |
| `evaluate` | Standardized evaluation metrics |
| `huggingface_hub` | Upload/download models and datasets |

## Transformers Library

### Pipelines (Quickest Start)

```python
from transformers import pipeline

# Text generation
generator = pipeline("text-generation", model="meta-llama/Llama-3.1-8B-Instruct")
result = generator("Explain quantum computing in one sentence:", max_new_tokens=50)
print(result[0]["generated_text"])

# Sentiment analysis
classifier = pipeline("sentiment-analysis")
classifier("I love this product!")
# → [{'label': 'POSITIVE', 'score': 0.9998}]

# Named entity recognition
ner = pipeline("ner", aggregation_strategy="simple")
ner("Hugging Face is based in New York City.")
# → [{'entity_group': 'ORG', 'word': 'Hugging Face', ...},
#     {'entity_group': 'LOC', 'word': 'New York City', ...}]

# Embeddings
embedder = pipeline("feature-extraction", model="BAAI/bge-small-en-v1.5")
embeddings = embedder("Hello world", return_tensors=True)

# Zero-shot classification
classifier = pipeline("zero-shot-classification")
classifier("I need to pay my electricity bill",
           candidate_labels=["finance", "home", "technology"])
```

### Available Pipelines

| Pipeline | Task |
|----------|------|
| `text-generation` | Autoregressive generation (GPT, Llama) |
| `text2text-generation` | Encoder-decoder (T5, BART) |
| `fill-mask` | Masked language modeling (BERT) |
| `sentiment-analysis` | Text classification |
| `ner` | Token classification |
| `question-answering` | Extractive QA |
| `summarization` | Text summarization |
| `translation` | Machine translation |
| `feature-extraction` | Get embeddings |
| `zero-shot-classification` | Classify without training data |
| `image-classification` | Image classification |
| `automatic-speech-recognition` | Audio to text (Whisper) |

### Model + Tokenizer (Full Control)

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_name = "meta-llama/Llama-3.1-8B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="auto"          # Automatically distribute across GPUs
)

# Tokenize
messages = [{"role": "user", "content": "What is the capital of France?"}]
inputs = tokenizer.apply_chat_template(messages, return_tensors="pt")
inputs = inputs.to(model.device)

# Generate
with torch.no_grad():
    outputs = model.generate(
        inputs,
        max_new_tokens=256,
        temperature=0.7,
        top_p=0.9,
        do_sample=True
    )

# Decode
response = tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True)
print(response)
```

### Generation Parameters

| Parameter | Effect |
|-----------|--------|
| `max_new_tokens` | Maximum tokens to generate |
| `temperature` | Randomness (0 = greedy, > 1 = more random) |
| `top_p` | Nucleus sampling threshold |
| `top_k` | Top-k sampling |
| `do_sample` | Enable sampling (False = greedy/beam) |
| `num_beams` | Beam search width |
| `repetition_penalty` | Penalize repeated tokens |
| `stop_strings` | Stop generation at specific strings |

### AutoModel Classes

| Class | Use |
|-------|-----|
| `AutoModel` | Base model (hidden states output) |
| `AutoModelForCausalLM` | Text generation (GPT, Llama) |
| `AutoModelForSeq2SeqLM` | Encoder-decoder (T5, BART) |
| `AutoModelForSequenceClassification` | Text classification |
| `AutoModelForTokenClassification` | NER, POS tagging |
| `AutoModelForQuestionAnswering` | Extractive QA |

## Tokenizers

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")

# Basic tokenization
text = "Hello, how are you?"
tokens = tokenizer.tokenize(text)           # ['Hello', ',', ' how', ' are', ' you', '?']
ids = tokenizer.encode(text)                 # [128000, 9906, 11, 1268, 527, 499, 30]
decoded = tokenizer.decode(ids)              # "Hello, how are you?"

# Batch tokenization with padding and truncation
batch = tokenizer(
    ["Hello world", "This is a longer sentence that needs truncation"],
    padding=True,           # Pad shorter sequences
    truncation=True,        # Truncate to max_length
    max_length=512,
    return_tensors="pt"     # Return PyTorch tensors
)
# batch.input_ids, batch.attention_mask

# Chat template (for instruction-tuned models)
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is 2+2?"},
]
formatted = tokenizer.apply_chat_template(messages, tokenize=False)
```

### Tokenizer Types

| Type | Algorithm | Used By |
|------|-----------|---------|
| BPE | Byte-Pair Encoding | GPT, Llama, most modern LLMs |
| WordPiece | Similar to BPE | BERT |
| Unigram | Probabilistic | T5, ALBERT |
| SentencePiece | BPE or Unigram on raw text | Llama, multilingual models |

## Datasets Library

```python
from datasets import load_dataset

# Load from the Hub
dataset = load_dataset("imdb")
print(dataset)
# DatasetDict({
#     train: Dataset({features: ['text', 'label'], num_rows: 25000}),
#     test: Dataset({features: ['text', 'label'], num_rows: 25000})
# })

# Access data
dataset["train"][0]                          # First example
dataset["train"]["text"][:5]                 # First 5 texts

# Stream large datasets (no download)
dataset = load_dataset("allenai/c4", "en", split="train", streaming=True)
for example in dataset:
    print(example["text"][:100])
    break

# Load local files
dataset = load_dataset("json", data_files="data/*.jsonl")
dataset = load_dataset("parquet", data_files="data/train.parquet")
dataset = load_dataset("csv", data_files="data.csv")

# Map / filter / select
dataset = dataset.map(lambda x: {"length": len(x["text"])})   # Add column
dataset = dataset.filter(lambda x: x["length"] > 100)          # Filter rows
dataset = dataset.select(range(1000))                           # First 1000

# Tokenize a dataset
def tokenize_fn(examples):
    return tokenizer(examples["text"], truncation=True, max_length=512)

tokenized = dataset.map(tokenize_fn, batched=True)

# Convert to PyTorch format
tokenized.set_format("torch", columns=["input_ids", "attention_mask", "label"])
```

## Accelerate (Distributed Training)

Minimal code changes to go from single-GPU to multi-GPU/TPU:

```python
from accelerate import Accelerator

accelerator = Accelerator(mixed_precision="bf16")

# Wrap everything
model, optimizer, train_loader = accelerator.prepare(
    model, optimizer, train_loader
)

# Training loop (almost unchanged)
for batch in train_loader:
    outputs = model(**batch)
    loss = outputs.loss
    accelerator.backward(loss)     # Instead of loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

Launch with: `accelerate launch --num_processes 4 train.py`

## PEFT (Parameter-Efficient Fine-Tuning)

```python
from peft import LoraConfig, get_peft_model, TaskType

# Configure LoRA
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,                          # Rank
    lora_alpha=32,                 # Scaling factor
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],  # Which layers
)

# Apply to model
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# trainable params: 13,631,488 || all params: 8,043,163,648 || 0.17%

# Train normally — only LoRA weights are updated
# ...

# Save just the adapter
model.save_pretrained("my-lora-adapter")

# Load adapter on top of base model
from peft import PeftModel
base_model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B")
model = PeftModel.from_pretrained(base_model, "my-lora-adapter")
```

## Model Hub

```python
from huggingface_hub import HfApi, login

# Authenticate
login(token="hf_...")   # or set HF_TOKEN env var

# Upload a model
model.push_to_hub("username/my-model")
tokenizer.push_to_hub("username/my-model")

# Download files
from huggingface_hub import hf_hub_download
path = hf_hub_download("meta-llama/Llama-3.1-8B", "config.json")

# List models
api = HfApi()
models = api.list_models(filter="text-generation", sort="downloads", limit=10)
```

## Quantization for Inference

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

# 4-bit quantization (QLoRA-style)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",           # NormalFloat4
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True        # Nested quantization
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B-Instruct",
    quantization_config=bnb_config,
    device_map="auto"
)
# Model uses ~5GB instead of ~16GB
```

## Common Patterns

### Embedding Extraction

```python
from transformers import AutoTokenizer, AutoModel
import torch

tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
model = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5")

def get_embeddings(texts, model, tokenizer):
    inputs = tokenizer(texts, padding=True, truncation=True,
                       max_length=512, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    # Use [CLS] token or mean pooling
    embeddings = outputs.last_hidden_state[:, 0, :]  # CLS token
    # Normalize
    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
    return embeddings

emb = get_embeddings(["Hello world", "Hi there"], model, tokenizer)
similarity = (emb[0] @ emb[1]).item()  # Cosine similarity
```

### Text Classification Fine-Tuning

```python
from transformers import Trainer, TrainingArguments

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=64,
    learning_rate=2e-5,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    bf16=True,                        # Mixed precision
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tokenizer=tokenizer,
)

trainer.train()
```
