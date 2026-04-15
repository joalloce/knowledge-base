# Local and Open-Source LLMs

Running language models on your own hardware — open-weight models, local inference tools, and quantization formats.

## Why Run Locally

- **Privacy**: data never leaves your machine
- **Cost**: no per-token API charges after hardware investment
- **Offline**: works without internet
- **Customization**: full control over model, quantization, and serving
- **Experimentation**: try models freely without rate limits

## Local Inference Tools

| Tool | Interface | Backend | GPU Required | Best For |
|------|-----------|---------|-------------|----------|
| Ollama | CLI + HTTP API | llama.cpp | No (CPU ok, GPU faster) | Simplest setup |
| llama.cpp | CLI + server | Custom C++ | No (CPU ok) | Maximum control |
| LM Studio | GUI + local server | llama.cpp | No (CPU ok) | Non-technical users |
| vLLM | Python + OpenAI API | Custom CUDA | Yes | Production serving |
| ExLlamaV2 | Python | Custom CUDA | Yes | Fastest GPU inference |

## Ollama

The easiest way to run LLMs locally. One binary, one command.

### Quick Start

```bash
# Install
curl -fsSL https://ollama.ai/install.sh | sh

# Run a model
ollama run llama3.1:8b

# List available models
ollama list

# Pull without running
ollama pull mistral:7b

# Serve as API
ollama serve  # then curl http://localhost:11434/api/chat
```

### Key Features

- **Model library**: pre-quantized models ready to download
- **Modelfile**: customize system prompts, parameters, and templates
- **OpenAI-compatible API**: works with LangChain, LlamaIndex, etc.
- **Multi-model**: switch between models without reloading
- **GPU auto-detection**: uses CUDA, ROCm, or Metal automatically

### Model Sizes

| Model | Size (Q4_K_M) | RAM Needed | Speed (M2 Pro) |
|-------|--------------|------------|-----------------|
| Llama 3.1 8B | ~4.7 GB | 8 GB | ~40 tok/s |
| Mistral 7B | ~4.1 GB | 8 GB | ~45 tok/s |
| Llama 3.1 70B | ~40 GB | 48 GB | ~8 tok/s |
| Phi-3 Mini (3.8B) | ~2.2 GB | 4 GB | ~60 tok/s |

## llama.cpp

The C/C++ inference engine behind most local LLM tools. Created by Georgi Gerganov.

### Key Features

- **Pure CPU inference**: runs on any machine (x86, ARM, Apple Silicon)
- **GGUF format**: the standard for quantized local models
- **Metal / CUDA / Vulkan**: optional GPU acceleration
- **Server mode**: HTTP API for integration
- **Grammar-constrained**: force output to match a grammar (JSON, etc.)

### When to Use Directly

When you need maximum control over inference parameters, custom sampling, or are building a tool that embeds LLM inference.

## LM Studio

GUI application for running local LLMs. Download, chat, and serve — no command line needed.

### Key Features

- **Model browser**: search and download from Hugging Face
- **Chat interface**: built-in chat UI with conversation history
- **Local server**: OpenAI-compatible API
- **Model comparison**: chat with multiple models side-by-side

## Open-Weight Models

### Flagship Open Models (as of early 2025)

| Model | Parameters | Developer | License | Standout Feature |
|-------|-----------|-----------|---------|------------------|
| Llama 3.1 | 8B, 70B, 405B | Meta | Llama 3.1 Community | Best open model family |
| Llama 3.2 | 1B, 3B, 11B-V, 90B-V | Meta | Llama 3.2 Community | Vision + small models |
| Mistral 7B | 7B | Mistral | Apache 2.0 | Best 7B class |
| Mixtral 8x7B | 46.7B (12.9B active) | Mistral | Apache 2.0 | MoE efficiency |
| Phi-3 | 3.8B, 7B, 14B | Microsoft | MIT | Strong at small scale |
| Qwen2.5 | 0.5B–72B | Alibaba | Apache 2.0 | Multilingual + code |
| Gemma 2 | 2B, 9B, 27B | Google | Gemma license | Strong/size ratio |
| DeepSeek V2/V3 | 236B (21B active) | DeepSeek | MIT | MoE, strong at code |
| Command R+ | 104B | Cohere | CC-BY-NC | RAG-optimized |

### How to Choose

| Need | Recommended |
|------|-------------|
| General purpose, best quality | Llama 3.1 70B |
| Limited hardware (8GB RAM) | Llama 3.1 8B or Phi-3 Mini |
| Code generation | DeepSeek Coder or Qwen2.5-Coder |
| Very small / edge device | Phi-3 Mini or Qwen2.5 0.5B |
| RAG with citations | Command R+ |
| Commercial use, permissive license | Mistral 7B, Qwen2.5 (Apache 2.0) |

## Quantization Formats

Quantization reduces model precision to lower memory usage and speed up inference.

### Format Comparison

| Format | Bits | Tool | GPU Required | Quality | File Size (7B) |
|--------|------|------|-------------|---------|----------------|
| GGUF (Q4_K_M) | ~4.5 | llama.cpp/Ollama | No | Good | ~4 GB |
| GGUF (Q5_K_M) | ~5.5 | llama.cpp/Ollama | No | Very good | ~5 GB |
| GGUF (Q8_0) | 8 | llama.cpp/Ollama | No | Near-lossless | ~7 GB |
| GPTQ | 4 | AutoGPTQ/vLLM | Yes | Good | ~4 GB |
| AWQ | 4 | AutoAWQ/vLLM | Yes | Good (better than GPTQ) | ~4 GB |
| EXL2 | 2-8 (variable) | ExLlamaV2 | Yes | Configurable | Variable |
| bitsandbytes (NF4) | 4 | HF Transformers | Yes | Good (for training) | ~4 GB |

### GGUF

The standard format for llama.cpp and Ollama. Supports CPU and GPU inference. Self-contained (model + metadata + tokenizer in one file).

**Quantization levels** (from lowest to highest quality):
- Q2_K: 2-bit, significant quality loss
- Q4_0: 4-bit, basic quantization
- Q4_K_M: 4-bit with importance-based mixed precision (recommended default)
- Q5_K_M: 5-bit, good quality/size balance
- Q6_K: 6-bit, near-lossless
- Q8_0: 8-bit, effectively lossless

### GPTQ

GPU-only quantization. Uses calibration data to minimize quantization error. Widely supported in vLLM and Hugging Face.

### AWQ (Activation-Aware Weight Quantization)

Like GPTQ but preserves "salient" weights that most affect activations. Generally slightly better quality than GPTQ at the same bit width.

### EXL2

ExLlamaV2's format. Allows variable bit-width per layer — more bits for important layers, fewer for less important ones. Currently the fastest GPU inference for quantized models.

## Hardware Requirements

### Minimum RAM / VRAM

Rule of thumb: model needs ~1.2x its file size in RAM/VRAM.

| Model Size | Q4 File | RAM (CPU) | VRAM (GPU) |
|-----------|---------|-----------|------------|
| 3B | ~2 GB | 4 GB | 3 GB |
| 7B | ~4 GB | 8 GB | 6 GB |
| 13B | ~7 GB | 16 GB | 10 GB |
| 34B | ~20 GB | 32 GB | 24 GB |
| 70B | ~40 GB | 48 GB | 48 GB (or 2x24GB) |

### Recommended Hardware

| Budget | Hardware | Can Run |
|--------|----------|---------|
| $0 (existing) | MacBook with 16GB | 7B-13B models |
| $0 (existing) | PC with RTX 3090 (24GB) | Up to 34B quantized |
| ~$1,500 | Mac Studio M2 Ultra (64GB) | 70B quantized |
| ~$2,000 | PC with RTX 4090 (24GB) | 34B, or 70B split CPU/GPU |
| ~$10,000 | 2x RTX 4090 or A6000 | 70B full GPU |
