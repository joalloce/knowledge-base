# MLOps and Deployment

Serving LLMs in production — inference engines, GPU infrastructure, monitoring, and cost optimization.

## Serving Stack Overview

| Layer | Options |
|-------|---------|
| Inference engine | vLLM, TGI, Triton, Ollama, llama.cpp |
| API gateway | nginx, Kong, custom FastAPI |
| GPU providers | AWS, GCP, Azure, Lambda Labs, RunPod, Modal, Together |
| Monitoring | Prometheus + Grafana, Langfuse, Helicone |
| Orchestration | Kubernetes, Docker Compose, Ray Serve |

## Inference Engines

### vLLM

High-throughput serving engine with PagedAttention for efficient memory management.

| Feature | Details |
|---------|---------|
| PagedAttention | Non-contiguous KV cache allocation, ~2-4x throughput |
| Continuous batching | Dynamic batching of incoming requests |
| Tensor parallelism | Split model across GPUs |
| Quantization | AWQ, GPTQ, FP8, INT8 supported |
| OpenAI-compatible API | Drop-in replacement for OpenAI endpoints |
| Speculative decoding | Draft model for faster generation |

Best for: high-throughput production serving of open-weight models.

### Text Generation Inference (TGI)

Hugging Face's serving solution, used in HF Inference Endpoints.

| Feature | Details |
|---------|---------|
| Flash Attention | Optimized attention kernels |
| Continuous batching | Token-level batching |
| Watermarking | Built-in text watermarking |
| Grammar-constrained | JSON schema and regex constraints |
| Docker-native | Official Docker images |

Best for: Hugging Face model ecosystem, quick deployment with Docker.

### Triton Inference Server (NVIDIA)

Enterprise-grade model serving supporting multiple frameworks and hardware.

| Feature | Details |
|---------|---------|
| Multi-framework | PyTorch, TensorFlow, ONNX, TensorRT |
| Dynamic batching | Automatic request batching |
| Model ensembles | Chain models in a pipeline |
| Metrics | Prometheus metrics built-in |
| GPU sharing | Multiple models per GPU |

Best for: enterprise deployments, multi-model serving, NVIDIA GPU-heavy infrastructure.

### Ollama

Simple local model runner. One command to pull and run models.

```bash
ollama pull llama3.1:70b
ollama run llama3.1:70b "Explain transformers"
```

Best for: local development, prototyping, personal use. Not designed for high-throughput production.

## GPU Providers

### Cloud Providers

| Provider | GPU Options | Pricing Model | Best For |
|----------|-----------|---------------|----------|
| AWS (SageMaker, EC2) | A100, H100, Inf2 | On-demand, spot, reserved | Enterprise, existing AWS |
| GCP (Vertex AI) | A100, H100, TPU v5 | On-demand, spot, committed | Gemini integration, TPUs |
| Azure (AzureML) | A100, H100, ND series | On-demand, spot, reserved | Azure OpenAI, enterprise |

### Specialized GPU Providers

| Provider | Model | Best For |
|----------|-------|----------|
| Lambda Labs | On-demand cloud GPUs | ML researchers, simple pricing |
| RunPod | Serverless + pod GPUs | Flexible workloads, pay-per-second |
| Modal | Serverless functions with GPUs | Code-first, auto-scaling |
| Together AI | Inference + fine-tuning API | Open model hosting |
| Replicate | Model deployment platform | Quick model deployment |
| Vast.ai | GPU marketplace | Cheapest GPUs (variable quality) |

## Cost Optimization

### Quantization for Inference

Reducing model precision to lower memory and compute requirements.

| Method | Bits | Memory Reduction | Quality Loss |
|--------|------|-----------------|--------------|
| FP16/BF16 | 16 | 2x vs FP32 | Negligible |
| INT8 | 8 | 4x vs FP32 | Minimal |
| INT4 (GPTQ, AWQ) | 4 | 8x vs FP32 | Small |
| GGUF Q4_K_M | ~4.5 | ~7x vs FP32 | Small |

### Batching Strategies

- **Static batching**: fixed batch size, simple but wastes GPU cycles on padding
- **Continuous batching**: vLLM/TGI approach, new requests join as slots free up
- **Chunked prefill**: process long prompts in chunks interleaved with generation

### Cost Comparison: API vs Self-Hosted

| Factor | API (OpenAI/Anthropic) | Self-Hosted (vLLM on GPU) |
|--------|----------------------|--------------------------|
| Upfront cost | None | GPU rental/purchase |
| Per-token cost | Fixed, per-token | Amortized over volume |
| Break-even | — | ~$5K-10K/month in API spend |
| Ops overhead | Zero | Significant |
| Model flexibility | Provider models only | Any open model |
| Data privacy | Data sent to provider | Stays on your infrastructure |

## Monitoring and Observability

### Key Metrics

| Metric | What It Measures | Target |
|--------|-----------------|--------|
| Time to First Token (TTFT) | Latency before output starts | < 500ms |
| Tokens per Second (TPS) | Generation throughput | > 30 TPS |
| P99 latency | Worst-case response time | < 5s |
| Queue depth | Pending requests | < 10 |
| GPU utilization | Compute efficiency | > 80% |
| KV cache utilization | Memory efficiency | < 90% |

### Observability Stack

- **Infrastructure**: Prometheus + Grafana for GPU utilization, queue depth, latency
- **Application**: Langfuse or Helicone for prompt/response logging, cost tracking
- **Model quality**: periodic evaluation runs against test sets

## Deployment Patterns

### Single Model, Single GPU

Simplest setup. Ollama or vLLM on a single machine. Good for small models (7B-13B) or quantized larger models.

### Multi-GPU Serving

Tensor parallelism across GPUs for models that don't fit in one GPU's memory. vLLM and TGI support this natively.

### Auto-Scaling

Scale replicas based on queue depth or latency. Options:
- Kubernetes HPA with custom metrics
- Modal/RunPod serverless (auto-scales to zero)
- Ray Serve with autoscaling policies

### Blue-Green / Canary

Deploy new model versions alongside existing ones. Route a percentage of traffic to the new version. Monitor quality metrics before full cutover.
