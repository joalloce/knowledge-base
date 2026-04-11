# Data for ML

The infrastructure and workflows that connect raw data to model training — feature stores, dataset versioning, labeling, and data-centric AI practices.

## Feature Stores

A feature store is a centralized system for defining, storing, serving, and monitoring ML features. It bridges the gap between data engineering (batch pipelines) and ML engineering (model training and serving).

### Why Feature Stores Exist

| Problem | How Feature Stores Help |
|---------|------------------------|
| Training/serving skew | Same feature definitions used in both contexts |
| Feature duplication | Shared registry prevents teams from rebuilding the same features |
| Point-in-time correctness | Time-travel joins prevent data leakage in training sets |
| Feature freshness | Materialization pipelines keep online features up to date |
| Discovery | Catalog lets teams find and reuse existing features |

### Architecture

A feature store typically has two layers:

**Offline store** — for training:
- Stores historical feature values (data lake, warehouse)
- Supports time-travel joins (get feature values *as of* a given timestamp)
- Outputs training datasets as DataFrames or Parquet files

**Online store** — for inference:
- Low-latency key-value lookups (Redis, DynamoDB, Bigtable)
- Serves the latest feature values for real-time prediction
- Materialized from the offline store on a schedule or via streaming

### Feature Store Platforms

| Platform | Type | Notes |
|----------|------|-------|
| **Feast** | Open-source | Pluggable backends (BigQuery, Redshift, Redis, DynamoDB); growing community |
| **Tecton** | Commercial | Built by Feast creators; enterprise-grade; real-time features |
| **Databricks Feature Store** | Integrated | Unity Catalog integration; Spark-native |
| **SageMaker Feature Store** | AWS-managed | Online + offline; tight SageMaker integration |
| **Vertex AI Feature Store** | GCP-managed | BigQuery offline, Bigtable online |
| **Hopsworks** | Open-source + managed | Python-centric; built-in feature validation |

### Feature Engineering Patterns

| Pattern | Description |
|---------|-------------|
| **Aggregations** | Rolling counts, averages, sums over time windows |
| **Cross-features** | Combinations of multiple raw features (user × product) |
| **Embeddings** | Dense vector representations of categorical or text data |
| **Time-based** | Recency, day-of-week, hour-of-day, time-since-event |
| **Lag features** | Previous values for time-series prediction |
| **Ratio features** | Feature A / Feature B (click-through rate, conversion rate) |

## Dataset Versioning

Tracking which data was used for which experiment — essential for reproducibility.

### DVC (Data Version Control)

Git-like version control for data and ML pipelines.

**How it works:**
1. `dvc add data/training.parquet` — creates a `.dvc` metafile tracked by Git
2. Actual data is stored in remote storage (S3, GCS, Azure Blob, SSH, etc.)
3. `dvc push` / `dvc pull` — sync data to/from remote storage
4. Git commit tracks the metafile; `dvc checkout` restores the matching data version

**DVC Pipelines:**
```yaml
# dvc.yaml
stages:
  prepare:
    cmd: python prepare.py
    deps: [data/raw]
    outs: [data/processed]
  train:
    cmd: python train.py
    deps: [data/processed, src/model.py]
    outs: [models/model.pkl]
    metrics: [metrics.json]
```

`dvc repro` runs only the stages whose dependencies changed.

### Hugging Face Datasets

A library and hub for ML datasets.

**Key features:**
- Streaming mode — process datasets without downloading entirely
- Memory-mapped Arrow tables — handle datasets larger than RAM
- Built-in train/test splits, shuffling, and filtering
- Hub hosting — versioned datasets with community contributions
- Format conversion — export to Pandas, PyTorch, TensorFlow

**Common usage:**
```python
from datasets import load_dataset

# Load from the Hub
dataset = load_dataset("imdb")

# Stream a large dataset
dataset = load_dataset("allenai/c4", split="train", streaming=True)

# Load local files
dataset = load_dataset("parquet", data_files="data/train/*.parquet")
```

### LakeFS

Git-like branching and commits for data lakes. Provides version control at the object storage level.

**Use cases:**
- Create a branch before running a risky ETL job
- Reproduce a training dataset at any historical point
- Atomic promotion of tested data from staging to production

### Delta Lake Time Travel

Delta Lake tables are inherently versioned:
```sql
-- Query a specific version
SELECT * FROM training_data VERSION AS OF 42;

-- Query at a specific timestamp
SELECT * FROM training_data TIMESTAMP AS OF '2024-01-15';
```

### Comparison

| Tool | Scope | Approach |
|------|-------|----------|
| DVC | Files + pipelines | Git-like metafiles, remote storage |
| Hugging Face Datasets | ML datasets | Hub hosting, streaming, Arrow format |
| LakeFS | Object storage | Git-like branching for S3/GCS |
| Delta Lake | Tables | Built-in versioning via transaction log |

## Labeling Pipelines

For supervised learning, labeled data is the bottleneck. Labeling infrastructure handles annotation at scale.

### Labeling Workflow

1. **Task definition** — what to label (classification, bounding boxes, NER, etc.)
2. **Data selection** — choose samples (random, active learning, stratified)
3. **Annotation** — human labelers apply labels via a UI
4. **Quality assurance** — inter-annotator agreement, review queues, consensus
5. **Export** — labeled data in model-ready format
6. **Iteration** — model performance reveals weak spots; re-label or add data

### Labeling Platforms

| Platform | Type | Strengths |
|----------|------|-----------|
| **Label Studio** | Open-source | Flexible templates; self-hosted; ML backend for pre-annotations |
| **Prodigy** | Commercial | Made by spaCy team; active-learning-powered; command-line-first |
| **Scale AI** | Commercial + workforce | Enterprise-grade; managed labeling workforce |
| **Labelbox** | Commercial | Collaborative; model-assisted labeling; strong enterprise features |
| **Amazon SageMaker Ground Truth** | AWS-managed | Built-in workforce (Mechanical Turk); active learning |
| **Argilla** | Open-source | Focus on NLP and LLM evaluation; Hugging Face integration |

### Active Learning for Labeling

Instead of labeling randomly, active learning selects the most informative samples:

| Strategy | Description |
|----------|-------------|
| **Uncertainty sampling** | Label samples the model is least confident about |
| **Query-by-committee** | Label samples where multiple models disagree |
| **Diversity sampling** | Label samples that maximize coverage of the feature space |

This can reduce labeling costs by 50-90% compared to random selection.

## Data-Centric AI

A paradigm shift from model-centric (better architectures) to data-centric (better data). Championed by Andrew Ng.

### Principles

| Principle | Practice |
|-----------|----------|
| Fix the data, not just the model | Systematic error analysis to find and fix data issues |
| Consistent labeling > more labels | Label consistency audit, clear guidelines, edge case resolution |
| Data augmentation as engineering | Targeted augmentation for underperforming slices |
| Iterative data improvement | Train → evaluate → find failure modes → improve data → repeat |

### Practical Techniques

| Technique | Description |
|-----------|-------------|
| **Slice analysis** | Evaluate model performance on data subgroups (by category, source, etc.) |
| **Confident learning** | Identify label errors using model predictions (cleanlab library) |
| **Data augmentation** | Generate synthetic variations (text paraphrasing, image transforms) |
| **Curriculum learning** | Order training data from easy to hard |
| **Data pruning** | Remove noisy or redundant samples to improve training efficiency |

## Synthetic Data Generation

Creating artificial data that mimics real data properties.

### Use Cases

| Use Case | Why Synthetic |
|----------|---------------|
| Privacy compliance | Share data without exposing real PII |
| Class imbalance | Generate minority-class samples |
| Edge cases | Create rare scenarios for testing |
| Development | Realistic test data without accessing production |

### Tools

| Tool | Approach |
|------|----------|
| **Faker** | Rule-based fake data (names, addresses, etc.) |
| **SDV (Synthetic Data Vault)** | Statistical models that learn from real data distributions |
| **Gretel.ai** | Privacy-safe synthetic data; differential privacy |
| **MOSTLY AI** | Enterprise synthetic data platform |
| **LLM-based** | Use LLMs to generate text datasets, instruction-tuning data |

## Data Loading for Training

Efficiently feeding data to GPU during training.

### Key Considerations

| Factor | Impact |
|--------|--------|
| **I/O throughput** | Slow data loading starves GPUs; keep data pipeline ahead of compute |
| **Shuffling** | Random access across large datasets; use sharded files + shuffle buffer |
| **Preprocessing** | Tokenization, augmentation — do offline (pre-process) or online (on-the-fly) |
| **Format** | Sharded Parquet, TFRecord, WebDataset, Mosaic StreamingDataset |
| **Distributed loading** | Each GPU worker reads a disjoint shard; avoid redundant I/O |

### Libraries and Formats

| Tool | Description |
|------|-------------|
| **PyTorch DataLoader** | Built-in; multiprocess data loading with num_workers |
| **WebDataset** | Tar-based sharded format; efficient for large-scale training |
| **Mosaic StreamingDataset** | Stream from S3/GCS; deterministic shuffling; multi-worker |
| **Hugging Face Datasets** | Memory-mapped Arrow; streaming mode for large datasets |
| **FFCV** | Optimized for computer vision; near-hardware-speed loading |
| **TFRecord** | TensorFlow's binary format; sharded for distributed training |
