# Data Engineering

Pipelines, storage, processing, and governance practices for collecting, transforming, and serving data — with emphasis on data workflows that feed AI systems.

## Sub-Topics

| File | Description |
|------|-------------|
| `data-pipelines.md` | ETL vs ELT, batch vs streaming, orchestration (Airflow, Dagster, Prefect) |
| `storage-and-formats.md` | Data lakes, warehouses, lakehouses, Parquet, Arrow, Delta Lake, Iceberg |
| `processing-frameworks.md` | Spark, Dask, Polars, DuckDB, pandas at scale |
| `data-quality-and-governance.md` | Validation (Great Expectations, Pydantic), lineage, cataloging, PII handling |
| `data-for-ml.md` | Feature stores, dataset versioning (DVC, Hugging Face Datasets), labeling pipelines |
| `embeddings-and-indexing.md` | Chunking strategies, embedding pipelines, vector index maintenance, incremental updates |

## AI Connections

| Concept | Relates To |
|---------|------------|
| Data pipelines | Pre-training data curation (ai-research/training-and-data.md) |
| Chunking & indexing | RAG pipelines (ai-research/retrieval-and-knowledge-systems.md) |
| Feature stores | Model training workflows (ai-research/training-and-data.md) |
| Data quality | Hallucination and evaluation (ai-research/key-challenges.md) |
| Processing frameworks | Python tools (python-for-ai/) |
