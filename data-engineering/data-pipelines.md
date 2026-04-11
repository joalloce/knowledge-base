# Data Pipelines

How data moves from source to destination — extraction, transformation, loading, orchestration, and the architectural patterns that keep it all reliable.

## ETL vs ELT

Two dominant paradigms for moving and reshaping data:

| Aspect | ETL (Extract-Transform-Load) | ELT (Extract-Load-Transform) |
|--------|------------------------------|------------------------------|
| Transform location | Dedicated engine before loading | Inside the destination (warehouse/lakehouse) |
| Historical era | On-prem warehouses (Informatica, SSIS) | Cloud-native warehouses (BigQuery, Snowflake, Redshift) |
| Schema enforcement | Schema-on-write | Schema-on-read (or deferred schema) |
| Flexibility | Rigid; changes require pipeline updates | Flexible; raw data preserved for re-transformation |
| Compute cost | Paid upfront (transform server) | Paid at query time (warehouse compute) |
| Typical tools | Informatica, Talend, SSIS | dbt, Snowflake, BigQuery SQL |
| Best for | Compliance-heavy, well-understood schemas | Exploratory analytics, evolving schemas |

### Modern Reality: ELT Dominance

The shift to cloud warehouses with elastic compute made ELT the default for most new projects. The key insight: storage is cheap, compute is elastic, and preserving raw data lets you re-transform without re-extracting.

**dbt (data build tool)** became the standard for the "T" in ELT:
- SQL-based transformations versioned in Git
- Dependency-aware DAG execution
- Built-in testing and documentation
- Supports Snowflake, BigQuery, Redshift, DuckDB, Databricks

### Reverse ETL

A newer pattern: pushing transformed warehouse data *back* into operational tools (CRMs, marketing platforms, product databases). Tools like Census, Hightouch, and Polytomic handle this.

## Batch vs Streaming

| Dimension | Batch | Streaming |
|-----------|-------|-----------|
| Latency | Minutes to hours | Milliseconds to seconds |
| Processing model | Bounded datasets (files, partitions) | Unbounded event streams |
| Complexity | Lower (retry = re-run the job) | Higher (ordering, exactly-once, late data) |
| Cost | Often cheaper per record | Higher infra cost, justified by latency needs |
| Typical tools | Spark, Airflow, dbt | Kafka, Flink, Spark Structured Streaming |
| Use cases | Daily reports, ML training data | Real-time dashboards, fraud detection, recommendations |

### The Kappa Architecture

Instead of maintaining separate batch and streaming paths (Lambda Architecture), Kappa treats everything as a stream. Historical reprocessing replays the event log. Apache Kafka + Flink is the canonical Kappa stack.

### The Lambda Architecture

Maintains parallel batch and speed layers that merge at the serving layer. More complex to maintain but historically necessary when streaming couldn't guarantee correctness. Largely replaced by Kappa or unified engines (Spark Structured Streaming, Flink with batch mode).

### Micro-Batch as Middle Ground

Spark Structured Streaming and some Flink configurations process events in small batches (seconds to minutes), trading a bit of latency for simpler exactly-once semantics and better throughput.

## Orchestration

Orchestrators manage the scheduling, dependency resolution, monitoring, and retry logic for pipeline tasks.

### Apache Airflow

The most widely adopted orchestrator. Originated at Airbnb (2014), became an Apache top-level project.

**Core concepts:**
- **DAG (Directed Acyclic Graph)** — a pipeline defined as a Python file
- **Operator** — a single task (BashOperator, PythonOperator, SparkSubmitOperator, etc.)
- **Sensor** — waits for an external condition (file arrival, API response)
- **XCom** — lightweight cross-task communication
- **Executor** — how tasks run (Local, Celery, Kubernetes)

**Strengths:** Massive ecosystem, well-understood, huge community.
**Weaknesses:** DAG parsing overhead at scale, UI can be sluggish, dynamic DAGs are awkward.

**Managed offerings:** Astronomer, Google Cloud Composer, Amazon MWAA.

### Dagster

A newer orchestrator built around the concept of **software-defined assets** — you declare *what* data should exist and its dependencies, and Dagster figures out *how* to materialize it.

**Key differentiators:**
- Asset-centric (vs Airflow's task-centric model)
- Type-checked I/O between steps
- Built-in data catalog and lineage
- First-class testing support
- Native integration with dbt

**Best for:** Teams that want tighter coupling between orchestration and data quality.

### Prefect

Positions itself as "Airflow but Pythonic." Pipelines are plain Python functions decorated with `@flow` and `@task`.

**Key differentiators:**
- No DAG file parsing — dynamic workflows are natural
- Hybrid execution model (Prefect Cloud orchestrates, your infra runs tasks)
- Built-in retries, caching, and concurrency controls

### Mage

A newer entrant focused on developer experience with a notebook-like UI for building pipelines. Supports Python, SQL, and R blocks.

### Comparison

| Feature | Airflow | Dagster | Prefect | Mage |
|---------|---------|---------|---------|------|
| Paradigm | Task-centric DAGs | Asset-centric | Flow/task decorators | Block-based notebook |
| Dynamic workflows | Limited | Native | Native | Native |
| Testing | Manual | Built-in | Built-in | Built-in |
| Learning curve | Moderate | Moderate | Low | Low |
| Maturity | Very high | Growing | Growing | Early |
| Managed option | Astronomer, Composer, MWAA | Dagster Cloud | Prefect Cloud | Mage Cloud |

## Ingestion Patterns

### Change Data Capture (CDC)

Captures row-level changes (INSERT, UPDATE, DELETE) from a source database's transaction log and streams them downstream.

**Tools:**
- **Debezium** — open-source CDC via Kafka Connect; supports PostgreSQL, MySQL, MongoDB, SQL Server
- **Fivetran / Airbyte** — managed and open-source connectors that handle CDC as an ingestion mode
- **AWS DMS** — Amazon's database migration and replication service

**Why it matters for AI:** CDC enables near-real-time feature updates and keeps vector stores in sync with source-of-truth databases.

### Managed Ingestion Platforms

| Tool | Model | Connectors | Notes |
|------|-------|------------|-------|
| Fivetran | Managed SaaS | 300+ | Gold standard for reliability; expensive |
| Airbyte | Open-source + Cloud | 350+ | Self-hostable; community connectors vary in quality |
| Stitch | Managed SaaS | 130+ | Acquired by Talend; simpler feature set |
| Meltano | Open-source | Singer taps | GitOps-native, CLI-first, by GitLab |

## Monitoring and Observability

Pipeline observability goes beyond "did the job succeed?" to answering:
- **Data freshness** — is the data up to date?
- **Volume** — did we process the expected number of records?
- **Schema** — did the shape of the data change unexpectedly?
- **Distribution** — are values within expected ranges?

**Tools:**
- **Monte Carlo** — data observability platform; anomaly detection on freshness, volume, schema, distribution
- **Elementary** — open-source dbt-native data observability
- **Soda** — data quality checks as YAML-defined tests
- **Great Expectations** — Python-based validation (see data-quality-and-governance.md)

## Common Anti-Patterns

| Anti-Pattern | Problem | Fix |
|-------------|---------|-----|
| God DAG | Single DAG with 200+ tasks; slow to parse, impossible to debug | Split into domain-bounded DAGs with sensors/triggers |
| Hardcoded credentials | Secrets in DAG files or environment variables | Use secrets managers (Vault, AWS Secrets Manager) |
| No idempotency | Re-running a task produces duplicates | Use MERGE/upsert, partition overwrite, or deduplication |
| Tight coupling to source schemas | Upstream schema change breaks everything | Add schema validation at ingestion; use contracts |
| Ignoring backfills | No way to reprocess historical data | Design tasks to accept date ranges; use Airflow's backfill CLI |
