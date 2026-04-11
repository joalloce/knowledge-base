# Storage and Formats

Where data lives and how it's encoded — from raw files to cloud warehouses to the lakehouse convergence.

## Storage Architectures

### Data Warehouse

A structured, schema-enforced store optimized for analytical queries (OLAP).

| Property | Detail |
|----------|--------|
| Schema | Schema-on-write; strongly typed |
| Query engine | SQL-native, columnar storage under the hood |
| Optimization | Predicate pushdown, materialized views, clustering |
| Governance | Built-in access control, audit logging |

**Major platforms:**

| Platform | Differentiator |
|----------|---------------|
| **Snowflake** | Separated storage/compute; time travel; data sharing |
| **Google BigQuery** | Serverless; pay-per-query; native ML (BQML) |
| **Amazon Redshift** | Tight AWS integration; Redshift Serverless for elastic |
| **Databricks SQL** | SQL layer over lakehouse (Delta Lake); unified with Spark |
| **Azure Synapse** | Integrated analytics service; Spark + SQL in one workspace |

### Data Lake

A repository for raw, unstructured, and semi-structured data stored at low cost.

**Characteristics:**
- Schema-on-read — data is interpreted at query time
- Stores any format: JSON, CSV, Parquet, images, logs, video
- Typically built on object storage (S3, GCS, ADLS)
- Cheap storage, but querying raw data is slow without optimization

**Risk:** Without governance, lakes become "data swamps" — terabytes of undocumented, stale, or duplicate files.

### Data Lakehouse

The convergence architecture: combines the low-cost, flexible storage of a lake with the ACID transactions, schema enforcement, and performance of a warehouse.

**Key enabling technologies:**
- **Delta Lake** (Databricks) — ACID transactions on Parquet via a transaction log
- **Apache Iceberg** (Netflix) — table format with hidden partitioning, time travel, schema evolution
- **Apache Hudi** (Uber) — upserts and incremental processing on data lakes

**Why the lakehouse matters for AI:**
- Single copy of data serves both analytics and ML training
- Time travel enables reproducible training datasets
- Schema evolution handles the messy reality of production data

### Comparison

| Capability | Warehouse | Lake | Lakehouse |
|-----------|-----------|------|-----------|
| ACID transactions | Yes | No | Yes |
| Schema enforcement | Strong | None (schema-on-read) | Configurable |
| Unstructured data | Limited | Native | Native |
| Cost | High (compute + storage bundled) | Low (object storage) | Low-to-medium |
| Query performance | Excellent | Poor without optimization | Good with table formats |
| ML/AI workloads | Limited | Native (Spark, etc.) | Native |
| Time travel | Platform-dependent | No | Yes |

## File Formats

### Columnar vs Row-Oriented

| Aspect | Row-Oriented (CSV, JSON, Avro) | Columnar (Parquet, ORC) |
|--------|-------------------------------|------------------------|
| Read pattern | Full rows | Selected columns |
| Compression | Low (mixed types per row) | High (same type per column) |
| Best for | OLTP, streaming, human-readable I/O | OLAP, analytics, ML feature reads |
| Write speed | Faster (append-friendly) | Slower (must buffer + organize) |

### Apache Parquet

The dominant columnar format for analytics and ML.

**Key features:**
- Column-level compression (Snappy, Zstd, Gzip) — typically 3-10x smaller than CSV
- Predicate pushdown — only read columns and row groups that match filters
- Rich type system: nested structs, lists, maps
- Language-agnostic: read/write from Python, Java, Rust, Go, etc.

**Row groups:** Parquet files are divided into row groups (typically 128MB). Each row group contains column chunks with min/max statistics, enabling the query engine to skip irrelevant groups.

### Apache ORC

Optimized Row Columnar format. Similar to Parquet but historically tied to the Hive ecosystem. Features ACID support and built-in indexing (bloom filters, min/max). Less adoption outside Hive/Presto.

### Apache Avro

A row-oriented binary format with schema evolution support.

**Key features:**
- Schema stored with the data (self-describing)
- Compact binary encoding
- Strong schema evolution (add/remove fields safely)
- Default format for Kafka topics and schema registries

**Use case:** Streaming and message passing where row-level access is needed and schema evolution is important.

### Apache Arrow

Not a storage format — Arrow is an **in-memory columnar format** and computation library.

**Why Arrow matters:**
- Zero-copy reads between processes (no serialization overhead)
- Standard memory layout shared by Pandas, Polars, DuckDB, Spark, DataFusion
- Arrow IPC (Feather) format for fast local file I/O
- Arrow Flight for high-speed data transfer over gRPC

**The Arrow ecosystem:** Arrow has become the lingua franca for analytics tools. Polars uses Arrow as its internal representation. DuckDB can scan Arrow tables directly. PySpark can use Arrow for Pandas UDF conversion.

### Format Comparison

| Format | Type | Compression | Schema Evolution | Ecosystem |
|--------|------|-------------|-----------------|-----------|
| CSV | Row, text | None | None | Universal |
| JSON / JSONL | Row, text | None | Implicit | Web APIs, logs |
| Avro | Row, binary | Good | Excellent | Kafka, streaming |
| Parquet | Columnar, binary | Excellent | Good | Analytics, ML |
| ORC | Columnar, binary | Excellent | Good | Hive ecosystem |
| Arrow/Feather | Columnar, in-memory/IPC | Good | N/A | Cross-tool interop |

## Table Formats (Deep Dive)

Table formats add metadata layers on top of file formats (usually Parquet) to provide database-like features on object storage.

### Delta Lake

Created by Databricks. Uses a JSON-based transaction log (`_delta_log/`) alongside Parquet files.

**Features:**
- ACID transactions via optimistic concurrency control
- Time travel: query any historical version by version number or timestamp
- Schema enforcement and evolution
- `MERGE INTO` for upserts
- Z-ordering for multi-dimensional clustering
- Liquid clustering (adaptive, replaces static partitioning)
- Deletion vectors for efficient deletes without rewriting files

**Ecosystem:** Native to Databricks, supported by Spark, Trino, Flink, and (via delta-rs) Python, Rust.

### Apache Iceberg

Created at Netflix. Uses a hierarchy of metadata files (manifest lists → manifests → data files).

**Features:**
- Hidden partitioning — users query with filters, Iceberg handles partition layout
- Partition evolution — change partitioning without rewriting data
- Time travel and snapshot isolation
- Schema evolution (add, drop, rename, reorder columns)
- Row-level deletes (equality and position deletes)
- Extensive catalog support (Hive, AWS Glue, Nessie, REST)

**Ecosystem:** Broad adoption — Spark, Flink, Trino, Dremio, Snowflake, BigQuery (via BigLake), AWS Athena.

### Apache Hudi

Created at Uber. Optimized for incremental data processing and upserts.

**Features:**
- Copy-on-Write (CoW) and Merge-on-Read (MoR) table types
- Built-in indexing for fast upserts
- Incremental queries (read only what changed)
- Compaction for MoR tables
- Built-in timeline for auditing

**Ecosystem:** Strong in AWS (EMR, Glue), Spark, Flink.

### Table Format Comparison

| Feature | Delta Lake | Iceberg | Hudi |
|---------|-----------|---------|------|
| Origin | Databricks | Netflix | Uber |
| Primary strength | Databricks integration, simplicity | Partition evolution, broad engine support | Upserts, incremental processing |
| Hidden partitioning | No (liquid clustering instead) | Yes | Limited |
| Community | Large (Databricks-driven) | Large (multi-vendor) | Moderate |
| Catalog | Unity Catalog, Hive | Multiple (REST, Glue, Nessie) | Hive |
| Interoperability | Delta UniForm (reads as Iceberg/Hudi) | Native multi-engine | Spark/Flink focus |

### Convergence Trend

The three formats are converging. Delta Lake's UniForm feature allows Delta tables to be read as Iceberg or Hudi. Apache XTable (formerly OneTable) provides cross-format translation. The long-term direction is toward Iceberg as a de facto standard, with Snowflake, Databricks, Google, and AWS all investing in Iceberg compatibility.

## Object Storage

The foundation layer for all lake and lakehouse architectures.

| Service | Provider | Notes |
|---------|----------|-------|
| Amazon S3 | AWS | The original; S3-compatible APIs are a de facto standard |
| Google Cloud Storage | GCP | Unified storage classes; strong BigQuery integration |
| Azure Blob Storage / ADLS Gen2 | Azure | Hierarchical namespace for lakehouse workloads |
| MinIO | Self-hosted | S3-compatible; popular for on-prem and dev environments |

**Key considerations:**
- **Consistency:** S3 provides strong read-after-write consistency (since 2020)
- **Partitioning:** Use date/time-based prefixes (e.g., `year=2024/month=03/`) for efficient listing and pruning
- **Lifecycle policies:** Automatically transition old data to cheaper tiers (S3 Glacier, GCS Archive)
- **Request costs:** Listing and GET requests cost money — design partition layouts to minimize scans
