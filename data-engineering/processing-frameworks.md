# Processing Frameworks

Engines for transforming data at scale — from distributed clusters to single-node powerhouses.

## The Landscape Shift

Historically, "big data processing" meant distributed systems (Hadoop MapReduce, Spark). The 2020s brought a counter-trend: single-node engines (DuckDB, Polars) that leverage modern hardware (fast NVMe SSDs, 256+ GB RAM, vectorized CPU instructions) to handle datasets that previously required clusters.

**Rule of thumb:** If your data fits on one machine (up to ~1TB with modern hardware), a single-node engine is simpler, cheaper, and often faster than a distributed system. Use distributed engines when data volume, data locality, or throughput requirements demand it.

## Apache Spark

The dominant distributed processing engine. Created at UC Berkeley's AMPLab (2009), open-sourced via Apache.

### Core Architecture

- **Driver** — coordinates the application; creates the execution plan
- **Executors** — JVM processes on worker nodes that run tasks
- **Cluster Manager** — allocates resources (YARN, Kubernetes, Mesos, standalone)
- **RDD (Resilient Distributed Dataset)** — the foundational abstraction (rarely used directly now)
- **DataFrame/Dataset API** — higher-level structured API with query optimization

### Key Components

| Component | Purpose |
|-----------|---------|
| Spark SQL | SQL queries and DataFrame operations |
| Spark Structured Streaming | Micro-batch and continuous streaming |
| MLlib | Distributed machine learning |
| GraphX | Graph processing |
| PySpark | Python API for Spark |

### Spark SQL and the Catalyst Optimizer

Spark SQL's Catalyst optimizer transforms logical plans into optimized physical plans:

1. **Analysis** — resolve column names, types, functions
2. **Logical optimization** — predicate pushdown, constant folding, column pruning
3. **Physical planning** — choose join strategies (broadcast, sort-merge, shuffle hash)
4. **Code generation** — Whole-Stage CodeGen compiles query plans to JVM bytecode

### Performance Tuning

| Technique | When to Use |
|-----------|-------------|
| **Partition tuning** | `spark.sql.shuffle.partitions` — default 200 is often wrong; tune to data size |
| **Broadcast joins** | Small table (< 10MB default) joined to large table; avoids shuffle |
| **Caching** | Reused DataFrames; use `persist(StorageLevel.MEMORY_AND_DISK)` |
| **AQE (Adaptive Query Execution)** | Enabled by default in Spark 3.x; auto-tunes shuffle partitions, join strategies |
| **Bucketing** | Pre-partitioned tables that avoid shuffle on joins |
| **Z-ordering** | Colocate related data for multi-column filters (Delta Lake) |

### Common Pitfalls

| Pitfall | Symptom | Fix |
|---------|---------|-----|
| Data skew | Some tasks take 100x longer | Salt skewed keys; use AQE skew join handling |
| Too many small files | Slow reads, high metadata overhead | Coalesce/repartition; use compaction |
| Driver OOM | Collecting too much data to driver | Use `take()` instead of `collect()`; increase driver memory |
| Shuffle spill | Disk I/O during shuffles | Increase `spark.sql.shuffle.partitions`; add memory |
| Python UDF overhead | Slow PySpark operations | Use Pandas UDFs (Arrow-based) or native Spark functions |

### Spark on Kubernetes

The modern deployment model. Benefits over YARN:
- Better resource isolation (containers vs JVM processes)
- Unified orchestration with other services
- Spot/preemptible instance support
- Dynamic executor scaling

### Managed Spark Services

| Service | Provider | Notes |
|---------|----------|-------|
| Databricks | Multi-cloud | Photon engine (C++ vectorized); Unity Catalog; most feature-rich |
| Amazon EMR | AWS | EMR Serverless for on-demand; tight S3 integration |
| Google Dataproc | GCP | Serverless option; tight GCS/BigQuery integration |
| Azure HDInsight / Synapse | Azure | Synapse integrates Spark with SQL pools |

## DuckDB

An in-process analytical database. Think "SQLite for analytics."

### Why DuckDB Matters

- **Zero infrastructure** — runs inside your Python/R/Node process, no server needed
- **Columnar vectorized engine** — processes data in batches using SIMD instructions
- **Scans external formats directly** — Parquet, CSV, JSON, Arrow, Iceberg, Delta Lake
- **SQL-first** — full SQL support including window functions, CTEs, lateral joins
- **Parallel execution** — uses all available cores automatically

### Use Cases

| Use Case | Example |
|----------|---------|
| Local analytics | Query a 50GB Parquet dataset on your laptop |
| CI/CD data tests | Validate data quality without standing up a warehouse |
| Embedded analytics | Build analytical features into applications |
| Development/prototyping | Develop SQL transforms locally before deploying to a warehouse |
| Notebook analysis | Replace Pandas for SQL-heavy exploratory work |

### DuckDB + Python

```python
import duckdb

# Query Parquet files directly — no loading step
result = duckdb.sql("""
    SELECT category, COUNT(*) as cnt, AVG(price) as avg_price
    FROM 'sales/*.parquet'
    WHERE year = 2024
    GROUP BY category
    ORDER BY cnt DESC
""")

# Zero-copy integration with Pandas and Polars
df = result.df()       # to Pandas
pl = result.pl()       # to Polars
arrow = result.arrow() # to Arrow
```

### Limitations

- Single-node only — not suitable for truly distributed workloads
- Concurrent write access is limited (single-writer model)
- Not a replacement for OLTP databases

## Polars

A DataFrame library written in Rust, built on Apache Arrow.

### Key Design Decisions

- **Lazy evaluation** — builds a query plan, optimizes, then executes (like Spark)
- **Multithreaded** — uses all cores via Rayon (Rust's parallelism library)
- **No index** — unlike Pandas, no row index; operations are expression-based
- **Apache Arrow memory** — zero-copy interop with other Arrow-based tools
- **Streaming mode** — can process larger-than-memory datasets in batches

### Polars vs Pandas

| Aspect | Pandas | Polars |
|--------|--------|--------|
| Implementation | C/Cython | Rust |
| Memory model | NumPy arrays | Apache Arrow |
| Evaluation | Eager only | Lazy + eager |
| Parallelism | Single-threaded (mostly) | Multithreaded |
| Null handling | NaN (float) or None (object) | Native null (Arrow) |
| String handling | Python objects (slow) | Arrow string type (fast) |
| API style | Method chaining + indexing | Expression-based chaining |
| Speed | Baseline | 5-50x faster on typical workloads |

### When to Use Polars

- Datasets from 1GB to ~500GB (single machine)
- Performance-critical pipelines where Pandas is a bottleneck
- New projects without legacy Pandas code to maintain
- When you want lazy evaluation for automatic query optimization

## Dask

Parallel computing library that scales familiar Python APIs (Pandas, NumPy, scikit-learn) to clusters.

### Architecture

- **Dask DataFrame** — partitioned Pandas DataFrames across workers
- **Dask Array** — chunked NumPy arrays
- **Dask Bag** — parallel processing for unstructured data
- **Dask Delayed** — lazy parallelization of arbitrary Python functions
- **Distributed scheduler** — coordinates work across a cluster

### Strengths and Limitations

**Strengths:**
- Familiar Pandas API (lower learning curve than Spark)
- Pure Python (no JVM overhead)
- Scales from laptop to cluster
- Good for embarrassingly parallel workloads

**Limitations:**
- Not a full SQL engine
- Query optimization is less sophisticated than Spark or Polars
- Shuffles (groupby, joins on non-partition keys) can be slow
- Dask DataFrame covers ~80% of the Pandas API, not 100%

## Pandas (At Scale)

Still the most widely used DataFrame library. Strategies for handling larger datasets:

| Strategy | Approach |
|----------|----------|
| Chunked reading | `pd.read_csv(..., chunksize=100000)` |
| Type optimization | Downcast numeric types; use `category` for low-cardinality strings |
| PyArrow backend | `pd.read_parquet(..., dtype_backend='pyarrow')` — Arrow-backed columns (Pandas 2.x) |
| Selective columns | Read only needed columns from Parquet |
| Use DuckDB/Polars | Offload heavy operations, convert result to Pandas |

## Framework Selection Guide

| Scenario | Recommended |
|----------|-------------|
| < 1GB, exploratory analysis | Pandas or Polars |
| 1-100GB, single machine | Polars or DuckDB |
| 100GB-1TB, SQL-heavy | DuckDB (local) or warehouse (cloud) |
| > 1TB, distributed required | Spark (Databricks, EMR, Dataproc) |
| Streaming / real-time | Flink or Spark Structured Streaming |
| Existing Pandas codebase, need to scale | Dask (minimal rewrite) or Polars (rewrite with perf gains) |
| Embedded analytics in an app | DuckDB |

## Streaming Engines

### Apache Flink

The leading true streaming engine. Processes events one at a time (not micro-batches).

**Key features:**
- Event time processing with watermarks for late data
- Exactly-once state consistency via distributed snapshots (Chandy-Lamport)
- Stateful computations with managed state backends (RocksDB)
- SQL/Table API for stream and batch processing
- Native Kafka, Kinesis, and filesystem connectors

**Managed services:** Amazon Managed Service for Apache Flink, Confluent Cloud (Flink), Ververica.

### Apache Kafka Streams

A lightweight stream processing library (not a cluster framework). Runs inside your application as a Java/Kotlin library.

**Best for:** Microservice-level stream processing where you don't want to manage a separate Flink cluster. Limited to Kafka-to-Kafka processing.

### Comparison: Flink vs Spark Streaming

| Aspect | Flink | Spark Structured Streaming |
|--------|-------|---------------------------|
| Processing model | True event-at-a-time | Micro-batch (+ continuous mode, experimental) |
| Latency | Milliseconds | Seconds to minutes |
| State management | Native, with savepoints | Limited (state store v2 improving) |
| SQL support | Flink SQL (maturing) | Spark SQL (mature) |
| Ecosystem | Smaller | Larger (shared with batch Spark) |
| Batch processing | Supported (unified) | Native strength |
| Operational complexity | Higher | Lower (if already using Spark) |
