# Data Handling

Loading, cleaning, and transforming data for AI workflows — Pandas, Polars, file formats, and the patterns that matter.

## Pandas Basics

The de facto standard for tabular data in Python. Verbose but universal.

### Loading Data

```python
import pandas as pd

# CSV
df = pd.read_csv("data.csv")
df = pd.read_csv("data.csv", dtype={"id": str, "amount": float})
df = pd.read_csv("data.csv", parse_dates=["created_at"])
df = pd.read_csv("data.csv", usecols=["id", "text", "label"])  # Only some columns
df = pd.read_csv("data.csv", chunksize=10000)  # Iterator for large files

# JSON / JSONL
df = pd.read_json("data.json")
df = pd.read_json("data.jsonl", lines=True)

# Parquet (recommended for large data)
df = pd.read_parquet("data.parquet")
df = pd.read_parquet("data.parquet", columns=["id", "text"])

# Excel
df = pd.read_excel("data.xlsx", sheet_name="Sheet1")

# SQL
import sqlalchemy
engine = sqlalchemy.create_engine("postgresql://user:pass@host/db")
df = pd.read_sql("SELECT * FROM events WHERE date > '2024-01-01'", engine)
```

### Exploration

```python
df.head()                    # First 5 rows
df.tail(10)                  # Last 10 rows
df.shape                     # (rows, columns)
df.info()                    # dtypes, memory, null counts
df.describe()                # Statistical summary (numeric columns)
df.describe(include="all")   # Include non-numeric

df.columns                   # Column names
df.dtypes                    # Data type per column
df.isna().sum()              # Null counts per column
df["category"].value_counts()  # Frequency of values
df["category"].unique()      # Unique values
df["category"].nunique()     # Number of unique values
```

### Selection

```python
# Column selection
df["text"]                   # Single column → Series
df[["text", "label"]]        # Multiple columns → DataFrame

# Row selection
df.iloc[0]                   # First row by position
df.iloc[0:10]                # First 10 rows
df.loc[0]                    # Row with label 0 (index-based)
df.loc[df["label"] == 1]     # Boolean filtering

# Combined
df.loc[df["label"] == 1, ["text", "score"]]
df.iloc[:10, :2]             # First 10 rows, first 2 columns

# Query syntax (sometimes cleaner)
df.query("label == 1 and score > 0.5")
```

### Transformations

```python
# Add / modify columns
df["length"] = df["text"].str.len()
df["label_name"] = df["label"].map({0: "neg", 1: "pos"})
df["log_score"] = np.log1p(df["score"])

# Apply arbitrary function
df["text_clean"] = df["text"].apply(lambda x: x.strip().lower())

# Drop
df.drop(columns=["raw_text"])
df.drop(index=[0, 1, 2])

# Rename
df.rename(columns={"old_name": "new_name"})

# Handle nulls
df.dropna()                            # Drop any row with nulls
df.dropna(subset=["text"])              # Drop only if specific column is null
df.fillna({"score": 0, "text": ""})    # Fill with specific values
df["score"].fillna(df["score"].mean()) # Fill with column mean
```

### Grouping and Aggregation

```python
# GroupBy
df.groupby("category")["score"].mean()
df.groupby("category").agg({
    "score": ["mean", "max", "min"],
    "text": "count"
})

# Multiple groupings
df.groupby(["category", "label"]).size().unstack(fill_value=0)
```

### Joining

```python
# Merge (SQL-style join)
merged = pd.merge(df1, df2, on="user_id", how="left")
merged = pd.merge(df1, df2, left_on="uid", right_on="id", how="inner")

# Concatenate
combined = pd.concat([df1, df2], axis=0)          # Stack rows
combined = pd.concat([df1, df2], axis=1)          # Side by side
```

### Pandas Performance Tips

| Tip | Why |
|-----|-----|
| Use `pd.read_parquet` over CSV | 5-10x faster, smaller files |
| Specify dtypes on load | Avoids inference overhead |
| Use `.loc` / `.iloc` | Faster than chained indexing |
| Avoid `apply` when possible | Vectorized ops are 10-100x faster |
| Use `category` dtype | For low-cardinality strings (huge memory savings) |
| Use Arrow backend | `dtype_backend="pyarrow"` in Pandas 2.x |
| Consider Polars or DuckDB | For datasets > 1GB or slow operations |

## Polars (Modern Alternative)

Polars is a Rust-based DataFrame library with a lazy API and much better performance.

```python
import polars as pl

# Read data
df = pl.read_parquet("data.parquet")
df = pl.read_csv("data.csv")
df = pl.scan_parquet("data.parquet")   # Lazy — builds query plan

# Expression-based API (no indexing)
df = df.filter(pl.col("label") == 1)
df = df.select(["text", "score"])
df = df.with_columns([
    (pl.col("score") * 100).alias("score_pct"),
    pl.col("text").str.len_chars().alias("length")
])

# Group by + aggregate
result = (
    df
    .group_by("category")
    .agg([
        pl.col("score").mean().alias("avg_score"),
        pl.col("score").max().alias("max_score"),
        pl.len().alias("count")
    ])
    .sort("avg_score", descending=True)
)

# Lazy evaluation: build query, then execute
lazy_result = (
    pl.scan_parquet("large.parquet")
    .filter(pl.col("year") == 2024)
    .group_by("category")
    .agg(pl.col("amount").sum())
    .collect()                          # Execute
)
```

### Pandas vs Polars

| Feature | Pandas | Polars |
|---------|--------|--------|
| Syntax | Index-based | Expression-based |
| Performance | Baseline | 5-30x faster |
| Memory | Higher | Lower (Arrow-backed) |
| Lazy eval | No | Yes |
| Multithreading | Limited | Native |
| Ecosystem | Huge | Growing |
| Learning curve | Familiar (R-like) | New syntax |

## File Formats for ML

### Format Comparison

| Format | Row/Col | Speed | Size | Schema | Use |
|--------|---------|-------|------|--------|-----|
| CSV | Row | Slow | Large | None | Universal, human-readable |
| JSON | Row | Slow | Large | Implicit | APIs, nested data |
| JSONL | Row | Medium | Large | Implicit | Streaming, log lines |
| Parquet | Columnar | Fast | Small | Rich | **Analytics, ML default** |
| Feather / Arrow IPC | Columnar | Very fast | Medium | Rich | Fast local I/O |
| HDF5 | Both | Fast | Medium | Hierarchical | Scientific computing |
| Pickle | Binary | Fast | Medium | Python-only | Quick Python persistence |

### Parquet: The Default for ML

```python
# Write with compression
df.to_parquet("data.parquet", compression="snappy", index=False)
df.to_parquet("data.parquet", compression="zstd")   # Better compression

# Read specific columns only
df = pd.read_parquet("data.parquet", columns=["id", "text"])

# Read with row filter (pushed down to file reader)
import pyarrow.parquet as pq
table = pq.read_table("data.parquet", filters=[("year", "=", 2024)])
df = table.to_pandas()

# Partitioned datasets
df.to_parquet("dataset/", partition_cols=["year", "month"])
df = pd.read_parquet("dataset/")  # Reads all partitions
```

### JSONL for LLM Training Data

```python
import json

# Write
with open("training.jsonl", "w") as f:
    for example in examples:
        f.write(json.dumps(example) + "\n")

# Read
with open("training.jsonl") as f:
    data = [json.loads(line) for line in f]

# Streaming (for huge files)
def stream_jsonl(path):
    with open(path) as f:
        for line in f:
            yield json.loads(line)

for example in stream_jsonl("huge_dataset.jsonl"):
    process(example)
```

## Text Data Cleaning

```python
import re
from unidecode import unidecode

def clean_text(text: str) -> str:
    # Normalize unicode (é → e)
    text = unidecode(text)
    # Lowercase
    text = text.lower()
    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)
    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["text_clean"] = df["text"].apply(clean_text)

# Length-based filtering
df = df[df["text_clean"].str.len().between(10, 5000)]

# Deduplicate
df = df.drop_duplicates(subset=["text_clean"])

# Language filtering (requires langdetect or fasttext)
from langdetect import detect
df = df[df["text_clean"].apply(lambda x: detect(x) == "en")]
```

## Handling Large Datasets

### Strategy Selection

| Dataset Size | Recommended Approach |
|--------------|----------------------|
| < 1 GB | Pandas or Polars (eager) |
| 1-10 GB | Polars (lazy) or DuckDB |
| 10-100 GB | DuckDB or partitioned Parquet + Polars |
| > 100 GB | Spark, Dask, or cloud warehouse |

### DuckDB for SQL over Files

```python
import duckdb

# Query Parquet files directly
result = duckdb.sql("""
    SELECT category, COUNT(*) as n, AVG(score) as avg_score
    FROM 'data/*.parquet'
    WHERE year = 2024
    GROUP BY category
    ORDER BY n DESC
""").df()   # Convert to Pandas

# Or integrate with Polars
pl_df = duckdb.sql("SELECT * FROM 'data.parquet'").pl()
```

### Chunked Processing with Pandas

```python
# Process huge CSVs in chunks
results = []
for chunk in pd.read_csv("huge.csv", chunksize=100000):
    chunk = chunk[chunk["valid"] == True]
    chunk["processed"] = chunk["text"].apply(process_fn)
    results.append(chunk)

df = pd.concat(results)
```

## Dataset Splitting

```python
from sklearn.model_selection import train_test_split

# Basic split
train, test = train_test_split(df, test_size=0.2, random_state=42)

# Stratified (preserve class distribution)
train, test = train_test_split(
    df, test_size=0.2, stratify=df["label"], random_state=42
)

# Three-way split
train, temp = train_test_split(df, test_size=0.3, random_state=42)
val, test = train_test_split(temp, test_size=0.5, random_state=42)
# 70% train, 15% val, 15% test

# Time-based split (for temporal data — don't shuffle!)
df = df.sort_values("timestamp")
cutoff = int(len(df) * 0.8)
train = df.iloc[:cutoff]
test = df.iloc[cutoff:]
```
