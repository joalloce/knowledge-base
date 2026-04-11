# Data Quality and Governance

Ensuring data is correct, complete, timely, and properly managed — from row-level validation to organization-wide governance.

## Data Quality Dimensions

| Dimension | Definition | Example Check |
|-----------|-----------|---------------|
| **Accuracy** | Data reflects the real-world entity | Email addresses match regex pattern |
| **Completeness** | Required fields are populated | No NULLs in `user_id` column |
| **Consistency** | Same entity has same values across systems | Customer name in CRM matches warehouse |
| **Timeliness** | Data arrives within expected latency | Daily table updated by 6 AM UTC |
| **Uniqueness** | No unintended duplicates | Primary key has no duplicate rows |
| **Validity** | Values fall within expected ranges/formats | Age between 0 and 150; dates not in the future |

## Validation Frameworks

### Great Expectations (GX)

The most established open-source data validation framework. Defines tests as "Expectations" — declarative assertions about data.

**Core concepts:**
- **Expectation** — a single assertion (e.g., `expect_column_values_to_not_be_null`)
- **Expectation Suite** — a collection of expectations for a dataset
- **Validator** — executes expectations against a batch of data
- **Checkpoint** — an executable validation job
- **Data Docs** — auto-generated HTML documentation of validation results

**Supported backends:** Pandas, Spark, SQL (PostgreSQL, BigQuery, Snowflake, etc.)

**Example expectations:**
```python
validator.expect_column_values_to_not_be_null("user_id")
validator.expect_column_values_to_be_between("age", min_value=0, max_value=150)
validator.expect_column_values_to_be_unique("email")
validator.expect_column_pair_values_a_to_be_greater_than_b("end_date", "start_date")
validator.expect_table_row_count_to_be_between(min_value=1000, max_value=1000000)
```

**Strengths:** Comprehensive library of built-in expectations, auto-profiling, great documentation generation.
**Weaknesses:** Complex setup for simple use cases; heavyweight for small projects.

### Pydantic

Python's standard for data validation and settings management. Not a data-engineering-specific tool, but widely used for validating records at ingestion boundaries.

**Use cases in data engineering:**
- Validating API responses before loading
- Schema enforcement at pipeline boundaries
- Configuration validation for pipeline parameters
- Type-safe data models for streaming records

```python
from pydantic import BaseModel, field_validator
from datetime import datetime

class SalesRecord(BaseModel):
    transaction_id: str
    amount: float
    currency: str
    timestamp: datetime

    @field_validator("amount")
    @classmethod
    def amount_must_be_positive(cls, v):
        if v <= 0:
            raise ValueError("amount must be positive")
        return v

    @field_validator("currency")
    @classmethod
    def currency_must_be_valid(cls, v):
        valid = {"USD", "EUR", "GBP", "JPY"}
        if v not in valid:
            raise ValueError(f"currency must be one of {valid}")
        return v
```

### Pandera

Statistical data validation for DataFrames (Pandas, Polars, PySpark).

**Key features:**
- Schema definitions as Python classes or decorators
- Statistical hypothesis testing (e.g., "mean of column X > 100")
- Lazy validation (collect all errors, not just the first)
- Integration with type checkers

### dbt Tests

dbt includes built-in and custom data tests:

**Built-in tests:**
- `unique` — column has no duplicates
- `not_null` — column has no NULLs
- `accepted_values` — column values from a predefined set
- `relationships` — foreign key integrity

**Custom tests:** Any SQL query that returns failing rows.

**dbt packages for testing:**
- `dbt_utils` — generic tests (recency, equal_rowcount, expression_is_true)
- `dbt_expectations` — Great Expectations-style tests in dbt
- `elementary` — anomaly detection and monitoring

### Soda

Data quality as YAML-defined checks. Can run standalone or integrate with orchestrators.

```yaml
checks for orders:
  - row_count > 0
  - missing_count(order_id) = 0
  - duplicate_count(order_id) = 0
  - avg(amount) between 10 and 1000
  - freshness(created_at) < 2h
```

### Tool Comparison

| Tool | Approach | Best For |
|------|----------|----------|
| Great Expectations | Python-native, comprehensive | Complex validation suites, data docs |
| Pydantic | Python models | Record-level validation at boundaries |
| Pandera | DataFrame schemas | Statistical validation in notebooks/pipelines |
| dbt tests | SQL-based | Warehouse-centric, post-transformation |
| Soda | YAML-based checks | Simple, readable quality checks |

## Data Contracts

A formal agreement between data producers and consumers about the shape, semantics, and SLAs of a dataset.

### What a Data Contract Includes

| Element | Description |
|---------|-------------|
| Schema | Column names, types, nullability |
| Semantics | What each field means (business glossary) |
| Quality expectations | Freshness, completeness, validity rules |
| SLAs | Update frequency, max latency, uptime |
| Ownership | Team responsible for the data |
| Change protocol | How schema changes are communicated |

### Contract Enforcement

| Approach | Description |
|----------|-------------|
| **Schema registries** | Confluent Schema Registry, AWS Glue Schema Registry — enforce Avro/Protobuf/JSON schema compatibility on write |
| **dbt contracts** | dbt model contracts (v1.5+) — enforce column names, types, and constraints at build time |
| **API contracts** | Protobuf/gRPC service definitions, OpenAPI specs |
| **CI/CD checks** | Run schema diff checks in pull requests |

## Data Lineage

Tracking where data comes from, how it was transformed, and where it flows to.

### Why Lineage Matters

- **Impact analysis** — before changing a table, see what downstream reports/models depend on it
- **Root cause analysis** — when a dashboard shows wrong numbers, trace back to the source
- **Compliance** — demonstrate how PII flows through systems (GDPR, CCPA)
- **Trust** — consumers can assess data quality by understanding its origins

### Lineage Tools

| Tool | Type | How It Works |
|------|------|-------------|
| **dbt** | Built-in | Generates lineage from SQL `ref()` and `source()` calls |
| **OpenLineage** | Open standard | Emits lineage events from Spark, Airflow, dbt, Flink |
| **Marquez** | Open-source catalog | Collects OpenLineage events; provides API and UI |
| **DataHub** (LinkedIn) | Open-source catalog | Metadata platform with lineage, discovery, governance |
| **Atlan** | Commercial | Data catalog with automated lineage, governance |
| **Alation** | Commercial | Data catalog, lineage, governance, search |
| **Monte Carlo** | Commercial | Data observability with automatic lineage |

### OpenLineage

An open standard for lineage metadata, backed by the Linux Foundation (LF AI & Data).

**How it works:**
1. Integrations in Spark, Airflow, dbt, Flink emit lineage events (JSON)
2. Events describe: job, input datasets, output datasets, facets (schema, quality metrics)
3. A backend (Marquez, Atlan, DataHub) collects and visualizes the graph

## Data Cataloging

A searchable inventory of all datasets in an organization.

### Catalog Features

| Feature | Description |
|---------|-------------|
| Discovery | Search datasets by name, tag, column, owner |
| Documentation | Business descriptions, usage notes, sample queries |
| Lineage | Visual graph of data flow |
| Governance | Access policies, PII tags, classification |
| Quality | Freshness, completeness scores |
| Social | Dataset ratings, usage statistics, team ownership |

### Major Catalogs

| Tool | Type | Notes |
|------|------|-------|
| **Unity Catalog** | Databricks-native | Unified governance for tables, ML models, functions |
| **DataHub** | Open-source | LinkedIn-origin; extensible metadata model |
| **OpenMetadata** | Open-source | UI-first; supports 50+ connectors |
| **Apache Atlas** | Open-source | Hadoop ecosystem; mature but heavyweight |
| **Atlan** | Commercial | Active metadata; collaboration-focused |
| **Alation** | Commercial | Enterprise search and governance |
| **Collibra** | Commercial | Governance-focused; business glossary |

## PII Handling and Privacy

### Detection

| Approach | Tools |
|----------|-------|
| Pattern matching | Regex for SSN, email, phone, credit card |
| NLP-based | Presidio (Microsoft), AWS Comprehend, Google DLP |
| Metadata tagging | Manual or automated column classification in catalogs |

### Protection Techniques

| Technique | Description | Reversible? |
|-----------|-------------|-------------|
| **Encryption** | Encrypt at rest and in transit | Yes (with key) |
| **Tokenization** | Replace sensitive values with tokens | Yes (with token vault) |
| **Hashing** | One-way hash (SHA-256) | No |
| **Masking** | Replace with fake data (e.g., `****1234`) | No |
| **Anonymization** | Remove or generalize identifying info | No |
| **Pseudonymization** | Replace identifiers with consistent pseudonyms | Yes (with mapping) |
| **Differential privacy** | Add calibrated noise to query results | No |

### Compliance Frameworks

| Framework | Scope | Key Requirements |
|-----------|-------|-----------------|
| **GDPR** | EU residents | Right to deletion, data portability, consent, DPO |
| **CCPA/CPRA** | California residents | Right to know, delete, opt-out of sale |
| **HIPAA** | US healthcare | PHI protection, access controls, audit trails |
| **SOC 2** | Service organizations | Security, availability, processing integrity controls |
| **PCI DSS** | Payment card data | Encryption, access control, network segmentation |

### Best Practices

- Tag PII columns in the data catalog at ingestion time
- Apply column-level access controls (row/column masking in Snowflake, BigQuery, Unity Catalog)
- Maintain an inventory of all PII data locations
- Implement automated PII scanning in CI/CD pipelines
- Design deletion pipelines for GDPR/CCPA "right to be forgotten" requests
- Use separate environments with anonymized data for development and testing
