# Knowledge Base

A structured research repository covering AI foundations, mathematics, tools, and practical implementation.

## How This Is Organized

Each topic lives in its own folder with a standard structure: `README.md` (overview), `.md` files (deep content), `index.json` (concept lookup), `papers.json` (citations), and `resources.json` (external links). See [CLAUDE.md](CLAUDE.md) for the full convention.

A root-level [index.json](index.json) merges all per-topic concept indexes for cross-topic search. A root-level [papers.json](papers.json) deduplicates all cited papers across topics. Run `python scripts/validate.py .` to check internal consistency.

## Topics

| Topic | Description |
|-------|-------------|
| [ai-research/](ai-research/) | AI foundations, modern LLMs, training, retrieval systems, key challenges |
| [linear-algebra/](linear-algebra/) | Vectors, matrices, decomposition, norms — the math behind AI |
| [probability-and-statistics/](probability-and-statistics/) | Distributions, information theory, sampling, evaluation metrics |
| [python-for-ai/](python-for-ai/) | NumPy, PyTorch, Hugging Face, LLM APIs, RAG implementation |
| [prompt-engineering/](prompt-engineering/) | Techniques, patterns, and evaluation for LLM prompts |
| [ai-tools-and-platforms/](ai-tools-and-platforms/) | LLM providers, frameworks, vector DBs, MLOps, evaluation |
| [data-engineering/](data-engineering/) | Pipelines, storage, processing, data quality for AI |

## Suggested Learning Path

1. **Math foundations** — [linear-algebra/](linear-algebra/) + [probability-and-statistics/](probability-and-statistics/)
2. **AI theory** — [ai-research/](ai-research/)
3. **Hands-on Python** — [python-for-ai/](python-for-ai/)
4. **Prompt design** — [prompt-engineering/](prompt-engineering/)
5. **Data workflows** — [data-engineering/](data-engineering/)
6. **Production tools** — [ai-tools-and-platforms/](ai-tools-and-platforms/)
