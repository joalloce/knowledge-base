# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with this repository.

## Project Overview

A knowledge base for researching and documenting topics in depth. This is a research/documentation project, not a codebase.

## Structure Convention

Each topic lives in its own self-contained folder:

```
knowledge-base/
├── CLAUDE.md
├── topic-a/
│   ├── README.md        ← overview + links to all files in this topic
│   ├── index.json       ← concept → file#section lookup for this topic
│   ├── papers.json      ← all referenced papers with metadata + tags
│   ├── resources.json   ← curated external sources
│   └── *.md             ← one file per sub-topic area
├── topic-b/
│   └── (same structure)
```

### File Roles

- **README.md** — entry point for each topic. Lists all sub-topic files with short descriptions.
- **index.json** — concept-to-location map. Each entry has: `concept`, `file`, `section`, `tags`. Use this for lookups instead of scanning all .md files.
- **papers.json** — all referenced papers. Each entry has: `title`, `authors`, `year`, `tags`, `referenced_in` (list of .md files), optional `url`. Sorted by year. Deduplicated across files.
- **resources.json** — external sources (websites, tools, datasets). Each entry has: `name`, `url`, `type`, `description`.
- **.md files** — deep research content. Use markdown headings for structure. No table-of-contents needed inside files (headings are sufficient). Use tables for comparisons and structured data.

## How to Work in This Repo

### Adding a new topic
1. Create a new folder (kebab-case): `new-topic/`
2. Create `README.md` with overview and links
3. Create `.md` files for each sub-area
4. Create `index.json` from all concepts across the .md files
5. Create `papers.json` from all referenced papers
6. Optionally create `resources.json` for external sources

### Expanding existing content
1. Check `index.json` first to find if a concept is already covered
2. Add content to the appropriate `.md` file
3. Update `index.json` with new concepts
4. Update `papers.json` with any new paper references

### Answering questions about a topic
1. Read the topic's `index.json` to find the relevant file and section
2. Read only the relevant section, not the entire file
3. Reference `papers.json` for supporting citations

## Current Topics

- `ai-research/` — AI foundations, modern AI, training, retrieval systems, key challenges
- `linear-algebra/` — vectors, matrices, decomposition, norms — the math behind AI (stub, to expand)
- `probability-and-statistics/` — distributions, information theory, sampling, metrics — how models learn and are evaluated (stub, to expand)
- `python-for-ai/` — NumPy, PyTorch, Hugging Face, LLM APIs, RAG implementation — hands-on tools (stub, to expand)
- `prompt-engineering/` — techniques, patterns, and evaluation for designing effective LLM prompts (stub, to expand)
- `ai-tools-and-platforms/` — LLM providers, frameworks, vector DBs, MLOps, evaluation tools (stub, to expand)
- `data-engineering/` — pipelines, storage, processing, data quality, and data workflows for AI (stub, to expand)
