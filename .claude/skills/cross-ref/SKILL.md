---
name: cross-ref
description: Find where a concept appears across multiple topics to surface overlapping coverage
argument-hint: [concept or keyword]
allowed-tools: Read Glob Grep
---

Find every place the concept "$ARGUMENTS" appears across the knowledge base — both in indexes and in `.md` content — to surface overlap between topics.

## Steps

1. **Index search** — For each `*/index.json`, find entries where `concept` or any `tags` entry matches "$ARGUMENTS" (case-insensitive substring match).

2. **Content search** — Use Grep with `-i` across all `.md` files for "$ARGUMENTS". Collect matches as `file:line` references.

3. **Paper search** — For each `*/papers.json`, find entries where `title` or any `tags` entry matches "$ARGUMENTS". Note which `.md` files reference them (from the `referenced_in` field).

4. **Aggregate by topic** — Group all three result types under each topic folder. Report in this format:

   ### <topic-name>
   **Indexed concepts:** <list with links>
   **Content matches:** <file:line references>
   **Related papers:** <paper titles + referenced_in files>

5. **Overlap summary** — At the end, if the concept appears in more than one topic, call out the overlap explicitly:
   > Concept "<term>" appears in N topics: <list>. Consider whether coverage is coherent across them or if content should be consolidated / cross-linked.

6. **If no results** — Report no matches and suggest related terms that did appear (if any fuzzy matches exist).

## Rules

- Read-only. Never modify files.
- Always include file paths as clickable markdown links.
- Be explicit about whether matches came from indexes, content, or papers — they carry different weight.
