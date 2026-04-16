---
name: sync-indexes
description: Rebuild a topic's index.json and papers.json by scanning its .md files, surfacing drift
argument-hint: [topic] (omit to check all topics)
allowed-tools: Read Write Edit Glob Grep
---

Rebuild indexes from the actual `.md` content.

- **Target topic:** `$ARGUMENTS` (if empty, loop over every topic folder at the repo root)

## Steps

1. **Determine the target(s)** — If `$ARGUMENTS` is provided, sync only that topic. Otherwise, Glob `*/README.md` to enumerate all topics and process each.

2. **For each topic:**

   a. **Scan the `.md` files** — Read every `.md` file in the topic folder (except README.md). For each:
      - Collect every `##` / `###` heading as a potential `concept` entry (the section title becomes `concept`, the heading anchor becomes `section`).
      - Collect any paper references. Treat as a paper reference anything matching common citation patterns: author–year parentheticals (e.g., `(Vaswani et al., 2017)`), markdown links to arxiv.org / doi.org / openreview.net, or explicit "Paper:" lines.

   b. **Build the proposed index.json** — One entry per heading:
      ```json
      { "concept": "<heading text>", "file": "<file.md>", "section": "<anchor>", "tags": [] }
      ```
      Preserve `tags` from the existing `index.json` when an entry for the same `file` + `section` already exists.

   c. **Build the proposed papers.json** — Deduplicate across files. Preserve existing entries' metadata (authors, year, tags, url) when the title matches. Add `referenced_in` as the list of `.md` files that cite the paper. Sort by `year`.

   d. **Diff against existing files** — Report what would change:
      - New entries added
      - Entries removed (no longer found in `.md` files)
      - Entries modified (e.g., section renamed)

3. **Confirm before writing** — Show the diff to the user and ask for confirmation before overwriting `index.json` and `papers.json`. If the diff is empty, report "already in sync" and make no changes.

4. **Write the updated files** — Only on confirmation. Keep JSON valid and pretty-printed (2-space indent).

## Rules

- Never discard existing metadata (tags, authors, year, url, description) when the entry still exists — only add, remove, or update the fields tied to file location.
- Confirm before writing. Destructive sync without review is not allowed.
- Do not touch `resources.json` — that is curated manually.
