---
name: lookup
description: Fast concept lookup across all topic index.json files without scanning markdown content
argument-hint: [concept or keyword]
allowed-tools: Read Glob Grep
---

Look up the concept "$ARGUMENTS" across every topic's `index.json`.

## Steps

1. **Find all index.json files** — Use Glob with pattern `*/index.json` from the repo root.

2. **Search each one** — Read each `index.json` and find entries where:
   - `concept` matches "$ARGUMENTS" (case-insensitive substring match), OR
   - any entry in `tags` matches "$ARGUMENTS" (case-insensitive substring match)

3. **Report results** — Format as a table:

   | Topic | Concept | File | Section | Tags |
   |-------|---------|------|---------|------|

   Group matches by topic folder. Use markdown links of the form `[topic/file.md#section](topic/file.md#section)` so the user can click through in the IDE.

4. **If no results** — Report that no matches were found in any `index.json`. Suggest either:
   - Trying a broader search term
   - Running `/cross-ref $ARGUMENTS` to search the actual `.md` content
   - Running `/sync-indexes` if indexes may be out of date

## Rules

- Do not read any `.md` files — this skill is explicitly the fast path.
- Do not modify any files — read-only.
- Case-insensitive matching on both `concept` and `tags`.
