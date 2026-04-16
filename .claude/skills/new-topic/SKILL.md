---
name: new-topic
description: Scaffold a new topic folder in the knowledge base following the structure defined in CLAUDE.md
argument-hint: [topic-name]
allowed-tools: Read Write Edit Glob
---

Scaffold a new topic folder named "$ARGUMENTS" in the knowledge base.

## Steps

1. **Validate the name** — Convert to kebab-case if needed. Fail if "$ARGUMENTS" is empty or contains invalid path characters.

2. **Check for collisions** — Use Glob to confirm a folder with this name does not already exist at the repo root.

3. **Create the folder structure** — Create these files inside `<topic-name>/`:

   - `README.md` — entry point with:
     - `# <Topic Title>` heading (Title Case, spaces)
     - One-paragraph overview
     - `## Files` section listing sub-topic `.md` files with short descriptions (leave placeholder text the user can fill in)

   - `index.json` — empty array `[]` initially, with a schema comment above is not needed (it's JSON). Start as `[]`. Later entries should follow:
     ```json
     { "concept": "", "file": "", "section": "", "tags": [] }
     ```

   - `papers.json` — empty array `[]`. Entry schema:
     ```json
     { "title": "", "authors": [], "year": 0, "tags": [], "referenced_in": [], "url": "" }
     ```

   - `resources.json` — empty array `[]`. Entry schema:
     ```json
     { "name": "", "url": "", "type": "", "description": "" }
     ```

4. **Update CLAUDE.md** — Add a bullet to the "Current Topics" section at the bottom:
   ```
   - `<topic-name>/` — <short description placeholder>
   ```

5. **Report back** — Tell the user what was created and suggest running `/add-subtopic <topic-name> <subtopic>` to add the first content file.

## Rules

- Do not create any `.md` content files beyond README.md — those are added via `/add-subtopic`.
- Do not invent a description for CLAUDE.md — use a clear `<short description placeholder>` string so the user fills it in.
- Kebab-case only for the folder name.
