---
name: add-subtopic
description: Add a new sub-topic .md file to an existing topic folder and update its index.json and README.md
argument-hint: [topic] [subtopic]
allowed-tools: Read Write Edit Glob Grep
---

Add a new sub-topic to an existing topic folder.

- **Topic folder:** `$0`
- **Sub-topic name:** `$1` (will be converted to kebab-case for the filename)
- **Full arguments string (for context):** `$ARGUMENTS`

If either argument is missing, ask the user which topic and sub-topic name before proceeding.

## Steps

1. **Verify the topic exists** — Use Glob to confirm `$0/` exists at the repo root. If not, tell the user and suggest `/new-topic $0` instead.

2. **Check index.json first** — Per CLAUDE.md's "Expanding existing content" rule, read `$0/index.json` to see if the concept is already covered. If a close match exists, surface it to the user and confirm before creating a new file.

3. **Create the `.md` file** — At `$0/<subtopic-kebab-case>.md`:
   - Start with `# <Sub-topic Title>` (Title Case)
   - Add a short overview paragraph placeholder
   - Leave the rest of the structure to the user or a follow-up research step

4. **Update `$0/index.json`** — Add at least one entry for the new file:
   ```json
   { "concept": "<sub-topic title>", "file": "<subtopic-kebab-case>.md", "section": "", "tags": [] }
   ```
   Preserve existing entries. Keep the JSON valid and sorted by `concept`.

5. **Update `$0/README.md`** — Add a bullet under the "Files" section linking to the new file with a short description placeholder.

6. **Report back** — List what was created/updated and remind the user to:
   - Fill in the `.md` content
   - Add more `index.json` entries as concepts are added
   - Update `papers.json` when citing papers

## Rules

- Never overwrite an existing `.md` file. If the target path exists, fail and ask how to proceed.
- Preserve existing entries in `index.json` and `README.md`.
- JSON must remain valid after edits.
