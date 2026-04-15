#!/usr/bin/env python3
"""Validate knowledge base internal consistency."""

import json
import re
import sys
from pathlib import Path


def find_topics(base: Path) -> list[Path]:
    """Find all topic directories (those containing index.json)."""
    return sorted(
        p.parent
        for p in base.rglob("*/index.json")
        if p.parent != base and "assets" not in p.parts
    )


def extract_headings(md_path: Path) -> set[str]:
    """Extract all markdown headings from a file."""
    headings = set()
    for line in md_path.read_text().splitlines():
        m = re.match(r"^#{1,6}\s+(.+)$", line)
        if m:
            headings.add(m.group(1).strip())
    return headings


def validate_index(topic_dir: Path, errors: list[str]):
    """Check that every index.json entry points to a real file and section."""
    index_path = topic_dir / "index.json"
    if not index_path.exists():
        return
    entries = json.loads(index_path.read_text())
    if not isinstance(entries, list):
        errors.append(f"[{topic_dir.name}] index.json is not an array")
        return

    heading_cache: dict[str, set[str]] = {}

    for entry in entries:
        concept = entry.get("concept", "?")
        file_name = entry.get("file", "")
        section = entry.get("section", "")
        file_path = topic_dir / file_name

        if not file_path.exists():
            errors.append(
                f"[{topic_dir.name}] index entry '{concept}' references missing file: {file_name}"
            )
            continue

        if file_name not in heading_cache:
            heading_cache[file_name] = extract_headings(file_path)

        if section and section not in heading_cache[file_name]:
            errors.append(
                f"[{topic_dir.name}] index entry '{concept}' references missing section '{section}' in {file_name}"
            )


def validate_papers(topic_dir: Path, errors: list[str]):
    """Check that every papers.json referenced_in file exists."""
    papers_path = topic_dir / "papers.json"
    if not papers_path.exists():
        return
    papers = json.loads(papers_path.read_text())
    if not isinstance(papers, list):
        errors.append(f"[{topic_dir.name}] papers.json is not an array")
        return

    for paper in papers:
        title = paper.get("title", "?")
        for ref_file in paper.get("referenced_in", []):
            if not (topic_dir / ref_file).exists():
                errors.append(
                    f"[{topic_dir.name}] paper '{title}' references missing file: {ref_file}"
                )


def main():
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    base = base.resolve()

    if not base.is_dir():
        print(f"Error: {base} is not a directory")
        sys.exit(1)

    topics = find_topics(base)
    if not topics:
        print(f"No topics found in {base}")
        sys.exit(1)

    print(f"Validating {len(topics)} topics in {base}\n")

    errors: list[str] = []
    for topic_dir in topics:
        print(f"  Checking {topic_dir.name}/")
        validate_index(topic_dir, errors)
        validate_papers(topic_dir, errors)

    print()
    if errors:
        print(f"Found {len(errors)} error(s):\n")
        for e in errors:
            print(f"  ✗ {e}")
        sys.exit(1)
    else:
        print("All checks passed.")


if __name__ == "__main__":
    main()
