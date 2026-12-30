#!/usr/bin/env python3
"""Build a small deterministic UTF-8 sample for the native BOLT BPE trainer."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Iterator


def extract_text(record: object) -> str:
    if isinstance(record, str):
        return record
    if not isinstance(record, dict):
        return ""
    for key in ("text", "content", "document", "body"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    messages = record.get("messages") or record.get("conversations")
    if isinstance(messages, list):
        parts = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            value = message.get("content") or message.get("value") or message.get("text")
            if isinstance(value, str) and value.strip():
                role = str(message.get("role") or message.get("from") or "").strip()
                parts.append(f"{role}: {value.strip()}".strip())
        return "\n".join(parts)
    return ""


def iter_documents(root: Path) -> Iterator[str]:
    paths = [root] if root.is_file() else sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".txt", ".jsonl", ".ndjson"}
    )
    if not paths:
        raise FileNotFoundError(f"No TXT/JSONL files found under {root}")
    for path in paths:
        suffix = path.suffix.lower()
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            if suffix in {".jsonl", ".ndjson"}:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    try:
                        record: Any = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(f"Invalid JSONL at {path}:{line_number}: {error}") from error
                    text = extract_text(record)
                    if text:
                        yield text
            else:
                # Yield lines one at a time so a multi-gigabyte TXT file is
                # never accumulated in memory during reservoir sampling.
                for line in handle:
                    clean_line = line.strip()
                    if clean_line:
                        yield clean_line


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Dataset file or directory")
    parser.add_argument("--output", default="tokenizer_sample.txt")
    parser.add_argument("--max-chars", type=int, default=100_000)
    parser.add_argument("--reservoir-size", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261230)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_chars < 10_000 or args.reservoir_size <= 0:
        raise ValueError("--max-chars must be >= 10000 and reservoir-size must be positive")
    rng = random.Random(args.seed)
    reservoir: list[str] = []
    seen = 0
    for document in iter_documents(Path(args.input)):
        clean = " ".join(document.split())
        if not clean:
            continue
        seen += 1
        if len(reservoir) < args.reservoir_size:
            reservoir.append(clean)
        else:
            index = rng.randrange(seen)
            if index < args.reservoir_size:
                reservoir[index] = clean

    rng.shuffle(reservoir)
    selected: list[str] = []
    used_chars = 0
    for document in reservoir:
        remaining = args.max_chars - used_chars
        if remaining <= 0:
            break
        chunk = document[:remaining]
        if chunk:
            selected.append(chunk)
            used_chars += len(chunk)

    if used_chars < 10_000:
        raise ValueError(f"Only {used_chars} sample characters were found; need at least 10000")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for document in selected:
            handle.write(document.replace("\n", " ") + "\n")

    print(f"Documents scanned: {seen}")
    print(f"Sample documents: {len(selected)}")
    print(f"Sample characters: {used_chars}")
    print(f"Output: {output.resolve()}")


if __name__ == "__main__":
    main()
