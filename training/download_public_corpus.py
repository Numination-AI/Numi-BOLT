#!/usr/bin/env python3
"""Download a bounded, reproducible starter corpus for Numi-BOLT.

The script downloads public datasets at runtime; it does not vendor data into Git.
Outputs are JSONL files accepted by training/train.py and training/sft.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

try:
    from datasets import load_dataset
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. Run: pip install -r training/requirements.txt"
    ) from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="/kaggle/tmp/bolt-data")
    parser.add_argument("--max-pretrain-chars", type=int, default=25_000_000)
    parser.add_argument("--max-pretrain-docs", type=int, default=50_000)
    parser.add_argument("--max-sft-examples", type=int, default=12_000)
    parser.add_argument("--languages", default="es,en", help="OASST1 languages")
    parser.add_argument("--seed", type=int, default=20261230)
    return parser.parse_args()


def stream_dataset(repo: str, config: str | None = None):
    kwargs: dict[str, Any] = {"split": "train", "streaming": True}
    if config:
        return load_dataset(repo, config, **kwargs)
    return load_dataset(repo, **kwargs)


def clean_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.replace("\x00", " ").split())


def write_pretrain_source(
    output: Path,
    repo: str,
    config: str | None,
    formatter,
    remaining_chars: int,
    remaining_docs: int,
) -> tuple[int, int]:
    if remaining_chars <= 0 or remaining_docs <= 0:
        return 0, 0

    written = chars = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        dataset = stream_dataset(repo, config)
        with output.open("w", encoding="utf-8") as handle:
            for row in dataset:
                if remaining_chars <= 0 or remaining_docs <= 0:
                    break
                text = clean_text(formatter(row))
                if len(text) < 80:
                    continue
                text = text[:remaining_chars]
                if len(text) < 80:
                    break
                handle.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                size = len(text)
                written += 1
                chars += size
                remaining_chars -= size
                remaining_docs -= 1
    except Exception as exc:
        print(f"[WARN] No se pudo descargar {repo} ({config or 'default'}): {exc}", file=sys.stderr)
        output.unlink(missing_ok=True)
        return 0, 0

    print(f"[OK] {repo}/{config or 'default'}: {written:,} documentos, {chars:,} caracteres")
    return written, chars


def row_value(row: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def download_pretraining(root: Path, args: argparse.Namespace) -> tuple[int, int]:
    out = root / "pretrain"
    remaining_chars = args.max_pretrain_chars
    remaining_docs = args.max_pretrain_docs
    total_docs = total_chars = 0

    sources = [
        (
            "cosmopedia_en.jsonl",
            "HuggingFaceTB/smollm-corpus",
            "cosmopedia-v2",
            lambda row: row.get("text", ""),
            0.50,
            0.50,
        ),
        (
            "wikipedia_es.jsonl",
            "wikimedia/wikipedia",
            "20231101.es",
            lambda row: row.get("text", ""),
            0.30,
            0.30,
        ),
        (
            "codealpaca.jsonl",
            "sahil2801/CodeAlpaca-20k",
            None,
            lambda row: (
                "### Instruction\n" + row_value(row, "instruction", "prompt")
                + ("\n### Input\n" + row["input"].strip() if isinstance(row.get("input"), str) and row["input"].strip() else "")
                + "\n### Answer\n" + row_value(row, "output", "response")
            ),
            0.20,
            0.20,
        ),
    ]

    # Reserve a share for every source so the first large dataset cannot
    # consume the whole budget before Spanish and code data are added.
    for filename, repo, config, formatter, char_share, doc_share in sources:
        char_budget = max(1, int(args.max_pretrain_chars * char_share))
        doc_budget = max(1, int(args.max_pretrain_docs * doc_share))
        docs, chars = write_pretrain_source(
            out / filename, repo, config, formatter, char_budget, doc_budget
        )
        total_docs += docs
        total_chars += chars

    if total_docs < 2:
        raise RuntimeError(
            "No se pudo crear el corpus de preentrenamiento. Revisa Internet, "
            "el espacio disponible y los mensajes [WARN] anteriores."
        )
    return total_docs, total_chars


def download_sft(root: Path, args: argparse.Namespace) -> int:
    output = root / "sft" / "oasst1_es_en.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    languages = {item.strip() for item in args.languages.split(",") if item.strip()}

    try:
        dataset = stream_dataset("OpenAssistant/oasst1")
        rows: list[dict[str, Any]] = []
        for row in dataset:
            lang = row.get("lang")
            text = clean_text(row.get("text"))
            if lang in languages and text:
                rows.append({
                    "message_id": row.get("message_id"),
                    "parent_id": row.get("parent_id"),
                    "role": row.get("role"),
                    "lang": lang,
                    "text": text,
                })
    except Exception as exc:
        print(f"[WARN] No se pudo descargar OpenAssistant/oasst1: {exc}", file=sys.stderr)
        return 0

    by_id = {
        row["message_id"]: row
        for row in rows
        if isinstance(row.get("message_id"), str) and row["message_id"]
    }
    written = 0
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            if written >= args.max_sft_examples:
                break
            if row.get("role") != "assistant":
                continue
            parent = by_id.get(row.get("parent_id"))
            if not parent or parent.get("role") != "prompter":
                continue
            if parent.get("lang") != row.get("lang"):
                continue
            prompt = parent["text"].strip()
            response = row["text"].strip()
            if len(prompt) < 8 or len(response) < 8:
                continue
            example = {
                "prompt": prompt,
                "response": response,
                "lang": row["lang"],
                "source": "OpenAssistant/oasst1",
            }
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")
            written += 1

    print(f"[OK] OpenAssistant/oasst1: {written:,} pares de conversación ({','.join(sorted(languages))})")
    return written


def main() -> None:
    args = parse_args()
    if min(args.max_pretrain_chars, args.max_pretrain_docs, args.max_sft_examples) <= 0:
        raise ValueError("Los límites deben ser mayores que cero")

    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)

    docs, chars = download_pretraining(root, args)
    sft_count = download_sft(root, args)

    manifest = {
        "pretraining": {
            "path": str(root / "pretrain"),
            "documents": docs,
            "characters": chars,
            "sources": [
                "HuggingFaceTB/smollm-corpus:cosmopedia-v2",
                "wikimedia/wikipedia:20231101.es",
                "sahil2801/CodeAlpaca-20k",
            ],
        },
        "sft": {
            "path": str(root / "sft"),
            "examples": sft_count,
            "sources": ["OpenAssistant/oasst1"],
            "languages": sorted({item.strip() for item in args.languages.split(",") if item.strip()}),
        },
        "note": "Starter corpus only; not sufficient by itself for production-quality model training.",
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
