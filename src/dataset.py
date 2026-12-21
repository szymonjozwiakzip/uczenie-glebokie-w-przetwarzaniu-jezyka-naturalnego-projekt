from __future__ import annotations

import json
from pathlib import Path

from datasets import Dataset


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def one_row_per_article(rows: list[dict]) -> list[dict]:
    seen = set()
    unique = []
    for row in rows:
        key = row["source"]
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def load_split(
    path: Path,
    max_samples: int | None = None,
    one_per_article: bool = False,
) -> Dataset:
    rows = load_jsonl(path)
    if one_per_article:
        rows = one_row_per_article(rows)
    if max_samples is not None:
        rows = rows[:max_samples]
    return Dataset.from_list(rows)


def tokenize_batch(batch, tokenizer, max_source_length: int, max_target_length: int, prefix: str):
    sources = [prefix + text for text in batch["source"]]
    model_inputs = tokenizer(
        sources,
        max_length=max_source_length,
        truncation=True,
        padding=False,
    )
    labels = tokenizer(
        text_target=batch["target"],
        max_length=max_target_length,
        truncation=True,
        padding=False,
    )
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs
