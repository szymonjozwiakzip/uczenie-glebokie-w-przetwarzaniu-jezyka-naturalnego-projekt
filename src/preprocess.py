#!/usr/bin/env python3
"""Czyszczenie i podzial po artykulach, zeby ten sam tekst nie wpadl do train i test."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.model_selection import train_test_split

from src.config import (
    DATA_PROCESSED,
    DATA_RAW,
    MIN_SOURCE_CHARS,
    MIN_TARGET_CHARS,
    SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)
from src.text import normalize_text


def load_raw(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def article_key(source: str) -> str:
    return normalize_text(source).casefold()


def clean_pairs(rows: list[dict]) -> tuple[list[dict], dict]:
    stats = {
        "raw": len(rows),
        "empty": 0,
        "too_short": 0,
        "duplicate_pair": 0,
    }
    cleaned = []
    seen_pairs = set()

    for row in rows:
        source = normalize_text(row.get("source", ""))
        target = normalize_text(row.get("target", ""))
        if not source or not target:
            stats["empty"] += 1
            continue
        if len(source) < MIN_SOURCE_CHARS or len(target) < MIN_TARGET_CHARS:
            stats["too_short"] += 1
            continue
        pair = (article_key(source), target.casefold())
        if pair in seen_pairs:
            stats["duplicate_pair"] += 1
            continue
        seen_pairs.add(pair)
        cleaned.append(
            {
                "id": row.get("id"),
                "source": source,
                "target": target,
            }
        )

    stats["kept_pairs"] = len(cleaned)
    stats["kept_articles"] = len({article_key(row["source"]) for row in cleaned})
    return cleaned, stats


def split_by_article(rows: list[dict]) -> dict[str, list[dict]]:
    if abs((TRAIN_RATIO + VAL_RATIO + TEST_RATIO) - 1.0) > 1e-9:
        raise ValueError("Proporcje podzialu musza sumowac sie do 1.")

    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[article_key(row["source"])].append(row)

    articles = sorted(grouped)
    train_arts, temp_arts = train_test_split(
        articles,
        test_size=(1.0 - TRAIN_RATIO),
        random_state=SEED,
        shuffle=True,
    )
    relative_test = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
    val_arts, test_arts = train_test_split(
        temp_arts,
        test_size=relative_test,
        random_state=SEED,
        shuffle=True,
    )

    def collect(keys: list[str]) -> list[dict]:
        out = []
        for key in keys:
            out.extend(grouped[key])
        return out

    return {
        "train": collect(train_arts),
        "val": collect(val_arts),
        "test": collect(test_arts),
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=DATA_RAW / "summarization_polish.jsonl")
    args = parser.parse_args()

    if not args.raw.exists():
        raise FileNotFoundError(f"Brak {args.raw}. Najpierw uruchom python data/download.py")

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    cleaned, stats = clean_pairs(load_raw(args.raw))
    splits = split_by_article(cleaned)

    stats["split_source"] = "article-level-80-10-10"
    stats["seed"] = SEED
    for name, rows in splits.items():
        write_jsonl(DATA_PROCESSED / f"{name}.jsonl", rows)
        stats[f"n_{name}_pairs"] = len(rows)
        stats[f"n_{name}_articles"] = len({article_key(row["source"]) for row in rows})

    stats_path = DATA_PROCESSED / "split_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"Zapisano splity w {DATA_PROCESSED}")


if __name__ == "__main__":
    main()
