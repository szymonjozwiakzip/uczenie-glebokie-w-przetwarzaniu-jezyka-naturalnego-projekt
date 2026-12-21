#!/usr/bin/env python3
"""Pobiera zbior streszczen do data/raw/. Nie wrzuca danych na Gita."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets import load_dataset

from src.config import DATA_RAW, DATASET_CONFIG, DATASET_NAME, DATASET_URL


def main() -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    out_path = DATA_RAW / "summarization_polish.jsonl"
    meta_path = DATA_RAW / "dataset_meta.json"

    if out_path.exists() and out_path.stat().st_size > 1_000_000:
        print(f"Zbior juz jest w {out_path}")
        return

    print(f"Pobieram {DATASET_NAME} z {DATASET_URL}")
    if DATASET_CONFIG:
        dataset = load_dataset(DATASET_NAME, DATASET_CONFIG)
    else:
        dataset = load_dataset(DATASET_NAME)
    print("Splity:", {name: len(split) for name, split in dataset.items()})

    rows = []
    for split_name, split in dataset.items():
        columns = split.column_names
        source_col = "source" if "source" in columns else columns[0]
        target_col = "target" if "target" in columns else columns[1]
        for idx, example in enumerate(split):
            rows.append(
                {
                    "id": f"{split_name}-{idx}",
                    "split_original": split_name,
                    "source": example[source_col],
                    "target": example[target_col],
                }
            )

    with out_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    meta = {
        "dataset": DATASET_NAME,
        "config": DATASET_CONFIG,
        "url": DATASET_URL,
        "n_rows": len(rows),
        "splits_original": {name: len(split) for name, split in dataset.items()},
        "columns": list(dataset[next(iter(dataset))].column_names),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Zapisano {len(rows)} rekordow do {out_path}")


if __name__ == "__main__":
    main()
