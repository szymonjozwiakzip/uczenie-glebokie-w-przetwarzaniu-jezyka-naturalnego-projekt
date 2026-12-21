#!/usr/bin/env python3
"""Krotka analiza dlugosci artykulow i streszczen."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
from src.config import DATA_PROCESSED, DATA_RAW, FIGURE_DIR, MODEL_NAME, OUTPUT_DIR
from src.modeling import load_tokenizer
from src.text import split_sentences


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def summarize_lengths(values: list[int]) -> dict:
    array = np.asarray(values, dtype=np.int32)
    return {
        "n": int(array.size),
        "min": int(array.min()),
        "p50": float(np.median(array)),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "max": int(array.max()),
        "mean": float(array.mean()),
    }


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw_path = DATA_RAW / "summarization_polish.jsonl"
    raw_rows = load_jsonl(raw_path)
    tokenizer = load_tokenizer(MODEL_NAME)

    source_chars = [len(row["source"] or "") for row in raw_rows]
    target_chars = [len(row["target"] or "") for row in raw_rows]
    source_sents = [len(split_sentences(row["source"] or "")) for row in raw_rows]
    target_sents = [len(split_sentences(row["target"] or "")) for row in raw_rows]

    sample = raw_rows[:2000]
    source_tokens = [
        len(tokenizer(row["source"] or "", truncation=False)["input_ids"]) for row in sample
    ]
    target_tokens = [
        len(tokenizer(row["target"] or "", truncation=False)["input_ids"]) for row in sample
    ]

    split_stats = {}
    split_stats_path = DATA_PROCESSED / "split_stats.json"
    if split_stats_path.exists():
        split_stats = json.loads(split_stats_path.read_text(encoding="utf-8"))

    report = {
        "raw_rows": len(raw_rows),
        "empty_source": sum(1 for row in raw_rows if not (row.get("source") or "").strip()),
        "empty_target": sum(1 for row in raw_rows if not (row.get("target") or "").strip()),
        "source_chars": summarize_lengths(source_chars),
        "target_chars": summarize_lengths(target_chars),
        "source_sentences": summarize_lengths(source_sents),
        "target_sentences": summarize_lengths(target_sents),
        "source_tokens_sample": summarize_lengths(source_tokens),
        "target_tokens_sample": summarize_lengths(target_tokens),
        "token_sample_size": len(sample),
        "split_stats": split_stats,
        "example": {
            "source": raw_rows[0]["source"][:400],
            "target": raw_rows[0]["target"][:400],
        },
    }

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(source_chars, bins=40, color="#2f5d8c")
    axes[0].set_title("Długość artykułu (znaki)")
    axes[0].set_xlabel("znaki")
    axes[0].set_ylabel("liczba rekordów")
    axes[1].hist(target_chars, bins=40, color="#8c4a2f")
    axes[1].set_title("Długość streszczenia (znaki)")
    axes[1].set_xlabel("znaki")
    fig.tight_layout()
    fig_path = FIGURE_DIR / "length_histograms.png"
    fig.savefig(fig_path, dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(source_tokens, bins=40, color="#2f5d8c")
    axes[0].axvline(512, color="black", linestyle="--", linewidth=1)
    axes[0].set_title("Długość artykułu (tokeny plT5, próbka)")
    axes[0].set_xlabel("tokeny")
    axes[1].hist(target_tokens, bins=40, color="#8c4a2f")
    axes[1].axvline(128, color="black", linestyle="--", linewidth=1)
    axes[1].set_title("Długość streszczenia (tokeny plT5, próbka)")
    axes[1].set_xlabel("tokeny")
    fig.tight_layout()
    token_fig = FIGURE_DIR / "token_histograms.png"
    fig.savefig(token_fig, dpi=140)
    plt.close(fig)

    out_path = OUTPUT_DIR / "eda.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Wykresy: {fig_path} oraz {token_fig}")


if __name__ == "__main__":
    main()
