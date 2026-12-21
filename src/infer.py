#!/usr/bin/env python3
"""Inferencja z wytrenowanego checkpointu plT5."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from src.config import CHECKPOINT_DIR, MAX_SOURCE_LENGTH, MAX_TARGET_LENGTH, SOURCE_PREFIX
from src.modeling import load_seq2seq


def load_model(checkpoint: Path):
    tokenizer, model = load_seq2seq(str(checkpoint))
    model.eval()
    return tokenizer, model


def summarize(text: str, tokenizer, model, max_source_length: int, max_target_length: int) -> str:
    inputs = tokenizer(
        SOURCE_PREFIX + text,
        return_tensors="pt",
        truncation=True,
        max_length=max_source_length,
    )
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_length=max_target_length,
            num_beams=4,
            no_repeat_ngram_size=3,
        )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR / "plt5-small-summarizer")
    parser.add_argument("--text", type=str, default=None)
    parser.add_argument("--input-file", type=Path, default=None)
    parser.add_argument("--max-source-length", type=int, default=MAX_SOURCE_LENGTH)
    parser.add_argument("--max-target-length", type=int, default=MAX_TARGET_LENGTH)
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Brak checkpointu {args.checkpoint}")

    if args.text:
        text = args.text
    elif args.input_file:
        text = args.input_file.read_text(encoding="utf-8")
    else:
        raise SystemExit("Podaj --text albo --input-file")

    tokenizer, model = load_model(args.checkpoint)
    summary = summarize(
        text,
        tokenizer,
        model,
        args.max_source_length,
        args.max_target_length,
    )
    print(summary)


if __name__ == "__main__":
    main()
