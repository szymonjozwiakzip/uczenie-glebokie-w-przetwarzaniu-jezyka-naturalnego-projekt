#!/usr/bin/env python3
"""Ewaluacja na zbiorze testowym: lead-3, checkpoint Seq2Seq, opcjonalnie Ollama."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tqdm import tqdm

from src.config import CHECKPOINT_DIR, DATA_PROCESSED, MAX_SOURCE_LENGTH, MAX_TARGET_LENGTH, OUTPUT_DIR
from src.dataset import load_jsonl
from src.infer import load_model, summarize
from src.metrics import bertscore_f1, rouge_scores
from src.text import lead_n


def evaluate_pairs(predictions: list[str], references: list[str], with_bertscore: bool) -> dict:
    metrics = rouge_scores(predictions, references)
    if with_bertscore:
        metrics["bertscore_f1"] = bertscore_f1(predictions, references, lang="pl")
    metrics["n"] = len(predictions)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--max-samples", type=int, default=50)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR / "plt5-small-summarizer")
    parser.add_argument("--ollama-file", type=Path, default=None)
    parser.add_argument("--bertscore", action="store_true")
    parser.add_argument("--skip-model", action="store_true")
    args = parser.parse_args()

    rows = load_jsonl(DATA_PROCESSED / f"{args.split}.jsonl")[: args.max_samples]
    references = [row["target"] for row in rows]
    results = {}
    predictions_dump = {"lead3": [], "model": [], "ollama": []}

    lead_preds = [lead_n(row["source"], 3) for row in rows]
    results["lead3"] = evaluate_pairs(lead_preds, references, args.bertscore)
    predictions_dump["lead3"] = lead_preds

    if not args.skip_model:
        if not args.checkpoint.exists():
            raise FileNotFoundError(f"Brak checkpointu {args.checkpoint}")
        tokenizer, model = load_model(args.checkpoint)
        model_preds = []
        for row in tqdm(rows, desc="plt5"):
            model_preds.append(
                summarize(row["source"], tokenizer, model, MAX_SOURCE_LENGTH, MAX_TARGET_LENGTH)
            )
        results["plt5"] = evaluate_pairs(model_preds, references, args.bertscore)
        predictions_dump["model"] = model_preds

    if args.ollama_file:
        ollama_rows = load_jsonl(args.ollama_file)
        by_id = {row["id"]: row["prediction"] for row in ollama_rows}
        ollama_preds = [by_id[row["id"]] for row in rows if row["id"] in by_id]
        ollama_refs = [row["target"] for row in rows if row["id"] in by_id]
        if ollama_preds:
            results["ollama"] = evaluate_pairs(ollama_preds, ollama_refs, args.bertscore)
            predictions_dump["ollama"] = ollama_preds

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = OUTPUT_DIR / f"eval_{args.split}.json"
    metrics_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    examples_path = OUTPUT_DIR / f"eval_{args.split}_examples.json"
    examples = []
    for idx, row in enumerate(rows[:8]):
        item = {
            "id": row["id"],
            "reference": row["target"],
            "lead3": predictions_dump["lead3"][idx],
        }
        if predictions_dump["model"]:
            item["plt5"] = predictions_dump["model"][idx]
        examples.append(item)
    examples_path.write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"Zapisano {metrics_path}")


if __name__ == "__main__":
    main()
