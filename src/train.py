#!/usr/bin/env python3
"""Dotrenowanie plT5-small do streszczania polskich artykulow."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from transformers import (
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

from src.config import (
    CHECKPOINT_DIR,
    DATA_PROCESSED,
    MAX_SOURCE_LENGTH,
    MAX_TARGET_LENGTH,
    MODEL_NAME,
    OUTPUT_DIR,
    SEED,
    SOURCE_PREFIX,
)
from src.dataset import load_split, tokenize_batch
from src.metrics import rouge_scores
from src.modeling import load_seq2seq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--output-dir", type=Path, default=CHECKPOINT_DIR / "plt5-small-summarizer")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--eval-generate", action="store_true")
    parser.add_argument("--one-per-article", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.max_train_samples = args.max_train_samples or 32
        args.max_eval_samples = args.max_eval_samples or 8
        args.epochs = 1
        args.batch_size = 2
        args.grad_accum = 1
        args.one_per_article = True
        args.output_dir = CHECKPOINT_DIR / "smoke-plt5-small"

    set_seed(SEED)
    train_path = DATA_PROCESSED / "train.jsonl"
    val_path = DATA_PROCESSED / "val.jsonl"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError("Brak splitow. Uruchom python src/preprocess.py")

    tokenizer, model = load_seq2seq(args.model_name)

    train_ds = load_split(train_path, args.max_train_samples, args.one_per_article)
    val_ds = load_split(val_path, args.max_eval_samples, args.one_per_article)

    def _tokenize(batch):
        return tokenize_batch(
            batch,
            tokenizer,
            MAX_SOURCE_LENGTH,
            MAX_TARGET_LENGTH,
            SOURCE_PREFIX,
        )

    train_tok = train_ds.map(_tokenize, batched=True, remove_columns=train_ds.column_names)
    val_tok = val_ds.map(_tokenize, batched=True, remove_columns=val_ds.column_names)

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        predictions = np.where(predictions != -100, predictions, tokenizer.pad_token_id)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        return rouge_scores(decoded_preds, decoded_labels)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=10,
        predict_with_generate=args.eval_generate,
        generation_max_length=MAX_TARGET_LENGTH,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        report_to=[],
        seed=SEED,
        fp16=False,
        bf16=False,
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model),
        compute_metrics=compute_metrics if args.eval_generate else None,
    )

    print(
        json.dumps(
            {
                "device": "cuda" if torch.cuda.is_available() else "cpu",
                "train_samples": len(train_tok),
                "val_samples": len(val_tok),
                "model": args.model_name,
                "output_dir": str(args.output_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    metrics = trainer.evaluate()
    metrics_path = OUTPUT_DIR / ("smoke_train_metrics.json" if args.smoke else "train_metrics.json")
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Checkpoint: {args.output_dir}")


if __name__ == "__main__":
    main()
