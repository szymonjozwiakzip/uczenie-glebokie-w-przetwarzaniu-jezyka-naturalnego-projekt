#!/usr/bin/env python3
"""Baseline: te same artykuly przez lokalny model Ollama, bez treningu."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import DATA_PROCESSED, OLLAMA_MODEL, OLLAMA_URL, OUTPUT_DIR
from src.dataset import load_jsonl

ZERO_SHOT_PROMPT = """Streszcz ponizszy artykul po polsku w 3-5 zdaniach.
Nie dodawaj faktow, ktorych nie ma w tekscie.
Zwroc samo streszczenie, bez wstepu.

Artykul:
{article}

Streszczenie:"""

FEW_SHOT_PROMPT = """Streszcz artykul po polsku w 3-5 zdaniach. Nie dodawaj faktow spoza tekstu.

Przyklad:
Artykul: Biblioteka miejska bedzie zamknieta w poniedzialek z powodu awarii ogrzewania. Czytelnicy moga korzystac z filii na drugim koncu miasta. Wypozyczenia z terminami na poniedzialek zostana automatycznie przedluzone o jeden dzien.
Streszczenie: Biblioteka miejska nieczynna w poniedzialek przez awarie ogrzewania. Czytelnicy moga isc do filii, a terminy zwrotu z tego dnia przesunieto o dzien.

Artykul:
{article}

Streszczenie:"""


def ollama_generate(model: str, prompt: str, url: str) -> str:
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": 180},
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        url.rstrip("/") + "/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        data = json.loads(response.read().decode("utf-8"))
    return (data.get("response") or "").strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--max-samples", type=int, default=20)
    parser.add_argument("--model", default=OLLAMA_MODEL)
    parser.add_argument("--mode", default="zero-shot", choices=["zero-shot", "few-shot"])
    parser.add_argument("--url", default=OLLAMA_URL)
    args = parser.parse_args()

    rows = load_jsonl(DATA_PROCESSED / f"{args.split}.jsonl")[: args.max_samples]
    template = ZERO_SHOT_PROMPT if args.mode == "zero-shot" else FEW_SHOT_PROMPT

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"ollama_{args.mode}_{args.split}.jsonl"

    with out_path.open("w", encoding="utf-8") as handle:
        for idx, row in enumerate(rows, start=1):
            prompt = template.format(article=row["source"][:6000])
            try:
                prediction = ollama_generate(args.model, prompt, args.url)
            except urllib.error.URLError as exc:
                raise SystemExit(f"Ollama nie odpowiada na {args.url}: {exc}") from exc
            record = {
                "id": row["id"],
                "source": row["source"],
                "reference": row["target"],
                "prediction": prediction,
                "model": args.model,
                "mode": args.mode,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"[{idx}/{len(rows)}] {row['id']}")

    print(f"Zapisano {out_path}")


if __name__ == "__main__":
    main()
