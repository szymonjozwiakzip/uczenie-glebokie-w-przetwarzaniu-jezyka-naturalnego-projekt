from __future__ import annotations

from rouge_score import rouge_scorer


def rouge_scores(predictions: list[str], references: list[str]) -> dict[str, float]:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    n = max(len(predictions), 1)
    for pred, ref in zip(predictions, references):
        scores = scorer.score(ref, pred)
        for key in totals:
            totals[key] += scores[key].fmeasure
    return {key: value / n for key, value in totals.items()}


def bertscore_f1(predictions: list[str], references: list[str], lang: str = "pl") -> float:
    from bert_score import score

    _, _, f1 = score(predictions, references, lang=lang, verbose=False)
    return float(f1.mean().item())
