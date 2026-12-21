# Automatyczne streszczanie polskich artykułów

Projekt końcowy z przedmiotu Uczenie głębokie w przetwarzaniu tekstu.
Model encoder-decoder `allegro/plt5-small` jest dotrenowywany do streszczania polskich artykułów.
Lokalny LLM z Ollamy (Bielik) służy tylko jako baseline do porównania, bez treningu.

Termin oddania: 31 stycznia 2027 r.

## Wymagania

- Python 3.14
- ok. 8 GB wolnego RAM przy treningu na CPU
- opcjonalnie Ollama z modelem `SpeakLeash/bielik-11b-v3.0-instruct:Q4_K_M`

Na tym komputerze nie ma CUDA. Trening idzie na CPU.

## Instalacja

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dane

Zbiór nie jest w repozytorium.

```bash
python data/download.py
python src/preprocess.py
python src/eda.py
```

Źródło: [allegro/summarization-polish-summaries-corpus](https://huggingface.co/datasets/allegro/summarization-polish-summaries-corpus) (Polish Summaries Corpus).

`src/preprocess.py` usuwa puste i za krótkie rekordy oraz zduplikowane pary artykuł-streszczenie. Zbiór ma 569 unikalnych artykułów i wiele streszczeń na artykuł. Oficjalne splity z HuggingFace powtarzają te same artykuły w train, val i test, więc dzielimy unikalne artykuły 80/10/10 z seedem 42.

## Trening

Szybki test pipeline:

```bash
python src/train.py --smoke
```

Pełniejszy bieg na CPU, na podzbiorze:

```bash
python src/train.py --one-per-article --epochs 3 --batch-size 2 --grad-accum 4
```

Na CPU lepiej zacząć od jednego streszczenia na artykuł (`--one-per-article`). Pełny zbiór ma po kilkanaście streszczeń na ten sam tekst.

Checkpoint ładuje się do `checkpoints/plt5-small-summarizer/`.

## Inferencja

```bash
python src/infer.py --checkpoint checkpoints/smoke-plt5-small --text "Wklej tutaj treść artykułu..."
```

## Baseline Ollama

Ollama musi działać lokalnie na porcie 11434.

```bash
python src/infer_ollama.py --split test --max-samples 20 --mode zero-shot
python src/evaluate.py --checkpoint checkpoints/plt5-small-summarizer --max-samples 50 --ollama-file outputs/ollama_zero-shot_test.jsonl
```

`src/evaluate.py` liczy ROUGE-1, ROUGE-2 i ROUGE-L. BERTScore włącza flaga `--bertscore`.
Dodatkowo jest baseline ekstrakcyjny lead-3, czyli pierwsze trzy zdania artykułu.

## Struktura

- `data/download.py` - pobranie zbioru
- `src/preprocess.py` - czyszczenie i splity
- `src/eda.py` - długości tekstów i wykresy
- `src/train.py` - trening Seq2Seq
- `src/evaluate.py` - ROUGE / BERTScore
- `src/infer.py` - streszczenie z checkpointu
- `src/infer_ollama.py` - baseline Bielik
- `AI_PROMPTS.md` - prompty użyte przy pracy z AI

## Wykorzystanie AI

Przy składaniu repozytorium korzystałem z agenta Grok w Cursorze. Narzędzie pomogło przejrzeć wymagania z PDF, sprawdzić projekt ASK, dobrać zbiór i napisać szkielet kodu. Wszystkie prompty są w `AI_PROMPTS.md`. Kod, wyniki i raport trzeba sprawdzić przed oddaniem.
