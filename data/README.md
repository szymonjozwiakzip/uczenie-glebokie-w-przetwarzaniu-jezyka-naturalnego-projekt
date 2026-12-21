# Dane

Zbiór nie jest trzymany w repozytorium. Pobiera go skrypt:

```bash
python data/download.py
```

## Wybrany zbiór

- nazwa: `allegro/summarization-polish-summaries-corpus`
- konfiguracja: domyślna (`default`)
- link: https://huggingface.co/datasets/allegro/summarization-polish-summaries-corpus
- język: polski
- zadanie: streszczenie artykułu prasowego (`source` -> `target`)
- rozmiar: 21666 par, ale tylko 569 unikalnych artykułów

To jest Polish Summaries Corpus (Ogrodniczuk i Kopeć, LREC 2014). Każdy artykuł ma wiele streszczeń od różnych anotatorów, ekstrakcyjnych i abstrakcyjnych. Dlatego nie wolno dzielić rekordów losowo: ten sam artykuł jest w oficjalnych splitach train/validation/test. `src/preprocess.py` dzieli unikalne artykuły 80/10/10 z seedem 42 i dopiero potem przypisuje wszystkie streszczenia danego artykułu do jednego splitu.

Oficjalne splity z HuggingFace nie są używane, bo przeciekają artykułami między train, val i test.

## Inne sprawdzone zbiory

- `allegro/summarization-allegro-articles`: ok. 100 tys. par, ale target wygląda na tytuł artykułu, nie na streszczenie
- `maciej-ogrodniczuk/polsum`: ten sam PSC w bogatszym formacie, jeden split
- `cnn_dailymail` / `xsum`: angielskie
- zbiory z projektu ASK (`DiverseSumm`, `WCEP`, `Multi-News`): kilka artykułów o jednym wydarzeniu, bez pary artykuł-streszczenie do treningu Seq2Seq

ASK porównuje zdania między artykułami i nie trenuje modelu Seq2Seq. Do tego projektu potrzebne są złote streszczenia, dlatego głównym zbiorem jest PSC.
