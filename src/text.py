import re

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
WHITESPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    if text is None:
        return ""
    return WHITESPACE.sub(" ", str(text)).strip()


def split_sentences(text: str) -> list[str]:
    text = normalize_text(text)
    if not text:
        return []
    parts = [part.strip() for part in SENTENCE_SPLIT.split(text) if part.strip()]
    return parts or [text]


def lead_n(text: str, n: int = 3) -> str:
    sentences = split_sentences(text)
    return " ".join(sentences[:n])
