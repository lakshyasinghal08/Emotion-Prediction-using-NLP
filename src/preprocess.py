"""Text preprocessing and dataset loading utilities for EmotionSense AI."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.utils import get_logger

logger = get_logger(__name__)

# Common English contractions expanded to preserve negation and sentiment cues
CONTRACTIONS: dict[str, str] = {
    "im": "i am",
    "i'm": "i am",
    "ive": "i have",
    "i've": "i have",
    "id": "i would",
    "i'd": "i would",
    "ill": "i will",
    "i'll": "i will",
    "youre": "you are",
    "you're": "you are",
    "theyre": "they are",
    "they're": "they are",
    "weve": "we have",
    "we've": "we have",
    "didnt": "did not",
    "didn't": "did not",
    "dont": "do not",
    "don't": "do not",
    "doesnt": "does not",
    "doesn't": "does not",
    "cant": "can not",
    "can't": "can not",
    "couldnt": "could not",
    "couldn't": "could not",
    "wont": "will not",
    "won't": "will not",
    "wouldnt": "would not",
    "wouldn't": "would not",
    "shouldnt": "should not",
    "shouldn't": "should not",
    "isnt": "is not",
    "isn't": "is not",
    "arent": "are not",
    "aren't": "are not",
    "wasnt": "was not",
    "wasn't": "was not",
    "werent": "were not",
    "weren't": "were not",
    "havent": "have not",
    "haven't": "have not",
    "hasnt": "has not",
    "hasn't": "has not",
    "hadnt": "had not",
    "hadn't": "had not",
    "thats": "that is",
    "that's": "that is",
    "whats": "what is",
    "what's": "what is",
    "its": "it is",
    "it's": "it is",
    "hes": "he is",
    "he's": "he is",
    "shes": "she is",
    "she's": "she is",
}

# Curated stopword set that intentionally retains negation and intensity words
STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "then",
        "else",
        "when",
        "while",
        "of",
        "at",
        "by",
        "for",
        "with",
        "about",
        "against",
        "between",
        "into",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "to",
        "from",
        "up",
        "down",
        "in",
        "out",
        "on",
        "off",
        "over",
        "under",
        "again",
        "further",
        "once",
        "here",
        "there",
        "all",
        "any",
        "both",
        "each",
        "few",
        "more",
        "most",
        "other",
        "some",
        "such",
        "only",
        "own",
        "same",
        "so",
        "than",
        "too",
        "s",
        "t",
        "can",
        "will",
        "just",
        "should",
        "now",
        "i",
        "me",
        "my",
        "myself",
        "we",
        "our",
        "ours",
        "ourselves",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
        "he",
        "him",
        "his",
        "himself",
        "she",
        "her",
        "hers",
        "herself",
        "it",
        "its",
        "itself",
        "they",
        "them",
        "their",
        "theirs",
        "themselves",
        "what",
        "which",
        "who",
        "whom",
        "this",
        "that",
        "these",
        "those",
        "am",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "having",
        "do",
        "does",
        "did",
        "doing",
        "as",
        "until",
        "while",
        "because",
        "m",
        "re",
        "ve",
        "d",
        "ll",
    }
)

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_HTML_PATTERN = re.compile(r"<[^>]+>|@\w+|#")
_NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]")
_MULTISPACE_PATTERN = re.compile(r"\s+")
_REPEAT_CHAR_PATTERN = re.compile(r"(.)\1{2,}")


def expand_contractions(text: str) -> str:
    """Expand common English contractions while preserving negation cues."""
    tokens = text.split()
    expanded = [CONTRACTIONS.get(token, token) for token in tokens]
    return " ".join(expanded)


def clean_text(text: str, remove_stopwords: bool = True) -> str:
    """Clean and normalize raw text for TF-IDF emotion classification.

    Steps:
        1. Lowercase and strip URLs, HTML tags, and @mentions.
        2. Expand contractions (e.g., 'didnt' -> 'did not').
        3. Remove non-alphabetic punctuation/numbers and normalize elongated chars.
        4. Filter neutral stopwords while preserving negation tokens ('not', 'no', 'never').
    """
    if not isinstance(text, str):
        return ""

    cleaned = text.lower().strip()
    cleaned = _URL_PATTERN.sub(" ", cleaned)
    cleaned = _MENTION_HTML_PATTERN.sub(" ", cleaned)
    cleaned = expand_contractions(cleaned)
    cleaned = _NON_ALPHA_PATTERN.sub(" ", cleaned)
    cleaned = _REPEAT_CHAR_PATTERN.sub(r"\1\1", cleaned)
    cleaned = _MULTISPACE_PATTERN.sub(" ", cleaned).strip()

    if not remove_stopwords:
        return cleaned

    tokens = [tok for tok in cleaned.split() if tok not in STOPWORDS and len(tok) > 1]
    if not tokens:
        # Fallback to minimally cleaned tokens if input contained only stopwords
        tokens = [tok for tok in cleaned.split() if len(tok) > 1]
    return " ".join(tokens)


def preprocess_batch(
    texts: Iterable[str], remove_stopwords: bool = True
) -> list[str]:
    """Preprocess an iterable of raw text samples consistently."""
    return [clean_text(item, remove_stopwords=remove_stopwords) for item in texts]


def load_emotion_dataset(filepath: Path | str) -> pd.DataFrame:
    """Load semicolon-delimited emotion dataset (`text;emotion`) into a DataFrame."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at '{path}'.")

    records: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or ";" not in stripped:
                continue
            text, emotion = stripped.rsplit(";", 1)
            text = text.strip()
            emotion = emotion.strip().lower()
            if text and emotion:
                records.append((text, emotion))

    if not records:
        raise ValueError(f"No valid 'text;emotion' records found in '{path}'.")

    df = pd.DataFrame(records, columns=["text", "emotion"])
    logger.info("Loaded %d samples across %d emotions.", len(df), df["emotion"].nunique())
    return df
