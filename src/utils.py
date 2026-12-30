"""Utility helpers, configuration paths, validation, and emotion metadata."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

import joblib

# Base project directories resolved dynamically from package location
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
MODEL_DIR: Path = BASE_DIR / "model"
DOCS_DIR: Path = BASE_DIR / "docs"
ASSETS_DIR: Path = BASE_DIR / "assets"

DEFAULT_DATA_PATH: Path = Path(
    os.getenv("EMOTIONSENSE_DATA_PATH", str(DATA_DIR / "train.txt"))
)
MODEL_PATH: Path = Path(
    os.getenv("EMOTIONSENSE_MODEL_PATH", str(MODEL_DIR / "emotion_model.pkl"))
)
VECTORIZER_PATH: Path = Path(
    os.getenv(
        "EMOTIONSENSE_VECTORIZER_PATH", str(MODEL_DIR / "tfidf_vectorizer.pkl")
    )
)
ENCODER_PATH: Path = Path(
    os.getenv("EMOTIONSENSE_ENCODER_PATH", str(MODEL_DIR / "label_encoder.pkl"))
)

MIN_TEXT_LENGTH: int = int(os.getenv("EMOTIONSENSE_MIN_TEXT_LENGTH", "3"))
MAX_TEXT_LENGTH: int = int(os.getenv("EMOTIONSENSE_MAX_TEXT_LENGTH", "5000"))

EMOTION_METADATA: dict[str, dict[str, str]] = {
    "joy": {
        "label": "Joy",
        "emoji": "😊",
        "color": "#F59E0B",
        "accent": "#FDE68A",
        "description": "Happiness, excitement, gratitude, and positive energy.",
    },
    "sadness": {
        "label": "Sadness",
        "emoji": "😢",
        "color": "#3B82F6",
        "accent": "#BFDBFE",
        "description": "Sorrow, disappointment, loneliness, or emotional pain.",
    },
    "anger": {
        "label": "Anger",
        "emoji": "😠",
        "color": "#EF4444",
        "accent": "#FECACA",
        "description": "Frustration, irritation, outrage, or resentment.",
    },
    "fear": {
        "label": "Fear",
        "emoji": "😨",
        "color": "#8B5CF6",
        "accent": "#DDD6FE",
        "description": "Anxiety, worry, nervousness, or apprehension.",
    },
    "love": {
        "label": "Love",
        "emoji": "❤️",
        "color": "#EC4899",
        "accent": "#FBCFE8",
        "description": "Affection, warmth, care, tenderness, and admiration.",
    },
    "surprise": {
        "label": "Surprise",
        "emoji": "😲",
        "color": "#10B981",
        "accent": "#A7F3D0",
        "description": "Astonishment, amazement, shock, or unexpected wonder.",
    },
}


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Create or retrieve a formatted logger for EmotionSense AI modules."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def validate_input_text(
    text: Any,
    min_length: int = MIN_TEXT_LENGTH,
    max_length: int = MAX_TEXT_LENGTH,
) -> tuple[bool, str | None, str]:
    """Validate user input text before running emotion inference.

    Returns:
        A tuple of (is_valid, error_message, normalized_text).
    """
    if text is None or not isinstance(text, str):
        return False, "Input text must be a valid string.", ""

    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return False, "Please enter some text before predicting an emotion.", ""

    if len(normalized) < min_length:
        return (
            False,
            f"Text is too short. Please enter at least {min_length} characters.",
            normalized,
        )

    if len(normalized) > max_length:
        return (
            False,
            f"Text exceeds the maximum limit of {max_length} characters.",
            normalized,
        )

    alpha_chars = re.findall(r"[a-zA-Z]", normalized)
    if len(alpha_chars) < 2:
        return (
            False,
            "Please enter meaningful words rather than only symbols or numbers.",
            normalized,
        )

    return True, None, normalized


def get_emotion_info(emotion: str) -> dict[str, str]:
    """Return display metadata (label, emoji, color, description) for an emotion."""
    key = str(emotion).strip().lower()
    return EMOTION_METADATA.get(
        key,
        {
            "label": key.title() or "Unknown",
            "emoji": "🎭",
            "color": "#6366F1",
            "accent": "#C7D2FE",
            "description": "Detected emotional expression.",
        },
    )


def get_confidence_tier(confidence_pct: float) -> dict[str, str]:
    """Classify confidence percentage into visual tier and color token."""
    if confidence_pct >= 75.0:
        return {"level": "high", "label": "High Confidence", "color": "#10B981"}
    if confidence_pct >= 50.0:
        return {
            "level": "moderate",
            "label": "Moderate Confidence",
            "color": "#F59E0B",
        }
    return {"level": "low", "label": "Low Confidence", "color": "#EF4444"}


def save_artifact(obj: Any, path: Path | str) -> Path:
    """Serialize a Python/scikit-learn artifact safely to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, target, compress=3)
    return target


def load_artifact(path: Path | str) -> Any:
    """Load a serialized artifact from disk with explicit validation."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(
            f"Model artifact not found at '{target}'. Run 'python -m src.train' first."
        )
    if target.stat().st_size == 0:
        raise ValueError(
            f"Model artifact at '{target}' is empty. Run 'python -m src.train' to generate it."
        )
    return joblib.load(target)
