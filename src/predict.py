"""Inference pipeline for real-time emotion prediction from serialized artifacts."""

from __future__ import annotations

import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import clean_text
from src.utils import (
    ENCODER_PATH,
    MODEL_PATH,
    VECTORIZER_PATH,
    get_confidence_tier,
    get_emotion_info,
    get_logger,
    load_artifact,
    validate_input_text,
)

logger = get_logger(__name__)


class EmotionPredictor:
    """Loads serialized NLP artifacts once and executes fast emotion inference."""

    def __init__(
        self,
        model_path: Path | str = MODEL_PATH,
        vectorizer_path: Path | str = VECTORIZER_PATH,
        encoder_path: Path | str = ENCODER_PATH,
    ) -> None:
        """Load trained classifier, TF-IDF vectorizer, and label encoder."""
        self.model = load_artifact(model_path)
        self.vectorizer = load_artifact(vectorizer_path)
        self.label_encoder = load_artifact(encoder_path)
        self.classes: list[str] = [str(c) for c in self.label_encoder.classes_]
        logger.info(
            "Loaded EmotionPredictor (%s) with classes: %s",
            type(self.model).__name__,
            ", ".join(self.classes),
        )

    def _compute_probabilities(self, features: Any) -> np.ndarray:
        """Return probability vector across all emotion classes."""
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(features)[0]
        if hasattr(self.model, "decision_function"):
            scores = np.asarray(self.model.decision_function(features)[0], dtype=float)
            exp_scores = np.exp(scores - np.max(scores))
            return exp_scores / exp_scores.sum()
        pred_idx = int(self.model.predict(features)[0])
        probs = np.zeros(len(self.classes), dtype=float)
        probs[pred_idx] = 1.0
        return probs

    def predict(self, text: str) -> dict[str, Any]:
        """Validate, preprocess, vectorize, and predict emotion for one input string."""
        start_time = time.perf_counter()

        is_valid, error_message, normalized_text = validate_input_text(text)
        if not is_valid:
            raise ValueError(error_message or "Invalid input text.")

        processed_text = clean_text(normalized_text, remove_stopwords=True)
        if not processed_text:
            raise ValueError(
                "Input text did not contain enough recognizable words for prediction."
            )

        features = self.vectorizer.transform([processed_text])
        raw_probs = self._compute_probabilities(features)

        top_idx = int(np.argmax(raw_probs))
        detected_emotion = str(self.label_encoder.inverse_transform([top_idx])[0])
        confidence_pct = round(float(raw_probs[top_idx]) * 100.0, 2)

        emotion_meta = get_emotion_info(detected_emotion)
        confidence_tier = get_confidence_tier(confidence_pct)

        distribution: list[dict[str, Any]] = []
        for idx, class_name in enumerate(self.classes):
            meta = get_emotion_info(class_name)
            prob_pct = round(float(raw_probs[idx]) * 100.0, 2)
            distribution.append(
                {
                    "emotion": class_name,
                    "label": meta["label"],
                    "emoji": meta["emoji"],
                    "color": meta["color"],
                    "probability": prob_pct,
                }
            )
        distribution.sort(key=lambda item: item["probability"], reverse=True)

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

        return {
            "emotion": detected_emotion,
            "label": emotion_meta["label"],
            "emoji": emotion_meta["emoji"],
            "color": emotion_meta["color"],
            "description": emotion_meta["description"],
            "confidence": confidence_pct,
            "confidence_level": confidence_tier["level"],
            "confidence_label": confidence_tier["label"],
            "confidence_color": confidence_tier["color"],
            "probability": round(float(raw_probs[top_idx]), 4),
            "probabilities": distribution,
            "processed_text": processed_text,
            "char_count": len(normalized_text),
            "word_count": len(normalized_text.split()),
            "inference_time_ms": elapsed_ms,
        }


@lru_cache(maxsize=1)
def get_predictor() -> EmotionPredictor:
    """Return a cached singleton EmotionPredictor instance."""
    return EmotionPredictor()


def predict_emotion(text: str) -> dict[str, Any]:
    """Convenience wrapper that delegates inference to the cached predictor."""
    return get_predictor().predict(text)
