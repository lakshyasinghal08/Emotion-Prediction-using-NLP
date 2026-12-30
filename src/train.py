"""Model training, benchmarking, and artifact serialization for EmotionSense AI."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

# Ensure project root is importable when running `python src/train.py` directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import load_emotion_dataset, preprocess_batch
from src.utils import (
    ASSETS_DIR,
    DEFAULT_DATA_PATH,
    ENCODER_PATH,
    MODEL_PATH,
    VECTORIZER_PATH,
    get_logger,
    save_artifact,
)

logger = get_logger(__name__)


def build_candidate_models(random_state: int = 42) -> dict[str, Any]:
    """Instantiate candidate NLP classifiers that support probability output."""
    return {
        "LogisticRegression": LogisticRegression(
            C=3.0,
            max_iter=1000,
            solver="lbfgs",
            random_state=random_state,
        ),
        "CalibratedLinearSVC": CalibratedClassifierCV(
            estimator=LinearSVC(C=1.0, random_state=random_state),
            cv=3,
            method="sigmoid",
        ),
        "MultinomialNB": MultinomialNB(alpha=0.5),
        "ComplementNB": ComplementNB(alpha=0.5),
    }


def train_and_evaluate(
    data_path: Path | str = DEFAULT_DATA_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run the full training pipeline, benchmark models, and save best artifacts."""
    start_time = time.perf_counter()
    logger.info("Starting EmotionSense AI training pipeline...")

    df = load_emotion_dataset(data_path)
    raw_texts = df["text"].tolist()
    labels = df["emotion"].tolist()

    logger.info("Preprocessing %d text samples...", len(raw_texts))
    cleaned_texts = preprocess_batch(raw_texts, remove_stopwords=True)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(labels)

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        cleaned_texts,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    logger.info(
        "Vectorizing text with TF-IDF (train=%d, test=%d)...",
        len(X_train_text),
        len(X_test_text),
    )
    vectorizer = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        max_df=0.95,
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    candidates = build_candidate_models(random_state=random_state)
    benchmarks: list[dict[str, Any]] = []
    trained_models: dict[str, Any] = {}

    for name, model in candidates.items():
        fit_start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_time = round(time.perf_counter() - fit_start, 3)

        y_pred = model.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        f1_weighted = float(f1_score(y_test, y_pred, average="weighted"))
        f1_macro = float(f1_score(y_test, y_pred, average="macro"))
        precision_w = float(precision_score(y_test, y_pred, average="weighted"))
        recall_w = float(recall_score(y_test, y_pred, average="weighted"))

        metrics_row = {
            "model": name,
            "accuracy": round(acc * 100, 2),
            "precision_weighted": round(precision_w * 100, 2),
            "recall_weighted": round(recall_w * 100, 2),
            "f1_weighted": round(f1_weighted * 100, 2),
            "f1_macro": round(f1_macro * 100, 2),
            "train_time_sec": fit_time,
        }
        benchmarks.append(metrics_row)
        trained_models[name] = model
        logger.info(
            "%-20s | Accuracy: %6.2f%% | Weighted F1: %6.2f%% | Macro F1: %6.2f%% | Time: %.2fs",
            name,
            metrics_row["accuracy"],
            metrics_row["f1_weighted"],
            metrics_row["f1_macro"],
            fit_time,
        )

    benchmarks.sort(key=lambda row: (row["f1_weighted"], row["accuracy"]), reverse=True)
    best_name = benchmarks[0]["model"]
    best_model = trained_models[best_name]
    best_pred = best_model.predict(X_test)

    class_names = list(label_encoder.classes_)
    cls_report = classification_report(
        y_test, best_pred, target_names=class_names, output_dict=True
    )
    cm = confusion_matrix(y_test, best_pred).tolist()

    # Save required model artifacts inside model/
    save_artifact(best_model, MODEL_PATH)
    save_artifact(vectorizer, VECTORIZER_PATH)
    save_artifact(label_encoder, ENCODER_PATH)
    logger.info("Saved model artifacts to '%s'.", MODEL_PATH.parent)

    class_counts = df["emotion"].value_counts().to_dict()
    total_time = round(time.perf_counter() - start_time, 2)

    summary: dict[str, Any] = {
        "best_model": best_name,
        "dataset": {
            "total_samples": int(len(df)),
            "train_samples": int(len(X_train_text)),
            "test_samples": int(len(X_test_text)),
            "num_classes": int(len(class_names)),
            "classes": class_names,
            "class_distribution": {k: int(v) for k, v in class_counts.items()},
            "vocabulary_size": int(len(vectorizer.vocabulary_)),
        },
        "benchmarks": benchmarks,
        "classification_report": cls_report,
        "confusion_matrix": cm,
        "total_training_time_sec": total_time,
    }

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_file = ASSETS_DIR / "model_metrics.json"
    with metrics_file.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    logger.info("Saved evaluation metrics to '%s'.", metrics_file)

    return summary


if __name__ == "__main__":
    result = train_and_evaluate()
    print(
        f"\nTraining complete! Best model: {result['best_model']} "
        f"(Accuracy: {result['benchmarks'][0]['accuracy']}%, "
        f"Weighted F1: {result['benchmarks'][0]['f1_weighted']}%)"
    )
