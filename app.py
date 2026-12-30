"""Flask application entry point for EmotionSense AI."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request

from src.predict import EmotionPredictor, get_predictor
from src.utils import (
    ASSETS_DIR,
    EMOTION_METADATA,
    MAX_TEXT_LENGTH,
    MIN_TEXT_LENGTH,
    get_logger,
)

logger = get_logger(__name__)


def load_model_metrics(metrics_path: Path | None = None) -> dict[str, Any]:
    """Load saved evaluation metrics JSON for display on the UI and About page."""
    target = metrics_path or (ASSETS_DIR / "model_metrics.json")
    if not target.exists():
        return {}
    try:
        with target.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception as exc:
        logger.warning("Could not read metrics file '%s': %s", target, exc)
        return {}


def create_app(predictor: EmotionPredictor | None = None) -> Flask:
    """Application factory that initializes Flask and loads the serialized model once."""
    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.getenv("FLASK_SECRET_KEY", "emotionsense-dev-key")
    app.config["JSON_SORT_KEYS"] = False

    # Preload serialized model artifacts once at startup; never retrain during requests
    if predictor is not None:
        app.extensions["predictor"] = predictor
    else:
        try:
            app.extensions["predictor"] = get_predictor()
        except Exception as exc:
            logger.error("Failed to load model artifacts on startup: %s", exc)
            app.extensions["predictor"] = None

    def _get_active_predictor() -> EmotionPredictor:
        active = app.extensions.get("predictor")
        if active is None:
            active = get_predictor()
            app.extensions["predictor"] = active
        return active

    def _extract_input_text() -> str:
        if request.is_json:
            payload = request.get_json(silent=True)
            if not isinstance(payload, dict):
                raise ValueError("Invalid JSON payload. Expected {'text': '...'}.")
            if "text" not in payload:
                raise ValueError("Missing required 'text' field in JSON payload.")
            raw_text = payload.get("text")
            if not isinstance(raw_text, str):
                raise ValueError("Field 'text' must be a string.")
            return raw_text

        if "text" in request.form:
            return request.form.get("text", "")

        raise ValueError("No input text provided. Send JSON {'text': '...'} or form data.")

    @app.route("/", methods=["GET"])
    def home() -> str:
        """Render the EmotionSense AI interactive home page."""
        metrics = load_model_metrics()
        return render_template(
            "index.html",
            emotions=EMOTION_METADATA,
            metrics=metrics,
            min_length=MIN_TEXT_LENGTH,
            max_length=MAX_TEXT_LENGTH,
            active_page="home",
        )

    @app.route("/about", methods=["GET"])
    def about() -> str:
        """Render project architecture, dataset, and model evaluation details."""
        metrics = load_model_metrics()
        return render_template(
            "about.html",
            emotions=EMOTION_METADATA,
            metrics=metrics,
            active_page="about",
        )

    @app.route("/predict", methods=["POST"])
    def predict() -> Any:
        """Handle emotion prediction from web UI (AJAX JSON or HTML form)."""
        wants_json = (
            request.is_json
            or request.headers.get("X-Requested-With") == "XMLHttpRequest"
            or "application/json" in request.headers.get("Accept", "")
        )
        try:
            text = _extract_input_text()
            result = _get_active_predictor().predict(text)
            if wants_json:
                return jsonify({"success": True, "prediction": result}), 200
            return render_template(
                "index.html",
                emotions=EMOTION_METADATA,
                metrics=load_model_metrics(),
                min_length=MIN_TEXT_LENGTH,
                max_length=MAX_TEXT_LENGTH,
                prediction=result,
                input_text=text,
                active_page="home",
            )
        except ValueError as exc:
            if wants_json:
                return jsonify({"success": False, "error": str(exc)}), 400
            return (
                render_template(
                    "index.html",
                    emotions=EMOTION_METADATA,
                    metrics=load_model_metrics(),
                    min_length=MIN_TEXT_LENGTH,
                    max_length=MAX_TEXT_LENGTH,
                    error_message=str(exc),
                    input_text=request.form.get("text", ""),
                    active_page="home",
                ),
                400,
            )
        except FileNotFoundError as exc:
            logger.error("Model artifact missing during prediction: %s", exc)
            message = "Prediction model is not available on the server."
            if wants_json:
                return jsonify({"success": False, "error": message}), 503
            return (
                render_template(
                    "index.html",
                    emotions=EMOTION_METADATA,
                    metrics=load_model_metrics(),
                    min_length=MIN_TEXT_LENGTH,
                    max_length=MAX_TEXT_LENGTH,
                    error_message=message,
                    active_page="home",
                ),
                503,
            )
        except Exception as exc:
            logger.exception("Unexpected error during /predict: %s", exc)
            message = "An unexpected server error occurred while analyzing text."
            if wants_json:
                return jsonify({"success": False, "error": message}), 500
            return (
                render_template(
                    "index.html",
                    emotions=EMOTION_METADATA,
                    metrics=load_model_metrics(),
                    min_length=MIN_TEXT_LENGTH,
                    max_length=MAX_TEXT_LENGTH,
                    error_message=message,
                    active_page="home",
                ),
                500,
            )

    @app.route("/api/predict", methods=["POST"])
    def api_predict() -> tuple[Any, int]:
        """REST API endpoint returning JSON emotion predictions."""
        try:
            text = _extract_input_text()
            result = _get_active_predictor().predict(text)
            return jsonify({"success": True, "data": result}), 200
        except ValueError as exc:
            return jsonify({"success": False, "error": str(exc)}), 400
        except FileNotFoundError as exc:
            logger.error("Model artifact missing during /api/predict: %s", exc)
            return (
                jsonify(
                    {
                        "success": False,
                        "error": "Serialized model artifacts are unavailable.",
                    }
                ),
                503,
            )
        except Exception as exc:
            logger.exception("Unexpected error during /api/predict: %s", exc)
            return (
                jsonify(
                    {
                        "success": False,
                        "error": "Internal server error while processing request.",
                    }
                ),
                500,
            )

    @app.route("/api/health", methods=["GET"])
    def api_health() -> tuple[Any, int]:
        """Health-check endpoint for deployment monitoring."""
        loaded = app.extensions.get("predictor") is not None
        status_code = 200 if loaded else 503
        return (
            jsonify(
                {
                    "status": "healthy" if loaded else "degraded",
                    "model_loaded": loaded,
                }
            ),
            status_code,
        )

    @app.errorhandler(404)
    def handle_not_found(err: Exception) -> tuple[Any, int]:
        if request.path.startswith("/api/"):
            return jsonify({"success": False, "error": "Endpoint not found."}), 404
        return (
            render_template(
                "index.html",
                emotions=EMOTION_METADATA,
                metrics=load_model_metrics(),
                min_length=MIN_TEXT_LENGTH,
                max_length=MAX_TEXT_LENGTH,
                error_message="The requested page was not found (404).",
                active_page="home",
            ),
            404,
        )

    @app.errorhandler(405)
    def handle_method_not_allowed(err: Exception) -> tuple[Any, int]:
        return (
            jsonify(
                {
                    "success": False,
                    "error": f"Method {request.method} is not allowed on {request.path}.",
                }
            ),
            405,
        )

    @app.errorhandler(500)
    def handle_internal_error(err: Exception) -> tuple[Any, int]:
        logger.exception("Unhandled server error: %s", err)
        return (
            jsonify({"success": False, "error": "Internal server error."}),
            500,
        )

    return app


app = create_app()

if __name__ == "__main__":
    host = os.getenv("FLASK_HOST", "0.0.0.0")
    port = int(os.getenv("FLASK_PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(host=host, port=port, debug=debug)
