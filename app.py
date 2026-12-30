"""Serve estimates of same-day PM2.5 from weather summaries."""

import math
import os
from pathlib import Path

import requests
from flask import Flask, jsonify, render_template, request
from xgboost.core import XGBoostError

from pm25 import DEFAULT_PATH, FEATURES, load_model, payload_frame


def create_app(model_path: Path | None = None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
    model_path = model_path or Path(os.environ.get("MODEL_PATH", DEFAULT_PATH))
    try:
        model = load_model(model_path)
    except (OSError, ValueError, XGBoostError):
        app.logger.warning(
            "PM2.5 model unavailable. Check MODEL_PATH and training output."
        )
        model = None

    @app.get("/")
    def index():
        return "Hello World"

    @app.get("/ready")
    def ready():
        return jsonify(ready=model is not None), 200 if model is not None else 503

    @app.get("/aqi-frontend")
    def frontend():
        return render_template("index.html", features=FEATURES, ready=model is not None)

    @app.post("/predict")
    @app.post("/v1/predict")
    def predict():
        try:
            frame = payload_frame(request.get_json(silent=True))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        if model is None:
            return jsonify(error="PM2.5 model unavailable"), 503
        try:
            value = float(model.predict(frame)[0])
            if not math.isfinite(value):
                raise ValueError("Nonfinite prediction")
        except (ValueError, XGBoostError):
            app.logger.error("Model prediction failed")
            return jsonify(error="Prediction failed"), 500
        value = max(0.0, value)
        if request.path == "/predict":
            return jsonify(str(value))
        return jsonify(pm2_5=value)

    @app.get("/city")
    def city_weather():
        city = request.args.get("city", "").strip()
        if not 1 <= len(city) <= 100:
            return jsonify(error="Specify a city name of up to 100 characters"), 400
        key = os.environ.get("API_KEY")
        if not key:
            return jsonify(error="Weather service unavailable"), 503
        try:
            response = requests.get(
                "https://api.openweathermap.org/data/2.5/weather",
                params={"q": city, "APPID": key, "units": "metric"},
                timeout=(3, 8),
                allow_redirects=False,
            )
            if response.status_code == 404:
                return jsonify(error="City not found"), 404
            if response.status_code != 200:
                raise ValueError
            data = response.json()
            if not isinstance(data, dict):
                return jsonify(error="Invalid weather response"), 502
        except requests.Timeout:
            return jsonify(error="Weather service timeout"), 504
        except (requests.RequestException, ValueError):
            # Upstream errors can contain the full request URL and API key.
            return jsonify(error="Weather service failed"), 502
        return jsonify(data)

    return app


app = create_app()
