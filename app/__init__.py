"""Application Flask « Tamazight ASR — Intelligent Speech Recognition » (application factory)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def create_app(smoke: bool | None = None, device: str | None = None, registry=None) -> Flask:
    from app.routes.api import api_bp
    from app.routes.pages import pages_bp
    from app.services.model_registry import ModelRegistry

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 Mo
    smoke = (os.environ.get("TAMAZIGHT_SMOKE", "0") == "1") if smoke is None else smoke
    app.config["REGISTRY"] = registry or ModelRegistry(smoke=smoke, device=device or os.environ.get("ASR_DEVICE", "auto"))
    app.register_blueprint(pages_bp)
    app.register_blueprint(api_bp)

    @app.errorhandler(413)
    def too_large(_e):
        msg = "Fichier trop volumineux (20 Mo maximum)."
        if request.path.startswith("/api/"):
            return jsonify(error=msg), 413
        return render_template("error.html", message=msg), 413

    @app.errorhandler(404)
    def not_found(_e):
        if request.path.startswith("/api/"):
            return jsonify(error="Ressource introuvable."), 404
        return render_template("error.html", message="Page introuvable."), 404

    @app.errorhandler(500)
    def server_error(_e):
        if request.path.startswith("/api/"):
            return jsonify(error="Erreur interne pendant la transcription."), 500
        return render_template("error.html", message="Erreur interne."), 500

    return app
