"""API JSON : transcription, comparaison, liste des modèles, santé."""
from __future__ import annotations

import time

from flask import Blueprint, current_app, jsonify, request

from app.services.audio_service import load_and_validate
from src.evaluation.metrics import bleu_chrf, wer_cer
from src.preprocessing.audio import InvalidAudioError

api_bp = Blueprint("api", __name__, url_prefix="/api")


def _registry():
    return current_app.config["REGISTRY"]


@api_bp.get("/health")
def health():
    reg = _registry()
    return jsonify(status="ok", device=reg.device, models=reg.available(), demo_mode=reg.smoke)


@api_bp.get("/models")
def models():
    reg = _registry()
    return jsonify(models=reg.describe(), default=reg.default_model, device=reg.device, demo_mode=reg.smoke)


def _run(reg, key, wave):
    tr = reg.get(key)
    t0 = time.perf_counter()
    text = tr.transcribe(wave)
    return tr, text, time.perf_counter() - t0


@api_bp.post("/transcribe")
def transcribe():
    reg = _registry()
    if not reg.available():
        return jsonify(error="Aucun modèle entraîné n'est disponible sur ce serveur."), 503
    key = request.form.get("model") or reg.default_model
    if key not in reg.available():
        return jsonify(error=f"Modèle inconnu ou indisponible : {key}"), 400
    try:
        wave, dur = load_and_validate(request.files.get("audio"))
    except InvalidAudioError as e:
        return jsonify(error=str(e)), 400
    tr, text, elapsed = _run(reg, key, wave)
    return jsonify(text=text, model=key, model_label=tr.name, device=reg.device,
                   inference_time_s=round(elapsed, 3), audio_duration_s=round(dur, 2), demo_mode=reg.smoke)


@api_bp.post("/compare")
def compare():
    reg = _registry()
    if not reg.available():
        return jsonify(error="Aucun modèle entraîné n'est disponible sur ce serveur."), 503
    try:
        wave, dur = load_and_validate(request.files.get("audio"))
    except InvalidAudioError as e:
        return jsonify(error=str(e)), 400
    reference = (request.form.get("reference") or "").strip()
    results = []
    for key in reg.available():
        tr, text, elapsed = _run(reg, key, wave)
        item = dict(model=key, model_label=tr.name, text=text, inference_time_s=round(elapsed, 3))
        if reference:  # métriques UNIQUEMENT si une référence est fournie
            m = wer_cer([reference], [text], level=2)
            # tâche de traduction : chrF (0–100) en plus du WER, après normalisation N2
            item.update(wer=m["wer"], chrf=bleu_chrf([reference], [text], level=2)["chrf"])
        results.append(item)
    return jsonify(results=results, reference_provided=bool(reference), audio_duration_s=round(dur, 2),
                   device=reg.device, demo_mode=reg.smoke)
