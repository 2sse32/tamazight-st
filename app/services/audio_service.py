"""Validation et chargement des fichiers audio envoyés par l'utilisateur."""
from __future__ import annotations

from werkzeug.datastructures import FileStorage

from src.preprocessing.audio import TARGET_SR, InvalidAudioError, load_audio

ALLOWED_EXTENSIONS = {"wav", "mp3", "ogg", "flac", "webm", "m4a"}
MIN_DURATION_S = 0.3
MAX_DURATION_S = 120.0
SILENCE_DBFS = -60.0


def load_and_validate(file: FileStorage | None):
    """Retourne (signal mono 16 kHz, durée en s) ou lève InvalidAudioError avec un message clair."""
    if file is None or not file.filename:
        raise InvalidAudioError("Aucun fichier audio reçu.")
    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise InvalidAudioError(f"Format « {ext or '?'} » non pris en charge. Formats acceptés : "
                                + ", ".join(sorted(ALLOWED_EXTENSIONS)) + ".")
    data = file.read()
    if not data:
        raise InvalidAudioError("Le fichier est vide.")
    wave = load_audio(data, TARGET_SR, min_s=MIN_DURATION_S, max_s=MAX_DURATION_S, silence_dbfs=SILENCE_DBFS)
    return wave, len(wave) / TARGET_SR
