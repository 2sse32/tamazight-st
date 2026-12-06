"""Chargement et prétraitement audio : mono, 16 kHz, normalisation, détection de silence."""
from __future__ import annotations

import io
from math import gcd
from pathlib import Path

import numpy as np

TARGET_SR = 16_000


class InvalidAudioError(ValueError):
    """Audio inutilisable (vide, illisible, silencieux, trop court ou trop long)."""


def read_audio(source, dtype="float32") -> tuple[np.ndarray, int]:
    """Lit un fichier (chemin, octets ou objet fichier) -> (signal [n, c], sr).
    WAV/FLAC/OGG via soundfile ; autres formats (mp3, webm...) via librosa/audioread si disponible."""
    import soundfile as sf

    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    try:
        x, sr = sf.read(source, dtype=dtype, always_2d=True)
        return x, int(sr)
    except Exception as e_sf:  # format non pris en charge par libsndfile
        try:
            import librosa
            if hasattr(source, "seek"):
                source.seek(0)
            y, sr = librosa.load(source, sr=None, mono=False)
            y = np.atleast_2d(y).T.astype(dtype)
            return y, int(sr)
        except Exception as e_lr:
            raise InvalidAudioError("Fichier audio illisible ou format non pris en charge. "
                                    "Essayez un fichier WAV, MP3, OGG ou FLAC valide.") from e_lr


def to_mono(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=1) if x.ndim == 2 else x


def resample(x: np.ndarray, sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    """Rééchantillonnage polyphasé (scipy), déterministe."""
    if sr == target_sr:
        return x.astype(np.float32, copy=False)
    from scipy.signal import resample_poly
    g = gcd(int(sr), int(target_sr))
    return resample_poly(x, target_sr // g, sr // g).astype(np.float32)


def peak_normalize(x: np.ndarray, peak: float = 0.95) -> np.ndarray:
    m = float(np.max(np.abs(x))) if x.size else 0.0
    return (x * (peak / m)).astype(np.float32) if m > 0 else x


def rms_dbfs(x: np.ndarray) -> float:
    return float(20 * np.log10(max(float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0, 1e-10)))


def trim_silence(x: np.ndarray, top_db: float = 40.0) -> np.ndarray:
    import librosa
    y, _ = librosa.effects.trim(x, top_db=top_db)
    return y


def load_audio(source, target_sr: int = TARGET_SR, *, normalize: bool = False, trim: bool = False,
               min_s: float | None = None, max_s: float | None = None,
               silence_dbfs: float | None = None) -> np.ndarray:
    """Pipeline standard : lecture -> mono -> 16 kHz -> (option) rognage / normalisation -> contrôles."""
    if isinstance(source, (str, Path)) and not Path(source).exists():
        raise InvalidAudioError(f"Fichier introuvable : {source}")
    x, sr = read_audio(source)
    if x.size == 0:
        raise InvalidAudioError("Fichier audio vide")
    y = resample(to_mono(x), sr, target_sr)
    if trim:
        y = trim_silence(y)
    dur = len(y) / target_sr
    if min_s is not None and dur < min_s:
        raise InvalidAudioError(f"Audio trop court ({dur:.2f} s < {min_s} s)")
    if max_s is not None and dur > max_s:
        raise InvalidAudioError(f"Audio trop long ({dur:.1f} s > {max_s} s)")
    if silence_dbfs is not None and rms_dbfs(y) < silence_dbfs:
        raise InvalidAudioError("Audio silencieux ou quasi silencieux")
    return peak_normalize(y) if normalize else y


def chunk(x: np.ndarray, sr: int = TARGET_SR, max_s: float = 30.0) -> list[np.ndarray]:
    """Découpe un long signal en fenêtres de `max_s` secondes (pour l'inférence)."""
    n = int(max_s * sr)
    return [x[i:i + n] for i in range(0, max(len(x), 1), n)] or [x]
