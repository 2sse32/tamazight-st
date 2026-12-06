"""Tests : chargement audio, prétraitement, vocabulaire CTC."""
import io

import numpy as np
import pytest
import soundfile as sf

from src.preprocessing.audio import InvalidAudioError, chunk, load_audio, resample, to_mono
from src.preprocessing.vocab import PAD, UNK, WORD_DELIM, build_char_vocab, oov_rate, save_vocab


def wav_bytes(x, sr):
    b = io.BytesIO(); sf.write(b, x, sr, format="WAV"); return b.getvalue()


def tone(sr, s=1.0, ch=1):
    t = np.arange(int(sr * s)) / sr
    x = 0.3 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    return np.stack([x] * ch, 1) if ch > 1 else x


def test_stereo_44k_to_mono_16k():
    y = load_audio(wav_bytes(tone(44100, 1.0, ch=2), 44100))
    assert y.ndim == 1 and abs(len(y) - 16000) <= 2 and y.dtype == np.float32


def test_resample_identity():
    x = np.ones(100, np.float32)
    assert resample(x, 16000) is x or np.array_equal(resample(x, 16000), x)


def test_to_mono_average():
    assert np.allclose(to_mono(np.array([[1.0, 3.0]])), [2.0])


@pytest.mark.parametrize("data,msg", [(b"", "vide"), (b"not audio", "illisible")])
def test_invalid(data, msg):
    with pytest.raises(InvalidAudioError):
        load_audio(data or wav_bytes(np.zeros(0, np.float32), 16000))


def test_silence_and_duration_checks():
    with pytest.raises(InvalidAudioError, match="silencieux"):
        load_audio(wav_bytes(np.zeros(16000, np.float32), 16000), silence_dbfs=-60)
    with pytest.raises(InvalidAudioError, match="court"):
        load_audio(wav_bytes(tone(16000, 0.1), 16000), min_s=0.3)


def test_chunk():
    parts = chunk(np.zeros(16000 * 65, np.float32), 16000, 30)
    assert [len(p) for p in parts] == [480000, 480000, 80000]


def test_vocab(tmp_path):
    v = build_char_vocab(["اب ت", "ڭ"])
    assert v[PAD] == 0 and v[UNK] == 1 and v[WORD_DELIM] == 2 and " " not in v and "ڭ" in v
    assert oov_rate(v, ["اب"]) == 0 and oov_rate(v, ["ز"]) == 1
    p = save_vocab(v, tmp_path / "v.json", target_lang="shi_ar")
    assert '"shi_ar"' in p.read_text(encoding="utf-8")
