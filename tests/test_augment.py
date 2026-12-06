"""Tests : augmentation audio (entraînement uniquement)."""
import numpy as np

from src.preprocessing.augment import Augmenter, add_noise, apply_gain, pink_noise, speed_perturb


def sig(n=16000):
    t = np.arange(n) / 16000
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_speed_changes_length():
    x = sig()
    assert abs(len(speed_perturb(x, 1.1)) - len(x) / 1.1) < 3
    assert abs(len(speed_perturb(x, 0.9)) - len(x) / 0.9) < 3
    assert speed_perturb(x, 1.0) is x


def test_noise_snr():
    x, rng = sig(), np.random.default_rng(0)
    y = add_noise(x, 20.0, rng)
    snr = 10 * np.log10(np.mean(x ** 2) / np.mean((y - x) ** 2))
    assert abs(snr - 20.0) < 0.5


def test_pink_noise_is_normalised_and_low_heavy():
    n = pink_noise(32000, np.random.default_rng(0))
    spec = np.abs(np.fft.rfft(n)) ** 2
    assert abs(n.std() - 1) < 1e-3 and spec[10:200].mean() > spec[-2000:].mean()


def test_gain_clips():
    assert np.max(np.abs(apply_gain(np.ones(10, np.float32), 6))) <= 1.0


def test_augmenter_probability_and_reproducibility():
    x = sig()
    assert Augmenter(p=0.0, seed=1)(x) is x
    a, b = Augmenter(p=1.0, seed=3)(x), Augmenter(p=1.0, seed=3)(x)
    assert np.array_equal(a, b) and a.dtype == np.float32 and not np.array_equal(a[:len(x)], x[:len(a)])


def test_from_config():
    a = Augmenter.from_config({"p": 0.5, "speed": [0.95, 1.05], "noise_snr_db": [15, 25], "gain_db": [-3, 3], "time_shift_s": 0.1})
    assert a.p == 0.5 and a.speed == (0.95, 1.05) and a.time_shift_s == 0.1
