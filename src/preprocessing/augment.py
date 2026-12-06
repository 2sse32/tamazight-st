"""
Augmentation de données audio, appliquée à la volée pendant l'entraînement (jamais en évaluation).

Chaque exemple est augmenté avec la probabilité `p` ; on tire alors, indépendamment :
  - une perturbation de vitesse (facteur dans [0,9 ; 1,1], par rééchantillonnage : change durée et hauteur,
    comme la « speed perturbation » de Ko et al., 2015) ;
  - un bruit additif blanc ou rose à un SNR tiré dans [10 ; 30] dB ;
  - un gain dans [−6 ; +6] dB ;
  - un décalage temporel circulaire d'au plus 0,3 s.
Comme le collateur décode l'audio à chaque passage, un même clip reçoit une augmentation différente à chaque
époque (et à chaque copie lorsque les clips Drive sont suréchantillonnés).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import gcd

import numpy as np

TARGET_SR = 16_000


def speed_perturb(x: np.ndarray, factor: float) -> np.ndarray:
    """Accélère (factor > 1) ou ralentit (factor < 1) le signal par rééchantillonnage polyphasé."""
    if abs(factor - 1.0) < 1e-3 or len(x) < 16:
        return x
    from scipy.signal import resample_poly
    up, down = 100, int(round(100 * factor))
    g = gcd(up, down)
    return resample_poly(x, up // g, down // g).astype(np.float32)


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Bruit rose (spectre en 1/f) obtenu en filtrant un bruit blanc dans le domaine fréquentiel."""
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    f = np.arange(len(spec), dtype=np.float64)
    f[0] = 1.0
    pink = np.fft.irfft(spec / np.sqrt(f), n)
    return (pink / (np.std(pink) + 1e-12)).astype(np.float32)


def add_noise(x: np.ndarray, snr_db: float, rng: np.random.Generator, color: str = "white") -> np.ndarray:
    p_sig = float(np.mean(np.square(x, dtype=np.float64)))
    if p_sig <= 0:
        return x
    noise = pink_noise(len(x), rng) if color == "pink" else rng.standard_normal(len(x)).astype(np.float32)
    p_noise = p_sig / (10 ** (snr_db / 10))
    return (x + noise * np.sqrt(p_noise)).astype(np.float32)


def apply_gain(x: np.ndarray, gain_db: float) -> np.ndarray:
    y = x * (10 ** (gain_db / 20))
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def time_shift(x: np.ndarray, max_s: float, rng: np.random.Generator, sr: int = TARGET_SR) -> np.ndarray:
    k = int(rng.integers(-int(max_s * sr), int(max_s * sr) + 1)) if max_s > 0 else 0
    return np.roll(x, k) if k else x


@dataclass
class Augmenter:
    p: float = 0.6
    speed: tuple = (0.9, 1.1)
    noise_snr_db: tuple = (10.0, 30.0)
    gain_db: tuple = (-6.0, 6.0)
    time_shift_s: float = 0.3
    seed: int | None = None
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self):
        self._rng = np.random.default_rng(self.seed)

    @classmethod
    def from_config(cls, cfg: dict | None, seed: int | None = None) -> "Augmenter":
        cfg = cfg or {}
        return cls(p=float(cfg.get("p", 0.6)), speed=tuple(cfg.get("speed", (0.9, 1.1))),
                   noise_snr_db=tuple(cfg.get("noise_snr_db", (10, 30))), gain_db=tuple(cfg.get("gain_db", (-6, 6))),
                   time_shift_s=float(cfg.get("time_shift_s", 0.3)), seed=seed)

    def _worker_rng(self) -> np.random.Generator:
        """Chaque processus du DataLoader reçoit sa propre graine (sinon les copies forkées tireraient
        exactement les mêmes augmentations). torch fixe `worker_info.seed` à partir de la graine globale."""
        try:
            import torch.utils.data as tud
            wi = tud.get_worker_info()
        except Exception:
            wi = None
        if wi is not None and getattr(self, "_seeded_for", None) != wi.seed:
            self._rng = np.random.default_rng(wi.seed % (2 ** 32))
            self._seeded_for = wi.seed
        return self._rng

    def __call__(self, x: np.ndarray) -> np.ndarray:
        r = self._worker_rng()
        if r.random() >= self.p:
            return x
        y = speed_perturb(x, float(r.uniform(*self.speed)))
        y = time_shift(y, self.time_shift_s, r)
        y = add_noise(y, float(r.uniform(*self.noise_snr_db)), r, color="pink" if r.random() < 0.5 else "white")
        return apply_gain(y, float(r.uniform(*self.gain_db)))
