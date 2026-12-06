"""Registre des modèles de l'application (chargement paresseux, cache, CPU/GPU).

Clé d'un modèle : "<modèle>/<expérience>", par exemple "whisper_small/aug".
  - expérience p1        : modèle du projet 1 (dossier indiqué par config.init) ;
  - expériences aug/noaug : models/<modèle>/<expérience>/final.
L'application ne propose que les modèles réaffinés (APP_EXPERIMENTS) : décision de l'utilisateur du 2026-12-06.
Le modèle par défaut est celui de results/metrics/best_model.json (règle de sélection pré-enregistrée).
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

from src.utils.config import EXPERIMENT_LABELS, EXPERIMENTS, MODEL_KEYS, MODEL_LABELS, get_paths, load_config
from src.utils.repro import pick_device


APP_EXPERIMENTS = ("aug",)  # modèles proposés dans l'application : Whisper Small et MMS réaffinés


class ModelRegistry:
    def __init__(self, smoke: bool = False, device: str = "auto"):
        self.smoke = smoke  # conservé pour l'API (toujours False : pas de mode démo dans ce projet)
        self.P = get_paths()
        self.cfg = load_config()
        self.device = pick_device(device)
        self._cache: dict = {}
        self._lock = threading.Lock()

    # -------------------------------------------------------------- découverte
    def checkpoint(self, key: str) -> Path | None:
        model, exp = key.split("/")
        if exp == "p1":
            d = Path(self.cfg["init"]["project_dir"]) / self.cfg["init"][model]
        else:
            d = self.P.models / model / exp / "final"
        if model == "mms":
            return d if (d / "adapter.shi_ar.safetensors").exists() else None
        return d if (d / "config.json").exists() else None

    def available(self) -> list[str]:
        keys = [f"{m}/{e}" for m in MODEL_KEYS for e in EXPERIMENTS if e in APP_EXPERIMENTS]
        return [k for k in keys if self.checkpoint(k)]

    @property
    def default_model(self) -> str | None:
        best = self.P.metrics / "best_model.json"
        if best.exists():
            b = json.loads(best.read_text(encoding="utf-8"))
            k = f"{b.get('model')}/{b.get('experiment')}"
            if k in self.available():
                return k
        av = self.available()
        return av[0] if av else None

    @staticmethod
    def label(key: str) -> str:
        m, e = key.split("/")
        return f"{MODEL_LABELS[m]} — {EXPERIMENT_LABELS[e]}"

    def describe(self) -> list[dict]:
        default = self.default_model
        return [{"key": k, "label": self.label(k), "default": k == default,
                 "license_note": "CC-BY-NC 4.0 : usage non commercial" if k.startswith("mms") else ""}
                for k in self.available()]

    # -------------------------------------------------------------- chargement
    def get(self, key: str | None):
        key = key or self.default_model
        if key not in self.available():
            raise KeyError(f"Modèle indisponible : {key}")
        with self._lock:
            if key not in self._cache:
                from src.inference.transcriber import Transcriber
                from src.training.run import build_bundle
                model = key.split("/")[0]
                bundle = build_bundle(model, self.cfg["models"][model], self.checkpoint(key))
                self._cache[key] = Transcriber(bundle, self.label(key), device=self.device)
            return self._cache[key]
