"""Configuration centrale et chemins du projet.

Le mode « smoke » (variable d'environnement TAMAZIGHT_SMOKE=1 ou argument smoke=True)
utilise des données synthétiques et de minuscules modèles aléatoires afin de vérifier
le code sans réseau ni GPU. Ses sorties vont dans des dossiers *_smoke/ distincts et
n'ont AUCUNE valeur scientifique.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_KEYS = ("whisper_small", "mms")
MODEL_LABELS = {"whisper_small": "Whisper Small", "mms": "MMS-1B (adapt.)"}
# Expériences : p1 = modèle du projet 1 sans réentraînement ; aug = affinage Tutlait + augmentation ;
# noaug = affinage Tutlait sans augmentation (ablation)
EXPERIMENTS = ("p1", "aug", "noaug")
EXPERIMENT_LABELS = {"p1": "Projet 1 (sans réaffinage)", "aug": "Réaffiné + augmentation",
                     "noaug": "Réaffiné sans augmentation"}


def is_smoke(smoke: bool | None = None) -> bool:
    if smoke is not None:
        return smoke
    return os.environ.get("TAMAZIGHT_SMOKE", "0") == "1"


def load_config(path: str | Path | None = None) -> dict:
    p = Path(path) if path else PROJECT_ROOT / "config.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Paths:
    root: Path
    results: Path
    metrics: Path
    figures: Path
    tables: Path
    predictions: Path
    processed: Path
    raw: Path
    models: Path
    splits: Path

    def ensure(self) -> "Paths":
        for p in (self.results, self.metrics, self.figures, self.tables, self.predictions,
                  self.processed, self.raw, self.models, self.splits):
            p.mkdir(parents=True, exist_ok=True)
        return self


def get_paths(smoke: bool | None = None, root: Path | None = None) -> Paths:
    root = root or PROJECT_ROOT
    sfx = "_smoke" if is_smoke(smoke) else ""
    results = root / f"results{sfx}"
    processed = root / "data" / f"processed{sfx}"
    return Paths(root=root, results=results, metrics=results / "metrics", figures=results / "figures",
                 tables=results / "tables", predictions=results / "predictions", processed=processed,
                 raw=root / "data" / "raw", models=root / f"models{sfx}", splits=processed / "splits")
