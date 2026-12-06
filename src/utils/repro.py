"""Reproductibilité, mesure du temps et des ressources."""
from __future__ import annotations

import importlib.metadata as im
import os
import platform
import random
import time
from contextlib import contextmanager

import numpy as np


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass


def pick_device(prefer: str = "auto") -> str:
    import torch
    if prefer == "cpu":
        return "cpu"
    if prefer in ("auto", "cuda") and torch.cuda.is_available():
        return "cuda"
    if prefer == "cuda":
        raise RuntimeError("CUDA demandé mais indisponible")
    return "cpu"


def environment_report() -> dict:
    def v(p):
        try:
            return im.version(p)
        except im.PackageNotFoundError:
            return "non installé"
    return {"python": platform.python_version(),
            **{p: v(p) for p in ("torch", "transformers", "accelerate", "datasets", "jiwer",
                                 "librosa", "soundfile", "numpy", "pandas", "flask")}}


def hardware_report() -> dict:
    out = {"cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count()}
    try:
        import psutil
        out["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        try:
            out["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
        except (ValueError, OSError, AttributeError):
            pass
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            out.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 1e9, 1))
        else:
            out["gpu"] = "aucun"
    except ImportError:  # pragma: no cover
        pass
    return out


class GpuPeak:
    """Mesure le pic de mémoire GPU (Go) d'un bloc de code ; None sur CPU."""

    def __enter__(self):
        import torch
        self.cuda = torch.cuda.is_available()
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()
        self.peak_gb = None
        return self

    def __exit__(self, *exc):
        if self.cuda:
            import torch
            self.peak_gb = torch.cuda.max_memory_allocated() / 1e9
        return False


@contextmanager
def timer():
    t = {"start": time.perf_counter(), "elapsed": None}
    try:
        yield t
    finally:
        t["elapsed"] = time.perf_counter() - t["start"]


def count_parameters(model) -> tuple[float, float]:
    """(total, entraînables) en millions."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total / 1e6, trainable / 1e6


def dir_size_mb(path) -> float:
    from pathlib import Path
    p = Path(path)
    if not p.exists():
        return 0.0
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6
