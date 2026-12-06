"""File d'expériences GPU (reprise automatique : une expérience déjà terminée est sautée).
    python run_all.py   (Colab, racine du projet ; journal : logs/run_all.log)"""
import json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
# ("whisper_small", "noaug") retiré le 2026-12-06 par décision de l'utilisateur (manque de temps) : voir JOURNAL.md
JOBS = [("whisper_small", "p1"), ("mms", "p1"), ("whisper_small", "aug"), ("mms", "aug")]


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    for p in (ROOT / "logs" / "run_all.log", Path("/content/run_all_local.log")):
        try:  # le montage Drive peut se déconnecter : ne jamais interrompre la file pour un journal
            with open(p, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass


def main():
    (ROOT / "logs").mkdir(exist_ok=True)
    failures = []
    for key, exp in JOBS:
        out = ROOT / "results" / "metrics" / f"{key}_{exp}.json"
        if out.exists() and json.loads(out.read_text(encoding="utf-8")).get("status") == "terminé":
            log(f"SAUTÉ {key}/{exp} (déjà terminé)"); continue
        for attempt in (1, 2):
            log(f"DÉBUT {key}/{exp} (essai {attempt})")
            # un processus par expérience : la mémoire GPU est entièrement libérée entre deux expériences
            code = f"from src.training.run import run_experiment; run_experiment({key!r}, {exp!r})"
            env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
            rc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env).returncode
            if rc == 0:
                log(f"FIN {key}/{exp}"); break
            log(f"ÉCHEC {key}/{exp} (code {rc}, voir logs/run_all.out)")
        else:
            failures.append(f"{key}/{exp}")
    log(f"TOUT_TERMINE échecs : {failures or 'aucun'}")


if __name__ == "__main__":
    main()
