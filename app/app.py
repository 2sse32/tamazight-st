"""Point d'entrée : python app/app.py  (variables : ASR_DEVICE=cpu|cuda|auto, TAMAZIGHT_SMOKE=1, PORT)."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import create_app  # noqa: E402

app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
