"""Vocabulaire de caractères pour les modèles CTC (XLS-R, MMS)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

PAD, UNK, WORD_DELIM = "[PAD]", "[UNK]", "|"


def build_char_vocab(texts, min_count: int = 1) -> dict[str, int]:
    """Construit le vocabulaire à partir des transcriptions D'ENTRAÎNEMENT uniquement.
    L'espace est remplacé par le délimiteur « | » ; [PAD] (id 0) sert de « blank » CTC."""
    c = Counter(ch for t in texts for ch in t)
    c.pop(" ", None)
    chars = sorted(ch for ch, n in c.items() if n >= min_count)
    vocab = {PAD: 0, UNK: 1, WORD_DELIM: 2}
    for ch in chars:
        if ch not in vocab:
            vocab[ch] = len(vocab)
    return vocab


def save_vocab(vocab: dict, path: Path, target_lang: str | None = None) -> Path:
    """Sauvegarde vocab.json ; avec `target_lang` (MMS), format imbriqué {lang: vocab}."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = {target_lang: vocab} if target_lang else vocab
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def oov_rate(vocab: dict, texts) -> float:
    """Proportion de caractères (hors espace) absents du vocabulaire."""
    chars = [ch for t in texts for ch in t if ch != " "]
    return sum(ch not in vocab for ch in chars) / len(chars) if chars else 0.0
