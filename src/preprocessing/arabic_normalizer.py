"""
Normalisation de l'écriture arabe pour le Tachelhit transcrit en alphabet arabe.

Trois niveaux cumulatifs (voir rapport, chapitre 4, tableau « Niveaux de normalisation ») :

    N0 (brut)            : aucune modification.
    N1 (technique)       : NFKC, suppression du tatweel et des caractères de contrôle/format,
                           ponctuation -> espace, espaces uniformisés.
    N2 (orthographique)  : N1 + suppression des diacritiques (harakat, shadda, sukun,
                           alef suscrit), alef hamza -> alef, alef maqsura -> ya,
                           ta marbuta -> ha.

Règle absolue : les lettres complémentaires utilisées pour l'amazighe
(ڭ, ڤ, ژ, ڜ, ڨ, ۋ, ...) ne sont JAMAIS remplacées par une lettre arabe standard.

Les caractères sont désignés par leur point de code (chr(0x....)) pour éviter
toute ambiguïté visuelle dans le code source.
"""
from __future__ import annotations

import re
import unicodedata

# --- Points de code -----------------------------------------------------------
TATWEEL = chr(0x0640)
ALEF = chr(0x0627)
ALEF_VARIANTS = (chr(0x0623), chr(0x0625), chr(0x0622))  # أ إ آ
ALEF_MAQSURA, YA = chr(0x0649), chr(0x064A)               # ى ي
TA_MARBUTA, HA = chr(0x0629), chr(0x0647)                 # ة ه
ARABIC_COMMA, ARABIC_SEMICOLON, ARABIC_QUESTION = chr(0x060C), chr(0x061B), chr(0x061F)

# Diacritiques : fathatan..sukun (064B-0652), alef suscrit (0670)
DIACRITICS_RE = re.compile("[" + chr(0x064B) + "-" + chr(0x0652) + chr(0x0670) + "]")

# Lettres complémentaires à préserver (documentation + tests)
AMAZIGH_EXTRA_LETTERS = {
    chr(0x06AD): "ڭ (gaf marocain, /g/)",
    chr(0x06A4): "ڤ (/v/ ou /g/ selon les usages)",
    chr(0x0698): "ژ (/ʒ/)",
    chr(0x069C): "ڜ",
    chr(0x06A8): "ڨ",
    chr(0x06CB): "ۋ (/w/ ou /v/)",
    chr(0x06AF): "گ (gaf persan, /g/)",
    chr(0x0763): "ݣ (kaf à trois points, /g/ dans l'usage marocain)",
}

_WS_RE = re.compile(r"\s+")


def _strip_controls(text: str) -> str:
    """Supprime les caractères de contrôle (Cc) et de format (Cf : RLM, LRM, ZWJ...)."""
    return "".join(ch for ch in text if unicodedata.category(ch) not in {"Cc", "Cf"} or ch in "\n\t ")


def _punct_to_space(text: str) -> str:
    """Remplace toute ponctuation/symbole Unicode (catégories P* et S*) par une espace."""
    return "".join(" " if unicodedata.category(ch)[0] in {"P", "S"} else ch for ch in text)


def normalize(text: str | None, level: int = 1) -> str:
    """Normalise `text` au niveau demandé (0, 1 ou 2)."""
    if text is None:
        return ""
    if level not in (0, 1, 2):
        raise ValueError(f"Niveau de normalisation invalide : {level}")
    if level == 0:
        return text

    text = unicodedata.normalize("NFKC", text)
    text = text.replace(TATWEEL, "")
    text = _strip_controls(text)
    text = _punct_to_space(text)

    if level >= 2:
        text = DIACRITICS_RE.sub("", text)
        for v in ALEF_VARIANTS:
            text = text.replace(v, ALEF)
        text = text.replace(ALEF_MAQSURA, YA)
        text = text.replace(TA_MARBUTA, HA)

    return _WS_RE.sub(" ", text).strip()


def train_target(text: str | None) -> str:
    """Cible d'entraînement « T » : N1 + suppression des diacritiques.
    Les traductions Tutlait sont vocalisées de façon irrégulière ; les modèles apprennent un texte non vocalisé
    (hamza, ta marbuta et alef maqsura conservés, contrairement à N2)."""
    return _WS_RE.sub(" ", DIACRITICS_RE.sub("", normalize(text, 1))).strip()


def is_arabic_letter(ch: str) -> bool:
    """Vrai pour une lettre des blocs arabes (hors chiffres et diacritiques)."""
    cp = ord(ch)
    in_block = (0x0600 <= cp <= 0x06FF) or (0x0750 <= cp <= 0x077F) or (0x08A0 <= cp <= 0x08FF)
    return in_block and unicodedata.category(ch).startswith("L")


def char_class(ch: str) -> str:
    """Classe un caractère pour l'inventaire (EDA)."""
    if ch.isspace():
        return "espace"
    if ch in AMAZIGH_EXTRA_LETTERS:
        return "lettre amazighe compl."
    if DIACRITICS_RE.fullmatch(ch):
        return "diacritique"
    if ch == TATWEEL:
        return "tatweel"
    if is_arabic_letter(ch):
        return "lettre arabe"
    cat = unicodedata.category(ch)
    if cat.startswith("N"):
        return "chiffre"
    if cat[0] in {"P", "S"}:
        return "ponctuation/symbole"
    if cat in {"Cc", "Cf"}:
        return "contrôle/format"
    if "LATIN" in unicodedata.name(ch, ""):
        return "lettre latine"
    if 0x2D30 <= ord(ch) <= 0x2D7F:
        return "tifinagh"
    return "autre"
