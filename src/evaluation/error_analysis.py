"""Analyse des erreurs : confusions de caractères, exemples, échantillon pour annotation manuelle."""
from __future__ import annotations

from collections import Counter

import pandas as pd

from src.preprocessing.arabic_normalizer import normalize


def char_confusions(refs, hyps, level: int = 1, top: int = 15) -> pd.DataFrame:
    """Paires (référence -> hypothèse) les plus fréquentes parmi les substitutions de caractères."""
    import jiwer
    pairs = Counter()
    for r, h in zip(refs, hyps):
        r, h = normalize(r, level), normalize(h, level)
        if not r:
            continue
        out = jiwer.process_characters(r, h)
        ref_c, hyp_c = out.references[0], out.hypotheses[0]
        for ch in out.alignments[0]:
            if ch.type == "substitute":
                for i, j in zip(range(ch.ref_start_idx, ch.ref_end_idx), range(ch.hyp_start_idx, ch.hyp_end_idx)):
                    a, b = ref_c[i], hyp_c[j]
                    if a != " " and b != " ":
                        pairs[(a, b)] += 1
    return pd.DataFrame([{"ref": a, "hyp": b, "count": n} for (a, b), n in pairs.most_common(top)])


def annotation_sample(pred: pd.DataFrame, n: int = 100, seed: int = 42) -> pd.DataFrame:
    """Échantillon de phrases à annoter manuellement selon la typologie du rapport (section 6.4.2)."""
    s = pred.sample(n=min(n, len(pred)), random_state=seed).copy()
    for col in ("erreur_phonetique", "erreur_segmentation", "erreur_orthographique", "erreur_dialectale",
                "alternance_codique", "hallucination", "commentaire"):
        s[col] = ""
    return s


TYPOLOGY = {"erreur_phonetique": "Phonétique", "erreur_segmentation": "Segmentation",
            "erreur_orthographique": "Orthographique", "erreur_dialectale": "Dialectale",
            "alternance_codique": "Alternance codique", "hallucination": "Hallucination"}


def typology_table(annot: pd.DataFrame) -> str:
    """Tableau LaTeX à partir du fichier d'annotation rempli (1 = présent)."""
    rows = [r"\begin{tabular}{@{}lrr@{}}", r"\toprule", r"Type d'erreur & Phrases concernées & \% \\ \midrule"]
    n = len(annot)
    for col, lab in TYPOLOGY.items():
        k = int(pd.to_numeric(annot[col], errors="coerce").fillna(0).astype(bool).sum()) if col in annot else 0
        rows.append(f"{lab} & {k} & {100 * k / n:.1f}".replace(".", ",") + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)
