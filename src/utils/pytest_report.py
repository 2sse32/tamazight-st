"""Convertit un rapport JUnit de pytest en tableau LaTeX (results/tables/table_pytest.tex).
Usage : python -m pytest --junitxml=results/tests.xml && python -m src.utils.pytest_report"""
from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from src.utils.config import PROJECT_ROOT

LABELS = {"test_app": "Routes Flask, upload, codes HTTP", "test_audio_vocab": "Chargement audio, prétraitement, vocabulaire",
          "test_eda": "Statistiques audio et contrôle qualité", "test_metrics": "WER/CER, BLEU/chrF, bootstrap, lexique",
          "test_models": "Modèles, collateurs, perte, prédiction", "test_pipeline": "Intégration de bout en bout (smoke)",
          "test_preprocessing_text": "Normalisation arabe, translittération", "test_splits": "Partitions sans fuite"}


def main(xml_path: Path = PROJECT_ROOT / "results/tests.xml", out: Path = PROJECT_ROOT / "results/tables/table_pytest.tex"):
    root = ET.parse(xml_path).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    stats = defaultdict(lambda: [0, 0, 0])  # passés, échecs, ignorés
    for tc in suite.iter("testcase"):
        mod = tc.get("classname", "").split(".")[-1]
        k = 2 if tc.find("skipped") is not None else 1 if (tc.find("failure") is not None or tc.find("error") is not None) else 0
        stats[mod][k] += 1
    rows = [r"\begin{tabular}{@{}llrrr@{}}", r"\toprule", r"Fichier & Périmètre & Réussis & Échecs & Ignorés \\ \midrule"]
    tot = [0, 0, 0]
    for mod in sorted(stats):
        s = stats[mod]; tot = [a + b for a, b in zip(tot, s)]
        rows.append(rf"\texttt{{{mod.replace('_', chr(92) + '_')}}} & {LABELS.get(mod, '')} & {s[0]} & {s[1]} & {s[2]} \\")
    rows += [r"\midrule", rf"\textbf{{Total}} & durée : {float(suite.get('time', 0)):.0f} s & \textbf{{{tot[0]}}} & {tot[1]} & {tot[2]} \\",
             r"\bottomrule", r"\end{tabular}"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(rows), encoding="utf-8")
    print(f"{tot[0]} réussis, {tot[1]} échecs -> {out}")
    return tot


if __name__ == "__main__":
    sys.exit(1 if main()[1] else 0)
