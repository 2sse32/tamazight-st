"""Insère dans README.md le tableau des résultats, lu dans results/metrics/ (aucun chiffre saisi à la main)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAB = {"whisper_small": "Whisper Small", "mms": "MMS-1B"}
EXP = {"p1": "projet 1, tel quel", "aug": "réaffiné + augmentation", "noaug": "réaffiné sans augmentation"}


def main():
    rows = ["| Modèle | Expérience | chrF test Tutlait [IC 95 %] | BLEU | WER N2 | chrF test Drive | RTF CPU |", "|---|---|---|---|---|---|---|"]
    for k in LAB:
        for e in EXP:
            f = ROOT / "results" / "metrics" / f"{k}_{e}.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text(encoding="utf-8")); t, d = r["sets"]["test"], r["sets"]["drive_test"]
            rows.append(f"| {LAB[k]} | {EXP[e]} | **{t['chrf_n2']:.1f}** [{t['chrf_n2_ci95'][0]:.1f} ; {t['chrf_n2_ci95'][1]:.1f}] | "
                        f"{t['bleu_n2']:.1f} | {100 * t['wer_n2']:.1f} % | {d['chrf_n2']:.1f} | {r['rtf_cpu']:.3f} |")
    best = ROOT / "results" / "metrics" / "best_model.json"
    if best.exists():
        b = json.loads(best.read_text(encoding="utf-8"))
        rows += ["", f"**Modèle retenu** (règle fixée avant les expériences : chrF N2 sur le test Tutlait) : **{b['label']}** — {b['rule']}."]
    rd = ROOT / "README.md"; s = rd.read_text(encoding="utf-8")
    a, z = s.index("<!-- RESULTS:START -->") + len("<!-- RESULTS:START -->"), s.index("<!-- RESULTS:END -->")
    rd.write_text(s[:a] + "\n" + "\n".join(rows) + "\n" + s[z:], encoding="utf-8")


if __name__ == "__main__":
    main()
