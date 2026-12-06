#!/usr/bin/env python3
"""
export_results.py — convertit les résultats réels (results/) en fichiers LaTeX (reports/latex/generated/).
Le rapport ne contient AUCUN chiffre saisi à la main : toute valeur absente s'affiche « [n.d.] ».

    python reports/latex/scripts/export_results.py      (depuis la racine du projet)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
RES, OUT = ROOT / "results", ROOT / "reports" / "latex" / "generated"
SHORT = {"whisper_small": "ws", "mms": "mms"}
LABEL = {"whisper_small": "Whisper Small", "mms": "MMS-1B"}
EXPL = {"p1": "projet 1 (tel quel)", "aug": "réaffiné + augm.", "noaug": "réaffiné sans augm."}
SETS = {"test": "test", "drive_test": "drive"}
SPECIAL = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\^{}"}


def esc(s) -> str:
    return "".join(SPECIAL.get(c, c) for c in str(s))


def num(v, nd=1):
    if v is None or (isinstance(v, float) and v != v):
        return None
    if isinstance(v, bool):
        return "oui" if v else "non"
    if isinstance(v, int):
        return f"{v:,}".replace(",", "\\,")
    return f"{v:,.{nd}f}".replace(",", "\\,").replace(".", "{,}")


def pct(v, nd=1):
    return None if v is None else num(100 * v, nd)


class Macros:
    def __init__(self):
        self.d = {}

    def put(self, key, val):
        if val is not None:
            self.d[key] = val

    def text(self):
        lines = ["% Généré par scripts/export_results.py — ne pas modifier à la main", r"\makeatletter"]
        lines += [rf"\expandafter\def\csname res@{k}\endcsname{{{v}}}" for k, v in sorted(self.d.items())]
        return "\n".join(lines + [r"\makeatother", r"\resultsavailabletrue", ""])


def tab(path: Path, colspec: str, header: str, rows: list[str], note: str | None = None):
    body = [rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", header + r" \\", r"\midrule", *[r + r" \\" for r in rows], r"\bottomrule", r"\end{tabular}"]
    if note:
        body.append(rf"\par\smallskip\parbox{{0.95\linewidth}}{{\footnotesize {note}}}")
    path.write_text("\n".join(body) + "\n", encoding="utf-8")


def d(v):
    return v if v is not None else "--"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    M = Macros()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    # ------------------------------------------------------------------ données
    ds = json.loads((RES / "metrics" / "data_stats.json").read_text(encoding="utf-8"))
    M.put("data-ntotal", num(ds["n_total"])); M.put("data-nkept", num(ds["n_kept"]))
    ex = ds["excluded"]
    M.put("data-excl-dur", num(sum(v for k, v in ex.items() if k.startswith("durée"))))
    M.put("data-excl-vocab", num(sum(v for k, v in ex.items() if k.startswith("caractère"))))
    M.put("data-excl-dup", num(sum(v for k, v in ex.items() if k.startswith("doublon")) or 0))
    names = {"train": "Entraînement", "validation": "Validation", "test": "Test Tutlait", "drive_test": "Test Drive"}
    rows, arows = [], []
    for s, v in ds["subsets"].items():
        k = s.replace("_", "")
        for f, nd in (("n", 0), ("hours", 2), ("speakers", 0), ("n_drive", 0), ("seen_text", 0), ("mean_dur", 1), ("mean_words", 1), ("verified", 0)):
            M.put(f"data-{k}-{f.replace('_', '')}", num(v[f], nd) if nd else num(int(v[f])))
        for a, n in v["accents"].items():
            M.put(f"data-{k}-acc-{a}", num(int(n)))
        rows.append(f"{names[s]} & {num(v['n'])} & {num(v['hours'], 2)} & {num(v['speakers'])} & {num(v['mean_dur'], 1)} & {num(v['mean_words'], 1)} & {num(v['n_drive'])} & {num(v['seen_text'])}")
        arows.append(f"{names[s]} & " + " & ".join(f"{num(int(v['accents'].get(a, 0)))} ({num(v['accent_hours'].get(a, 0.0), 2)} h)" for a in ("atlas", "souss", "rif", "kabyle")))
    tab(OUT / "table_data.tex", "lrrrrrrr", r"Ensemble & Clips & Heures & Loc. & Durée moy. (s) & Mots/réf. & dont Drive & Phrases vues", rows,
        "« Phrases vues » : référence identique (cible T) à une phrase de l'entraînement, prononcée par d'autres locuteurs.")
    tab(OUT / "table_accents.tex", "lllll", r"Ensemble & Atlas & Souss & Rif & Kabyle", arows)
    M.put("data-leaks", num(sum(ds["speaker_leaks"].values())))
    mf = ROOT / "data" / "processed" / "manifest.csv"
    if mf.exists():  # comptes par origine (le manifeste n'est pas publié : il reste sur Drive)
        man = pd.read_csv(mf, keep_default_na=False)
        for o, g in man.groupby("origin"):
            M.put(f"data-{o}-total", num(int(len(g))))
            M.put(f"data-{o}-verified", num(int((g.verified.astype(str) == "True").sum())))
        dr = man[man.origin == "drive"]
        M.put("data-drive-speakers", num(int(dr.speaker_id.nunique())))
        for a, n in dr.accent.value_counts().items():
            M.put(f"data-drive-acc-{a}", num(int(n)))
    # ------------------------------------------------------------------ augmentation / config
    a = cfg["augmentation"]
    M.put("aug-p", num(a["p"], 1)); M.put("aug-speed-lo", num(a["speed"][0], 1)); M.put("aug-speed-hi", num(a["speed"][1], 1))
    M.put("aug-snr-lo", num(a["noise_snr_db"][0])); M.put("aug-snr-hi", num(a["noise_snr_db"][1]))
    M.put("aug-gain", num(a["gain_db"][1])); M.put("aug-shift", num(a["time_shift_s"], 1)); M.put("aug-oversample", num(cfg["data"]["drive_oversample"]))
    for k, m in cfg["models"].items():
        s = SHORT[k]
        M.put(f"{s}-lr", esc(f"{m['lr']:.0e}")); M.put(f"{s}-batch", num(m["batch"])); M.put(f"{s}-accum", num(m["grad_accum"]))
        M.put(f"{s}-effbatch", num(m["batch"] * m["grad_accum"]))
        M.put(f"{s}-maxsteps", num(m.get("max_steps")) if m.get("max_steps") else None); M.put(f"{s}-epochs", num(m.get("epochs")) if m.get("epochs") else None)
    M.put("train-warmup", num(cfg["training"]["warmup_steps"])); M.put("train-evalsteps", num(cfg["training"]["eval_steps"]))
    M.put("train-patience", num(cfg["training"]["early_stopping_patience"]))
    # ------------------------------------------------------------------ expériences
    runs = {}
    for k in SHORT:
        for e in EXPL:
            f = RES / "metrics" / f"{k}_{e}.json"
            if f.exists():
                r = json.loads(f.read_text(encoding="utf-8"))
                if r.get("status") == "terminé":
                    runs[(k, e)] = r
    res_rows = {s: [] for s in SETS}
    train_rows = []
    for (k, e), r in runs.items():
        p = f"{SHORT[k]}-{e}"
        for s, sk in SETS.items():
            m = r["sets"][s]
            q = f"{p}-{sk}"
            M.put(f"{q}-wer", pct(m["wer_n2"])); M.put(f"{q}-werlo", pct(m["wer_n2_ci95"][0])); M.put(f"{q}-werhi", pct(m["wer_n2_ci95"][1]))
            M.put(f"{q}-cer", pct(m["cer_n2"])); M.put(f"{q}-bleu", num(m["bleu_n2"], 1)); M.put(f"{q}-chrf", num(m["chrf_n2"], 1))
            M.put(f"{q}-chrflo", num(m["chrf_n2_ci95"][0], 1)); M.put(f"{q}-chrfhi", num(m["chrf_n2_ci95"][1], 1))
            M.put(f"{q}-wern1", pct(m["wer_n1"])); M.put(f"{q}-chrfn1", num(m["chrf"], 1)); M.put(f"{q}-bleun1", num(m["bleu"], 1))
            M.put(f"{q}-words", num(m["hyp_mean_words"], 1)); M.put(f"{q}-empty", num(int(m["hyp_empty"]))); M.put(f"{q}-n", num(int(m["n_eval"])))
            M.put(f"{q}-rtfgpu", num(m.get("rtf_gpu"), 3))
            res_rows[s].append(f"{LABEL[k]} & {EXPL[e]} & {pct(m['wer_n2'])} [{pct(m['wer_n2_ci95'][0])} ; {pct(m['wer_n2_ci95'][1])}] & {pct(m['cer_n2'])} & "
                               f"{num(m['bleu_n2'], 1)} & \\textbf{{{num(m['chrf_n2'], 1)}}} [{num(m['chrf_n2_ci95'][0], 1)} ; {num(m['chrf_n2_ci95'][1], 1)}] & {num(m['hyp_mean_words'], 1)} & {num(int(m['hyp_empty']))}")
        M.put(f"{p}-rtfcpu", num(r.get("rtf_cpu"), 3)); M.put(f"{p}-paramsm", num(r.get("params_total_m"), 0)); M.put(f"{p}-trainedm", num(r.get("params_trained_m"), 1))
        if e != "p1":
            for f, nd in (("train_time_h", 2), ("steps", 0), ("best_step", 0), ("gpu_peak_gb", 2), ("n_train_examples", 0), ("train_loss", 3), ("size_mb", 1)):
                v = r.get(f)
                M.put(f"{p}-{f.replace('_', '')}", num(int(v)) if (nd == 0 and v is not None) else num(v, nd))
            train_rows.append(f"{LABEL[k]} & {EXPL[e]} & {num(int(r['n_train_examples']))} & {num(int(r['steps']))} & {d(num(r.get('best_step')))} & {num(r['train_time_h'], 2)} & {num(r['gpu_peak_gb'], 2)} & {num(r['params_trained_m'], 1)}")
    hdr = r"Modèle & Expérience & WER N2 [IC 95 \%] & CER N2 & BLEU & chrF [IC 95 \%] & Mots/hyp. & Vides"
    for s, rows in res_rows.items():
        if rows:
            tab(OUT / f"table_results_{SETS[s]}.tex", "llrrrrrr", hdr, rows, "Métriques en \\% (WER, CER) ou sur 100 (BLEU, chrF), après normalisation N2. IC : bootstrap sur les énoncés (1\\,000 tirages).")
    if train_rows:
        tab(OUT / "table_training.tex", "llrrrrrr", r"Modèle & Expérience & Exemples & Pas & Meilleur pas & Durée (h) & Pic GPU (Go) & Param. entraînés (M)", train_rows,
            "Durée cumulée sur les reprises après coupure de session (fichier timing.json de chaque checkpoint).")
    # ------------------------------------------------------------------ comparaison, meilleur modèle, significativité
    cf = RES / "metrics" / "comparison.json"
    if cf.exists():
        c = json.loads(cf.read_text(encoding="utf-8"))
        b = c["best"]
        M.put("best-label", esc(b["label"])); M.put("best-key", esc(f"{b['model']}/{b['experiment']}")); M.put("best-rule", esc(b["rule"]))
        M.put("best-chrf", num(b["value"], 1))
        srows = []
        for x in c["significance"]:
            ka = x["a"].replace("whisper_small", "ws").replace("/", "-"); kb = x["b"].replace("whisper_small", "ws").replace("/", "-")
            sk = SETS[x["set"]]
            M.put(f"sig-{sk}-{ka}-gt-{kb}", num(x["p_chrf_a_gt_b"], 3)); M.put(f"sig-{sk}-{kb}-gt-{ka}", num(x["p_chrf_b_gt_a"], 3))
            M.put(f"sigwer-{sk}-{ka}-lt-{kb}", num(x["p_wer_a_lt_b"], 3)); M.put(f"sigwer-{sk}-{kb}-lt-{ka}", num(x["p_wer_b_lt_a"], 3))
            lab = lambda z: esc(z.replace("whisper_small", "WS").replace("mms", "MMS"))
            srows.append(f"{'Tutlait' if sk == 'test' else 'Drive'} & {lab(x['a'])} & {lab(x['b'])} & {num(x['p_chrf_a_gt_b'], 3)} & {num(x['p_chrf_b_gt_a'], 3)} & {num(x['p_wer_a_lt_b'], 3)} & {num(x['p_wer_b_lt_a'], 3)}")
        tab(OUT / "table_significance.tex", "lllrrrr", r"Test & A & B & $p$(chrF A$>$B) & $p$(chrF B$>$A) & $p$(WER A$<$B) & $p$(WER B$<$A)", srows,
            "Bootstrap apparié unilatéral (1\\,000 tirages) : proportion de rééchantillonnages qui contredisent l'hypothèse. $p<0{,}05$ : différence significative.")
    pa = RES / "tables" / "per_accent.csv"
    if pa.exists():
        acc = pd.read_csv(pa)
        rows = []
        for _, x in acc[acc.n >= 20].iterrows():
            rows.append(f"{'Tutlait' if x.set == 'test' else 'Drive'} & {esc(x.accent)} & {esc(x.run)} & {num(int(x.n))} & {pct(x.wer_n2)} & {num(x.chrf_n2, 1)}")
            M.put(f"acc-{x.set.replace('_', '')}-{x.accent}-{esc(x.run).replace(' ', '')}-chrf", num(x.chrf_n2, 1))
        tab(OUT / "table_per_accent.tex", "lllrrr", r"Test & Variété & Expérience & Clips & WER N2 & chrF N2", rows, "Groupes d'au moins 20 clips.")
    su = RES / "tables" / "seen_unseen.csv"
    if su.exists():
        sd = pd.read_csv(su)
        rows = [f"{esc(x.run)} & {esc(x.vu)} & {num(int(x.n))} & {pct(x.wer_n2)} & {num(x.bleu_n2, 1)} & {num(x.chrf_n2, 1)}" for _, x in sd.iterrows()]
        for _, x in sd.iterrows():
            M.put(f"seen-{esc(x.run).replace('/', '-').replace('whisper' + chr(92) + '_small', 'ws')}-{'vu' if 'vue' in x.vu else 'inedit'}-chrf", num(x.chrf_n2, 1))
        tab(OUT / "table_seen.tex", "llrrrr", r"Expérience & Phrase & Clips & WER N2 & BLEU & chrF", rows)
    exf = RES / "tables" / "examples.csv"
    if exf.exists():
        exd = pd.read_csv(exf, keep_default_na=False)
        cols = [c for c in exd.columns if "/" in c and c not in ("uid",)]
        rows = []
        for _, x in exd.head(5).iterrows():
            rows.append(r"\multicolumn{2}{l}{\textit{" + esc(x.uid) + " (" + esc(x.accent) + r")}} \\" + "\n" + r"Référence & \ar{" + esc(x.reference) + "}")
            for c in cols:
                rows.append(esc(c.replace("whisper_small", "WS").replace("mms", "MMS")) + r" & \ar{" + (esc(x[c]) or "∅") + "}")
        tab(OUT / "table_examples.tex", "lp{11cm}", r"Source & Texte", rows)
    # ------------------------------------------------------------------ environnement
    for name in ("hardware", "environment"):
        f = RES / "metrics" / f"{name}.json"
        if f.exists():
            for k2, v in json.loads(f.read_text(encoding="utf-8")).items():
                if isinstance(v, (str, int, float)):
                    M.put(f"env-{k2.replace('_', '')}", esc(v) if isinstance(v, str) else num(v, 1))
    (OUT / "results_macros.tex").write_text(M.text(), encoding="utf-8")
    print(f"{len(M.d)} valeurs exportées ; fichiers : {sorted(p.name for p in OUT.iterdir())}")


if __name__ == "__main__":
    sys.exit(main())
