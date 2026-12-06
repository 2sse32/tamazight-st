"""
Comparaison des expériences (après run_all.py) — aucune inférence, tout est relu dans results/.

    python -m src.evaluation.compare

Sorties : results/metrics/comparison.json, results/metrics/best_model.json,
          results/tables/{per_accent,seen_unseen,examples}.csv, results/figures/{chrf_compare,accent_chrf,length_ratio}.png
Règle de sélection (fixée avant les expériences, config evaluation.selection_metric) : chrF N2 sur le test Tutlait ;
si l'IC 95 % du meilleur chevauche celui du suivant : WER N2 puis RTF CPU départagent ces deux candidats.
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import (bleu_chrf, chrf_stats, paired_bootstrap_chrf, paired_bootstrap_pvalue,
                                    per_utterance_counts, wer_cer)
from src.preprocessing.arabic_normalizer import normalize
from src.utils.config import EXPERIMENT_LABELS, EXPERIMENTS, MODEL_KEYS, MODEL_LABELS, get_paths, load_config

SETS = ("test", "drive_test")


def load_runs(P) -> dict:
    runs = {}
    for k in MODEL_KEYS:
        for e in EXPERIMENTS:
            f = P.metrics / f"{k}_{e}.json"
            if f.exists():
                r = json.loads(f.read_text(encoding="utf-8"))
                if r.get("status") == "terminé":
                    runs[(k, e)] = r
    return runs


def preds(P, k, e, s) -> pd.DataFrame:
    return pd.read_csv(P.predictions / f"{k}_{e}_{s}.csv", keep_default_na=False)


def group_metrics(df: pd.DataFrame, by: str) -> pd.DataFrame:
    rows = []
    for g, d in df.groupby(by):
        m = wer_cer(d.reference, d.hypothesis, 2)
        rows.append({by: g, "n": len(d), "wer_n2": m["wer"], "cer_n2": m["cer"],
                     **{f"{x}_n2": v for x, v in bleu_chrf(d.reference, d.hypothesis, 2).items()}})
    return pd.DataFrame(rows)


def select_best(runs, cfg) -> dict:
    metric = cfg["evaluation"].get("selection_metric", "chrf_n2")
    cand = sorted(runs.items(), key=lambda kv: -kv[1]["sets"]["test"][metric])
    best, why = cand[0], f"{metric} le plus élevé sur le test Tutlait"
    if len(cand) > 1:
        a, b = cand[0][1]["sets"]["test"], cand[1][1]["sets"]["test"]
        lo_a, hi_b = a[f"{metric}_ci95"][0], b[f"{metric}_ci95"][1]
        if lo_a <= hi_b:  # IC chevauchants : départage WER N2 puis RTF CPU
            pair = sorted(cand[:2], key=lambda kv: (kv[1]["sets"]["test"]["wer_n2"], kv[1].get("rtf_cpu") or 9e9))
            best = pair[0]
            why = (f"IC 95 % du {metric} chevauchants entre {cand[0][0]} et {cand[1][0]} : "
                   f"départage par le WER N2 (puis RTF CPU)")
    (k, e), r = best
    return {"model": k, "experiment": e, "label": f"{MODEL_LABELS[k]} — {EXPERIMENT_LABELS[e]}", "rule": why,
            "selection_metric": metric, "value": r["sets"]["test"][metric], "ranking": [f"{a}/{b}" for (a, b), _ in cand]}


def significance(P, runs, n_boot) -> list[dict]:
    out = []
    keys = list(runs)
    for s in SETS:
        cache = {}
        for k, e in keys:
            d = preds(P, k, e, s)
            ew, nw, _, _ = per_utterance_counts(d.reference, d.hypothesis, 2)
            cache[(k, e)] = (chrf_stats(d.reference, d.hypothesis, 2), ew, nw)
        for a, b in combinations(keys, 2):
            ca, cb = cache[a], cache[b]
            if len(ca[0]) != len(cb[0]):
                continue
            out.append({"set": s, "a": f"{a[0]}/{a[1]}", "b": f"{b[0]}/{b[1]}",
                        "p_chrf_a_gt_b": paired_bootstrap_chrf(ca[0], cb[0], n_boot),
                        "p_chrf_b_gt_a": paired_bootstrap_chrf(cb[0], ca[0], n_boot),
                        # p-valeurs unilatérales : proportion de rééchantillonnages contredisant l'hypothèse
                        "p_wer_a_lt_b": paired_bootstrap_pvalue(ca[1], cb[1], ca[2], n_boot),
                        "p_wer_b_lt_a": paired_bootstrap_pvalue(cb[1], ca[1], ca[2], n_boot)})
    return out


def plot_chrf(runs, out):
    from src.data.eda_plots import _save, plt
    labels = [f"{MODEL_LABELS[k]}\n{e}" for k, e in runs]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), sharey=True)
    for ax, s, t in zip(axes, SETS, ("Test Tutlait", "Test Drive")):
        v = [r["sets"][s]["chrf_n2"] for r in runs.values()]
        ci = np.array([r["sets"][s]["chrf_n2_ci95"] for r in runs.values()])
        col = ["#257de0" if k == "whisper_small" else "#f47230" for k, _ in runs]
        ax.bar(range(len(v)), v, color=col, yerr=[np.array(v) - ci[:, 0], ci[:, 1] - np.array(v)], capsize=3)
        ax.set_xticks(range(len(v)), labels, fontsize=7.5); ax.set_title(t, loc="left")
    axes[0].set_ylabel("chrF (N2)")
    _save(fig, out)


def plot_accent(acc: pd.DataFrame, out):
    from src.data.eda_plots import _save, plt
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    acc = acc[acc.n >= 20]
    runs = acc.run.unique()
    groups = [f"{s}:{a}" for s, a in acc[["set", "accent"]].drop_duplicates().itertuples(index=False)]
    w = 0.8 / max(len(runs), 1)
    for j, r in enumerate(runs):
        d = acc[acc.run == r].set_index(acc[acc.run == r].set + ":" + acc[acc.run == r].accent)
        ax.bar(np.arange(len(groups)) + (j - (len(runs) - 1) / 2) * w, [d.chrf_n2.get(g, np.nan) for g in groups], w, label=r)
    ax.set_xticks(range(len(groups)), [g.replace("drive_test", "Drive").replace("test", "Tutlait") for g in groups], fontsize=8)
    ax.set_ylabel("chrF (N2)"); ax.set_title("chrF par variété (groupes de 20 clips ou plus)", loc="left"); ax.legend(fontsize=7, ncol=2)
    _save(fig, out)


def plot_length(P, runs, out):
    from src.data.eda_plots import _save, plt
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for (k, e) in runs:
        d = preds(P, k, e, "test")
        r = d.reference.map(lambda x: len(normalize(x, 2).split())); h = d.hypothesis.map(lambda x: len(normalize(x, 2).split()))
        ax.hist((h / r.clip(lower=1)).clip(upper=3), bins=np.linspace(0, 3, 31), histtype="step", lw=2, label=f"{MODEL_LABELS[k]} {e}")
    ax.axvline(1, color="#666", ls="--", lw=1)
    ax.set_xlabel("Mots hypothèse / mots référence (tronqué à 3)"); ax.set_ylabel("Clips"); ax.set_title("Longueur relative des sorties (test Tutlait)", loc="left"); ax.legend(fontsize=8)
    _save(fig, out)


def main():
    cfg = load_config()
    P = get_paths()
    runs = load_runs(P)
    if not runs:
        raise SystemExit("Aucune expérience terminée dans results/metrics")
    acc, seen = [], []
    for (k, e) in runs:
        for s in SETS:
            d = preds(P, k, e, s)
            g = group_metrics(d, "accent"); g["run"], g["set"] = f"{MODEL_LABELS[k]} {e}", s; acc.append(g)
            if s == "test":
                g = group_metrics(d.assign(vu=d.seen_text.map({True: "phrase vue", False: "phrase inédite", "True": "phrase vue", "False": "phrase inédite"})), "vu")
                g["run"] = f"{k}/{e}"; seen.append(g)
    acc, seen = pd.concat(acc), pd.concat(seen)
    acc.to_csv(P.tables / "per_accent.csv", index=False); seen.to_csv(P.tables / "seen_unseen.csv", index=False)
    best = select_best(runs, cfg)
    (P.metrics / "best_model.json").write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8")
    sig = significance(P, runs, cfg["evaluation"].get("bootstrap_resamples", 1000))
    # exemples : 8 clips du test Tutlait (graine fixe), sorties de chaque expérience
    base = preds(P, *next(iter(runs)), "test").sample(8, random_state=42)[["uid", "accent", "reference"]]
    for (k, e) in runs:
        base[f"{k}/{e}"] = base.uid.map(preds(P, k, e, "test").set_index("uid").hypothesis)
    base.to_csv(P.tables / "examples.csv", index=False)
    plot_chrf(runs, P.figures / "chrf_compare.png"); plot_accent(acc, P.figures / "accent_chrf.png"); plot_length(P, runs, P.figures / "length_ratio.png")
    comp = {"runs": [f"{k}/{e}" for k, e in runs], "best": best, "significance": sig}
    (P.metrics / "comparison.json").write_text(json.dumps(comp, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(best, ensure_ascii=False, indent=1))
    for (k, e), r in runs.items():
        t, d = r["sets"]["test"], r["sets"]["drive_test"]
        print(f"{k:14s} {e:6s} test chrF {t['chrf_n2']:.1f} WER {t['wer_n2']:.3f} BLEU {t['bleu_n2']:.1f} | drive chrF {d['chrf_n2']:.1f} WER {d['wer_n2']:.3f}")


if __name__ == "__main__":
    main()
