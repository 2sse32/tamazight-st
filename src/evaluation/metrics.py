"""
Métriques : WER, CER (niveaux de normalisation N0/N1/N2), BLEU et chrF.

WER/CER : agrégés sur le corpus (somme des erreurs / somme des longueurs de référence),
via jiwer. BLEU/chrF (sacrebleu) : pertinents si les textes de référence s'avèrent être
des traductions (rapport, section 3.1.6). Les références vides sont exclues et comptées.
"""
from __future__ import annotations

import numpy as np

from src.preprocessing.arabic_normalizer import normalize


def _clean_pairs(refs, hyps, level):
    r = [normalize(x, level) for x in refs]
    h = [normalize(x, level) for x in hyps]
    keep = [i for i, x in enumerate(r) if x]
    return [r[i] for i in keep], [h[i] for i in keep], len(r) - len(keep)


def wer_cer(refs, hyps, level: int = 1) -> dict:
    import jiwer
    r, h, n_empty = _clean_pairs(refs, hyps, level)
    if not r:
        return {"wer": None, "cer": None, "n": 0, "n_empty_refs": n_empty}
    w = jiwer.process_words(r, h)
    c = jiwer.process_characters(r, h)
    return {"wer": float(w.wer), "cer": float(c.cer), "n": len(r), "n_empty_refs": n_empty,
            "substitutions": int(w.substitutions), "deletions": int(w.deletions),
            "insertions": int(w.insertions), "hits": int(w.hits)}


def bleu_chrf(refs, hyps, level: int = 1) -> dict:
    import sacrebleu
    r, h, _ = _clean_pairs(refs, hyps, level)
    if not r:
        return {"bleu": None, "chrf": None}
    return {"bleu": float(sacrebleu.corpus_bleu(h, [r], tokenize="intl").score),
            "chrf": float(sacrebleu.corpus_chrf(h, [r]).score)}


def all_metrics(refs, hyps) -> dict:
    out = {}
    for lvl in (0, 1, 2):
        m = wer_cer(refs, hyps, lvl)
        out[f"wer_n{lvl}"], out[f"cer_n{lvl}"] = m["wer"], m["cer"]
        if lvl == 1:
            out.update(n_eval=m["n"], n_empty_refs=m["n_empty_refs"],
                       **{k: m.get(k) for k in ("substitutions", "deletions", "insertions", "hits")})
    out.update(bleu_chrf(refs, hyps, 1))
    # tâche de traduction : BLEU / chrF aussi après normalisation orthographique N2 (métrique de sélection)
    out.update({f"{k}_n2": v for k, v in bleu_chrf(refs, hyps, 2).items()})
    return out


def chrf_bootstrap_ci(refs, hyps, level: int = 2, n_resamples: int = 1000, seed: int = 42,
                      alpha: float = 0.05) -> tuple[float, float]:
    """IC du chrF corpus par rééchantillonnage des énoncés (statistiques n-grammes recalculées)."""
    import sacrebleu
    r, h, _ = _clean_pairs(refs, hyps, level)
    if not r:
        return (float("nan"), float("nan"))
    m = sacrebleu.metrics.CHRF()
    stats = np.array([m._extract_corpus_statistics([a], [[b]])[0] for b, a in zip(r, h)], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(stats), size=(n_resamples, len(stats)))
    scores = [m._compute_f_score(stats[i].sum(0).tolist()) for i in idx]
    return float(np.quantile(scores, alpha / 2)), float(np.quantile(scores, 1 - alpha / 2))


def chrf_stats(refs, hyps, level: int = 2) -> np.ndarray:
    """Statistiques chrF par énoncé (pour les tests appariés)."""
    import sacrebleu
    r, h, _ = _clean_pairs(refs, hyps, level)
    m = sacrebleu.metrics.CHRF()
    return np.array([m._extract_corpus_statistics([a], [[b]])[0] for b, a in zip(r, h)], dtype=np.float64)


def paired_bootstrap_chrf(stats_a, stats_b, n_resamples: int = 1000, seed: int = 42) -> float:
    """p-valeur unilatérale : proportion de rééchantillonnages où A n'a PAS un chrF supérieur à B."""
    import sacrebleu
    m = sacrebleu.metrics.CHRF()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(stats_a), size=(n_resamples, len(stats_a)))
    worse = [m._compute_f_score(stats_a[i].sum(0).tolist()) <= m._compute_f_score(stats_b[i].sum(0).tolist())
             for i in idx]
    return float(np.mean(worse))


def per_utterance_counts(refs, hyps, level: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(erreurs mots, longueur mots, erreurs caractères, longueur caractères) par énoncé, pour le bootstrap."""
    import jiwer
    r, h, _ = _clean_pairs(refs, hyps, level)
    ew, nw, ec, nc = [], [], [], []
    for a, b in zip(r, h):
        w = jiwer.process_words(a, b)
        c = jiwer.process_characters(a, b)
        ew.append(w.substitutions + w.deletions + w.insertions); nw.append(w.substitutions + w.deletions + w.hits)
        ec.append(c.substitutions + c.deletions + c.insertions); nc.append(c.substitutions + c.deletions + c.hits)
    return np.array(ew), np.array(nw), np.array(ec), np.array(nc)


def bootstrap_ci(err: np.ndarray, length: np.ndarray, n_resamples: int = 1000, seed: int = 42,
                 alpha: float = 0.05) -> tuple[float, float]:
    """IC du taux d'erreur corpus par rééchantillonnage des énoncés."""
    if len(err) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(err), size=(n_resamples, len(err)))
    rates = err[idx].sum(1) / np.maximum(length[idx].sum(1), 1)
    return float(np.quantile(rates, alpha / 2)), float(np.quantile(rates, 1 - alpha / 2))


def paired_bootstrap_pvalue(err_a, err_b, length, n_resamples: int = 1000, seed: int = 42) -> float:
    """Proportion de rééchantillonnages où A n'est pas meilleur que B (p-valeur unilatérale)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(length), size=(n_resamples, len(length)))
    da = err_a[idx].sum(1) / np.maximum(length[idx].sum(1), 1)
    db = err_b[idx].sum(1) / np.maximum(length[idx].sum(1), 1)
    return float(np.mean(da >= db))
