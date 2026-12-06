"""Tests : chrF corpus, IC bootstrap et test apparié."""
import numpy as np
import sacrebleu

from src.evaluation.metrics import all_metrics, chrf_bootstrap_ci, chrf_stats, normalize, paired_bootstrap_chrf

R = ["ذهب الولد إلى المدرسة", "السلام عليكم", "مدينة جميلة جدا", "أكل التفاحة"]
H = ["ذهب الولد الى المدرسه", "سلام", "", "اكل تفاحة"]


def test_chrf_stats_reproduce_corpus_score():
    st = chrf_stats(R, H, 2)
    ref = sacrebleu.corpus_chrf([normalize(h, 2) for h in H], [[normalize(r, 2) for r in R]]).score
    assert abs(sacrebleu.metrics.CHRF()._compute_f_score(st.sum(0).tolist()) - ref) < 1e-9
    assert abs(all_metrics(R, H)["chrf_n2"] - ref) < 1e-9


def test_ci_contains_point_estimate():
    m = all_metrics(R, H)["chrf_n2"]
    lo, hi = chrf_bootstrap_ci(R, H, 2, 300)
    assert lo <= m <= hi


def test_paired_bootstrap_direction():
    good, bad = chrf_stats(R, R, 2), chrf_stats(R, H, 2)
    assert paired_bootstrap_chrf(good, bad, 200) < 0.05
    assert paired_bootstrap_chrf(bad, good, 200) > 0.95
