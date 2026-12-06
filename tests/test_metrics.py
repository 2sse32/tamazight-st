"""Tests : WER/CER, BLEU/chrF, bootstrap, confusions, correction lexicale."""
import numpy as np
import pytest

from src.evaluation.error_analysis import char_confusions
from src.evaluation.metrics import (all_metrics, bootstrap_ci, paired_bootstrap_pvalue, per_utterance_counts,
                                    wer_cer)


def test_perfect():
    m = wer_cer(["ازول ماناك"], ["ازول ماناك"])
    assert m["wer"] == 0 and m["cer"] == 0


def test_known_wer():
    # 1 substitution sur 3 mots
    assert wer_cer(["ا ب ت"], ["ا ج ت"])["wer"] == pytest.approx(1 / 3)


def test_insertions_can_exceed_100():
    assert wer_cer(["ا"], ["ب ت ث"])["wer"] > 1


def test_empty_refs_excluded_and_counted():
    m = wer_cer(["", "ا ب"], ["x", "ا ب"])
    assert m["n"] == 1 and m["n_empty_refs"] == 1 and m["wer"] == 0


def test_normalization_levels():
    ref, hyp = ["إلى المدرسة"], ["الي المدرسه"]
    assert wer_cer(ref, hyp, 1)["wer"] > 0
    assert wer_cer(ref, hyp, 2)["wer"] == 0


def test_all_metrics_keys():
    m = all_metrics(["ا ب ت"], ["ا ب ت"])
    for k in ("wer_n0", "wer_n1", "wer_n2", "cer_n1", "bleu", "chrf"):
        assert k in m


def test_bootstrap_ci_contains_point():
    refs = ["ا ب ت ث"] * 20
    hyps = ["ا ب ت ث"] * 10 + ["ا ج ت ث"] * 10
    ew, nw, _, _ = per_utterance_counts(refs, hyps)
    lo, hi = bootstrap_ci(ew, nw, 500)
    assert lo <= ew.sum() / nw.sum() <= hi


def test_paired_bootstrap():
    length = np.full(50, 4)
    assert paired_bootstrap_pvalue(np.zeros(50), np.ones(50), length, 200) == 0.0


def test_char_confusions():
    c = char_confusions(["سلام"], ["صلام"])
    assert (c.iloc[0]["ref"], c.iloc[0]["hyp"]) == ("س", "ص")
