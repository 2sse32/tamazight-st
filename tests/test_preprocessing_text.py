"""Tests : normalisation arabe ."""
import pytest

from src.preprocessing.arabic_normalizer import AMAZIGH_EXTRA_LETTERS, char_class, normalize

FATHA, SHADDA, TATWEEL, RLM = chr(0x064E), chr(0x0651), chr(0x0640), chr(0x200F)


def test_n0_is_identity():
    s = f"قَرأ{TATWEEL} !"
    assert normalize(s, 0) == s


def test_n1_technical_only():
    s = f"  قرأ{TATWEEL}   هذا،{RLM} الكتاب ! "
    assert normalize(s, 1) == "قرأ هذا الكتاب"


def test_n1_keeps_diacritics_and_hamza():
    import unicodedata
    s = f"أم{SHADDA}{FATHA}"
    # NFKC applique l'ordre canonique des marques combinantes : même texte, ordre normalisé
    assert normalize(s, 1) == unicodedata.normalize("NFKC", s)
    assert SHADDA in normalize(s, 1) and FATHA in normalize(s, 1)


def test_n2_orthographic():
    assert normalize(f"أَمّي إلى مدرسة", 2) == "امي الي مدرسه"


@pytest.mark.parametrize("ch", list(AMAZIGH_EXTRA_LETTERS))
def test_amazigh_letters_never_replaced(ch):
    for lvl in (0, 1, 2):
        assert ch in normalize(f"ا{ch}ا", lvl)
    assert char_class(ch) == "lettre amazighe compl."


def test_none_and_invalid_level():
    assert normalize(None) == ""
    with pytest.raises(ValueError):
        normalize("x", 3)
