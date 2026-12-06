"""Tests : manifeste Tutlait + Drive (répartition par locuteur, filtres, fuites)."""
import pandas as pd

from src.data.tutlait import build_manifest, manifest_stats, speaker_leaks
from src.preprocessing.arabic_normalizer import train_target


class FakeSplit:
    def __init__(self, rows):
        self.df = pd.DataFrame(rows)

    def remove_columns(self, _):
        return self

    def to_pandas(self):
        return self.df


def row(text, spk, dur=3.0, acc="atlas"):
    return dict(text=text, accent=acc, speaker_id=spk, gender="", duration=dur, verified=False)


RAW = {"train": FakeSplit([row("مَرْحَبًا بِكُمْ", "a"), row("نعم", "b", dur=0.5), row("abc", "a")]),
       "validation": FakeSplit([row("شكرا", "c")]),
       "test": FakeSplit([row("مرحبا بكم", "d", acc="rifiya")])}
DRIVE = pd.DataFrame([dict(audio_path="1.wav", path="/x/1.wav", text="صباح الخير", accent="rif", speaker_id="s1", gender="male", duration_s=4.0, status="validated"),
                      dict(audio_path="2.wav", path="/x/2.wav", text="مساء الخير", accent="souss", speaker_id="s2", gender="unspecified", duration_s=5.0, status="draft"),
                      dict(audio_path="3.wav", path="/x/3.wav", text="مرحبا بكم", accent="atlas", speaker_id="a", gender="", duration_s=2.0, status="validated")])
CFG = {"data": {"min_duration_s": 1.0, "max_duration_s": 30.0, "drive_test_speakers": ["s2"]}}
VOCAB = set("مرحباكمنعشصخيلءس")


def test_train_target_strips_diacritics_only():
    assert train_target("مَرْحَبًا، بِكُمْ!") == "مرحبا بكم"
    assert train_target("مدرسة إلى") == "مدرسة إلى"  # ta marbuta et hamza conservées


def test_manifest_filters_and_subsets():
    m = build_manifest(RAW, DRIVE, CFG, vocab=VOCAB).set_index("uid")
    assert not m.loc["tutlait/train/00001", "keep"]          # 0,5 s
    assert not m.loc["tutlait/train/00002", "keep"]          # latin hors vocabulaire
    assert m.loc["drive/2", "subset"] == "drive_test" and m.loc["drive/1", "subset"] == "train"
    assert m.loc["tutlait/test/00000", "accent"] == "rif"
    assert not m.loc["drive/3", "keep"]                      # même locuteur + même phrase qu'un clip Tutlait
    assert m.loc["tutlait/test/00000", "seen_text"]           # phrase présente dans l'entraînement


def test_no_speaker_leak_and_stats():
    m = build_manifest(RAW, DRIVE, CFG, vocab=VOCAB)
    assert speaker_leaks(m) == {"validation": 0, "test": 0, "drive_test": 0}
    s = manifest_stats(m)
    assert s["subsets"]["train"]["n"] == 2 and s["excluded"]
