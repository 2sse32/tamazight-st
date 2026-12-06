"""Collateurs : décodage audio à la volée (mémoire constante), augmentation optionnelle (entraînement
uniquement), étiquettes = cible « text_t » complétées à -100."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from src.data.tutlait import decode_16k
from src.preprocessing.audio import TARGET_SR

MAX_LABEL_TOKENS = 440  # limite du décodeur Whisper (448) moins le préfixe
MAX_SAMPLES = 30 * TARGET_SR  # la perturbation de vitesse 0,9 peut allonger un clip de 30 s


def _pad_labels(seqs: list[list[int]]) -> torch.Tensor:
    n = max(len(s) for s in seqs)
    out = torch.full((len(seqs), n), -100, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    return out


def _waves(batch, augment):
    waves = [decode_16k(x["audio"]) for x in batch]
    if augment is not None:
        waves = [augment(w)[:MAX_SAMPLES] for w in waves]
    return waves


@dataclass
class WhisperCollator:
    feature_extractor: object
    tokenizer: object
    prefix_ids: list
    augment: object = None

    def __call__(self, batch):
        waves = _waves(batch, self.augment)
        feats = self.feature_extractor(waves, sampling_rate=TARGET_SR, return_tensors="pt").input_features
        eos = self.tokenizer.eos_token_id
        labels = []
        for x in batch:
            ids = self.tokenizer(x["text_t"], add_special_tokens=False).input_ids[:MAX_LABEL_TOKENS]
            # le modèle préfixe lui-même <|startoftranscript|> (decoder_start_token_id)
            labels.append(self.prefix_ids[1:] + ids + [eos])
        return {"input_features": feats, "labels": _pad_labels(labels)}


@dataclass
class CTCCollator:
    feature_extractor: object
    tokenizer: object
    augment: object = None

    def __call__(self, batch):
        waves = _waves(batch, self.augment)
        enc = self.feature_extractor(waves, sampling_rate=TARGET_SR, padding=True, return_tensors="pt",
                                     return_attention_mask=True)
        labels = [self.tokenizer(x["text_t"]).input_ids for x in batch]
        return {"input_values": enc.input_values, "attention_mask": enc.attention_mask,
                "labels": _pad_labels(labels)}
