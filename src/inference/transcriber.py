"""Interface commune d'inférence : le même code sert à l'évaluation et à l'application Flask."""
from __future__ import annotations

import time

import numpy as np

from src.models.factory import Bundle
from src.preprocessing.audio import TARGET_SR, chunk


class Transcriber:
    def __init__(self, bundle: Bundle, name: str, device: str = "cpu", max_new_tokens: int = 225):
        import torch
        self.b, self.name, self.device = bundle, name, device
        self.max_new_tokens = max_new_tokens
        self.b.model.to(device).eval()
        self._torch = torch

    # -------------------------------------------------------------- public
    def transcribe(self, wave: np.ndarray) -> str:
        """Transcrit un signal mono 16 kHz de longueur quelconque (découpé par fenêtres de 30 s)."""
        parts = chunk(wave, TARGET_SR, 30.0)
        return " ".join(t for t in self.transcribe_batch(parts) if t).strip()

    def transcribe_batch(self, waves: list[np.ndarray]) -> list[str]:
        with self._torch.inference_mode():
            return self._whisper(waves) if self.b.family == "whisper" else self._ctc(waves)

    def timed(self, wave: np.ndarray) -> tuple[str, float]:
        if self.device == "cuda":
            self._torch.cuda.synchronize()
        t0 = time.perf_counter()
        text = self.transcribe(wave)
        if self.device == "cuda":
            self._torch.cuda.synchronize()
        return text, time.perf_counter() - t0

    # -------------------------------------------------------------- privé
    def _whisper(self, waves):
        torch = self._torch
        feats = self.b.feature_extractor(waves, sampling_rate=TARGET_SR, return_tensors="pt").input_features
        feats = feats.to(self.device, dtype=next(self.b.model.parameters()).dtype)
        gc = self.b.model.generation_config
        limit = getattr(self.b.model.config, "max_target_positions", 448) - len(self.b.prefix_ids or []) - 1
        max_new = max(1, min(self.max_new_tokens, limit))
        if getattr(gc, "lang_to_id", None):            # vrai Whisper : API officielle
            out = self.b.model.generate(input_features=feats, language="ar", task="transcribe",
                                        max_new_tokens=max_new)
        else:                                           # modèle sans table de langues : préfixe forcé
            prefix = torch.tensor([self.b.prefix_ids] * len(waves), device=self.device)
            out = self.b.model.generate(input_features=feats, decoder_input_ids=prefix,
                                        max_new_tokens=max_new)
        return [t.strip() for t in self.b.tokenizer.batch_decode(out, skip_special_tokens=True)]

    def _ctc(self, waves):
        enc = self.b.feature_extractor(waves, sampling_rate=TARGET_SR, padding=True, return_tensors="pt",
                                       return_attention_mask=True)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        logits = self.b.model(**enc).logits
        ids = logits.argmax(-1)
        return [t.strip() for t in self.b.tokenizer.batch_decode(ids, skip_special_tokens=True)]
