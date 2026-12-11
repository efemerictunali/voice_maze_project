"""Turkish fine-tuned AST (Person 4) behind the shared model interface.

    predict(audio: np.ndarray) -> tuple[str, float]

Weights: src/models/pretrained/weights/ast_tr/ (config.json, preprocessor_config.json,
model.safetensors ~340 MB, not in git: get it from Person 4's Drive link).

Factory for the game / evaluation scripts (module:factory):
    src.models.pretrained.ast_tr_model:load_tr_model   "AST (Türkçe ince ayar)"

Based on Person 4's ast_tr_model.py; changes: weights path is absolute (works from
any working directory), CPU by default (the game laptop), a clear error if the
weights are missing, num_parameters() for the results table.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from transformers import ASTFeatureExtractor, ASTForAudioClassification

try:
    from src.audio.labels import IDX_TO_LABEL
except ImportError:
    IDX_TO_LABEL = {0: "yukari", 1: "asagi", 2: "sag", 3: "sol",
                    4: "dur", 5: "_bilinmeyen_", 6: "_sessizlik_"}

SR = 16000
TARGET_LEN = 16000
MODEL_DIR = Path(__file__).resolve().parent / "weights" / "ast_tr"


class ASTTurkishModel:
    def __init__(self, model_dir: str | Path = MODEL_DIR, device: str | None = None):
        model_dir = Path(model_dir)
        if not (model_dir / "model.safetensors").exists():
            raise FileNotFoundError(
                f"Turkish AST weights not found in {model_dir}\n"
                "Put Person 4's ast_tr/ folder (config.json, preprocessor_config.json, "
                "model.safetensors) there."
            )
        self.device = device or "cpu"
        self.extractor = ASTFeatureExtractor.from_pretrained(str(model_dir))
        self.model = ASTForAudioClassification.from_pretrained(str(model_dir)).to(self.device)
        self.model.eval()

    @staticmethod
    def _fix_length(audio, n: int = TARGET_LEN) -> np.ndarray:
        a = np.asarray(audio, dtype=np.float32).flatten()
        return np.pad(a, (0, n - len(a))) if len(a) < n else a[:n]

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def predict(self, audio: np.ndarray) -> tuple[str, float]:
        a = self._fix_length(audio)
        feat = self.extractor(a, sampling_rate=SR, return_tensors="pt")["input_values"].to(self.device)
        probs = torch.softmax(self.model(input_values=feat).logits, dim=-1)[0]
        idx = int(probs.argmax())
        return IDX_TO_LABEL[idx], float(probs[idx])


def load_tr_model(device: str | None = None) -> ASTTurkishModel:
    return ASTTurkishModel(device=device)


if __name__ == "__main__":
    m = load_tr_model()
    print(m.predict(np.random.randn(TARGET_LEN).astype(np.float32) * 0.01))
