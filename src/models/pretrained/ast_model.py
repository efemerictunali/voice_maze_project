"""AST pretrained keyword-spotting model wrapped behind the shared predict() interface."""
import numpy as np
import torch
from transformers import ASTForAudioClassification, ASTFeatureExtractor

try:
    # Single source of truth for the command spellings.
    from src.audio.labels import EN_TO_TR_COMMAND
except ImportError:
    # Standalone fallback — Person 1's canonical ASCII labels
    # (data/validate_and_standardize_manifest.py): yukari, asagi, sag, sol, dur.
    EN_TO_TR_COMMAND = {
        "up": "yukari", "down": "asagi", "right": "sag", "left": "sol", "stop": "dur",
    }

MODEL_ID = "MIT/ast-finetuned-speech-commands-v2"
SAMPLE_RATE = 16000
TARGET_LEN = 16000
UNKNOWN = "_bilinmeyen_"


class ASTCommandModel:
    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.extractor = ASTFeatureExtractor.from_pretrained(MODEL_ID)
        self.model = ASTForAudioClassification.from_pretrained(MODEL_ID).to(self.device)
        self.model.eval()
        self.id2label = self.model.config.id2label

    def _fix_length(self, audio: np.ndarray, n: int = TARGET_LEN) -> np.ndarray:
        audio = np.asarray(audio, dtype=np.float32).flatten()
        if len(audio) < n:
            audio = np.pad(audio, (0, n - len(audio)))
        else:
            audio = audio[:n]
        return audio

    @torch.no_grad()
    def predict(self, audio: np.ndarray) -> tuple[str, float]:
        audio = self._fix_length(audio)
        inputs = self.extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        logits = self.model(inputs["input_values"].to(self.device)).logits
        probs = torch.softmax(logits, dim=-1)[0]
        idx = int(torch.argmax(probs))
        en_label = self.id2label[idx].lower()
        return EN_TO_TR_COMMAND.get(en_label, UNKNOWN), float(probs[idx])


def load_model(device: str | None = None) -> ASTCommandModel:
    """Factory used by the game / evaluation scripts (module:load_model)."""
    return ASTCommandModel(device=device)


if __name__ == "__main__":
    model = ASTCommandModel()
    dummy = np.random.randn(16000).astype(np.float32) * 0.01
    print(model.predict(dummy))
