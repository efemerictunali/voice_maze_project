"""Scratch CNN behind the shared model interface.

    predict(audio: np.ndarray) -> tuple[str, float]

Factories for the game / evaluation scripts (module:factory):
    src.models.scratch.predict:load_tr_only    -> weights/tr_cnn.pt     "CNN (sadece Türkçe)"
    src.models.scratch.predict:load_en_to_tr   -> weights/en_tr_cnn.pt  "CNN (İngilizce → Türkçe)"
    src.models.scratch.predict:load_en_pretrained -> weights/en_pretrained.pt (English only, labels up/down/...)
    src.models.scratch.predict:load_kisi4_transfer -> weights/transfer_model_kisi4.pt (Person 4's EN -> TR run)
    src.models.scratch.predict:load_model      -> the game's default model (EN -> TR)
"""
from pathlib import Path

import numpy as np
import torch
import torchaudio

from src.models.scratch.model import KeywordCNN, count_parameters

# Person 1's canonical labels; a checkpoint's own "classes" entry overrides this.
CLASSES = [
    "yukari",
    "asagi",
    "sag",
    "sol",
    "dur",
    "_bilinmeyen_",
    "_sessizlik_",
]

SAMPLE_RATE = 16000
TARGET_SAMPLES = 16000
WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
TR_ONLY_WEIGHTS = WEIGHTS_DIR / "tr_cnn.pt"
EN_TO_TR_WEIGHTS = WEIGHTS_DIR / "en_tr_cnn.pt"
EN_PRETRAINED_WEIGHTS = WEIGHTS_DIR / "en_pretrained.pt"  # stage 1 of transfer: English only
KISI4_TRANSFER_WEIGHTS = WEIGHTS_DIR / "transfer_model_kisi4.pt"  # Person 4's EN -> TR CNN run
WEIGHTS_PATH = EN_TO_TR_WEIGHTS  # used by the module-level predict()

_DEVICE = torch.device("cpu")

_MEL_TRANSFORM = torchaudio.transforms.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=400,
    hop_length=160,
    n_mels=40,
)


def _pad_or_trim(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).flatten()
    if len(audio) < TARGET_SAMPLES:
        audio = np.pad(audio, (0, TARGET_SAMPLES - len(audio)), mode="constant")
    elif len(audio) > TARGET_SAMPLES:
        audio = audio[:TARGET_SAMPLES]
    return audio


def _extract_log_mel(audio: np.ndarray) -> torch.Tensor:
    waveform = torch.from_numpy(audio).unsqueeze(0)  # (1, 16000)
    mel = _MEL_TRANSFORM(waveform)  # (1, 40, 101)
    log_mel = torch.log(mel + 1e-6)
    log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)
    return log_mel.unsqueeze(0)  # (1, 1, 40, 101)


class ScratchCNNModel:
    """Loads one checkpoint written by train.py and exposes predict()."""

    def __init__(self, weights_path: str | Path):
        weights_path = Path(weights_path)
        if not weights_path.exists():
            # never fall back to random weights: that would silently give garbage results
            raise FileNotFoundError(
                f"Model weights not found: {weights_path}\n"
                "Put the checkpoint from train.py there (Person 3)."
            )
        ckpt = torch.load(weights_path, map_location=_DEVICE)
        state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        self.classes = list(ckpt.get("classes", CLASSES)) if isinstance(ckpt, dict) else CLASSES
        channels = int(ckpt.get("channels", 32)) if isinstance(ckpt, dict) else 32
        self.model = KeywordCNN(num_classes=len(self.classes), base_channels=channels)
        self.model.load_state_dict(state)
        self.model.to(_DEVICE)
        self.model.eval()
        self.weights_path = weights_path

    @torch.no_grad()
    def predict(self, audio: np.ndarray) -> tuple[str, float]:
        features = _extract_log_mel(_pad_or_trim(audio)).to(_DEVICE)
        probs = torch.softmax(self.model(features), dim=-1).squeeze(0)
        conf, pred_idx = torch.max(probs, dim=0)
        return self.classes[int(pred_idx)], float(conf)

    def num_parameters(self) -> int:
        return count_parameters(self.model)


def load_tr_only() -> ScratchCNNModel:
    return ScratchCNNModel(TR_ONLY_WEIGHTS)


def load_en_to_tr() -> ScratchCNNModel:
    return ScratchCNNModel(EN_TO_TR_WEIGHTS)


def load_en_pretrained() -> ScratchCNNModel:
    """English-only CNN (input of the EN -> TR fine-tuning); predicts up/down/left/right/stop."""
    return ScratchCNNModel(EN_PRETRAINED_WEIGHTS)


def load_kisi4_transfer() -> ScratchCNNModel:
    """Person 4's EN -> TR CNN (checkpoint without metadata: default classes, 32 channels)."""
    return ScratchCNNModel(KISI4_TRANSFER_WEIGHTS)


def load_model() -> ScratchCNNModel:
    """Default model for the game: English -> Turkish CNN, or the Turkish-only
    CNN while the English -> Turkish weights have not arrived yet."""
    if EN_TO_TR_WEIGHTS.exists():
        return load_en_to_tr()
    print(f"[scratch] {EN_TO_TR_WEIGHTS.name} not found, using {TR_ONLY_WEIGHTS.name}")
    return load_tr_only()


_MODEL: ScratchCNNModel | None = None


def predict(audio: np.ndarray) -> tuple[str, float]:
    """
    Ortak model arayüzü:
    Girdi: 16 kHz, mono, float32, 1 sn (16000 örnek) np.ndarray
    Çıktı: (komut_etiketi, güven_skoru) örn. ("sol", 0.94)
    """
    global _MODEL
    if _MODEL is None:
        _MODEL = ScratchCNNModel(WEIGHTS_PATH)
    return _MODEL.predict(audio)


if __name__ == "__main__":
    import time

    test_audio = np.random.randn(16000).astype(np.float32) * 0.01
    _ = predict(test_audio)

    t0 = time.perf_counter()
    for _ in range(100):
        label, score = predict(test_audio)
    elapsed_ms = (time.perf_counter() - t0) * 1000 / 100

    print(f"Örnek tahmin: ({label!r}, {score:.4f})")
    print(f"Ortalama CPU çıkarım süresi: {elapsed_ms:.2f} ms")


def load_en_to_tr_v3() -> ScratchCNNModel:
    """EN -> TR CNN fine-tuned with Person 1's own recordings (kisi01-03 train, kisi04 val)."""
    return ScratchCNNModel(WEIGHTS_DIR / "en_tr_cnn_v3_kisi1.pt")
