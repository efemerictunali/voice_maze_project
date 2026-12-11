from __future__ import annotations

SAMPLE_RATE: int = 16000
DURATION_SEC: float = 1.0
NUM_SAMPLES: int = int(SAMPLE_RATE * DURATION_SEC)

N_MELS: int = 40
N_FFT: int = 512
WIN_LENGTH: int = 400   # 25 ms @ 16 kHz
HOP_LENGTH: int = 160   # 10 ms @ 16 kHz

TARGET_COMMANDS: tuple[str, ...] = (
    "yukari",
    "asagi",
    "sag",
    "sol",
    "dur",
)

EXTRA_CLASSES: tuple[str, ...] = (
    "_bilinmeyen_",
    "_sessizlik_",
)

ALL_LABELS: tuple[str, ...] = TARGET_COMMANDS + EXTRA_CLASSES

LABEL_TO_IDX: dict[str, int] = {label: idx for idx, label in enumerate(ALL_LABELS)}
IDX_TO_LABEL: dict[int, str] = {idx: label for idx, label in enumerate(ALL_LABELS)}

EN_TO_TR_COMMAND: dict[str, str] = {
    "up": "yukari",
    "down": "asagi",
    "right": "sag",
    "left": "sol",
    "stop": "dur",
}


def label_to_index(label: str) -> int:
    clean = str(label).strip()
    if clean == "saga":
        clean = "sag"
    elif clean == "sola":
        clean = "sol"
    if clean not in LABEL_TO_IDX:
        raise ValueError(f"Unknown label: '{label}'. Expected one of {ALL_LABELS}.")
    return LABEL_TO_IDX[clean]


def index_to_label(index: int) -> str:
    if index not in IDX_TO_LABEL:
        raise ValueError(f"Unknown label index: {index}. Expected 0..{len(ALL_LABELS) - 1}.")
    return IDX_TO_LABEL[index]


if __name__ == "__main__":
    print("ALL_LABELS:", ALL_LABELS)
    print("sol ->", label_to_index("sol"), "->", index_to_label(label_to_index("sol")))