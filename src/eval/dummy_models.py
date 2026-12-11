"""Placeholder models with the shared interface, for testing the pipeline
before the real models (Person 3 / Person 4) are ready."""
from __future__ import annotations

import random

import numpy as np

from src.game.commands import ALL_CLASSES, TARGET_COMMANDS


class RandomModel:
    """Random command with random confidence. Useful to test the mic + game loop."""

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def predict(self, audio: np.ndarray) -> tuple[str, float]:
        return self.rng.choice(TARGET_COMMANDS), self.rng.uniform(0.4, 1.0)

    def num_parameters(self) -> int:
        return 0


class ConstantModel:
    def __init__(self, label: str = ALL_CLASSES[0]):
        self.label = label

    def predict(self, audio: np.ndarray) -> tuple[str, float]:
        return self.label, 1.0
