"""Command sources the game can use.

Shared interface (agreed by the team):
    listener.get_command() -> str | None      # None when there is no new command

Optional (NOT part of the required interface, only used for the on-screen
indicator "SOLA – %91"):
    listener.last_prediction -> tuple[str, float] | None
A listener without this attribute still works; the HUD then shows no confidence.
"""
from __future__ import annotations

import queue
import time


class NullListener:
    """No voice input (keyboard-only play)."""

    last_prediction = None

    def get_command(self) -> str | None:
        return None


class QueueListener:
    """Commands pushed from code (tests, keyboard voice simulation)."""

    def __init__(self):
        self._queue: queue.Queue[str] = queue.Queue()
        self.last_prediction: tuple[str, float] | None = None

    def push(self, label: str, confidence: float = 1.0) -> None:
        self.last_prediction = (label, confidence)
        self._queue.put(label)

    def get_command(self) -> str | None:
        try:
            return self._queue.get_nowait()
        except queue.Empty:
            return None


class ScriptedListener:
    """Emits a fixed list of (label, confidence) with a delay between them."""

    def __init__(self, script: list[tuple[str, float]], interval: float = 1.0):
        self._script = list(script)
        self._interval = interval
        self._next = time.monotonic() + interval
        self.last_prediction: tuple[str, float] | None = None

    def get_command(self) -> str | None:
        if not self._script or time.monotonic() < self._next:
            return None
        self._next = time.monotonic() + self._interval
        label, conf = self._script.pop(0)
        self.last_prediction = (label, conf)
        return label
