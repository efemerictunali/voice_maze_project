from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from collections import deque
from dataclasses import dataclass
import queue
import threading
import time
from typing import Any, Callable

import numpy as np
import sounddevice as sd

from src.audio.features import fix_length_1s
from src.audio.labels import NUM_SAMPLES, SAMPLE_RATE, TARGET_COMMANDS


PredictFn = Callable[[np.ndarray], tuple[str, float]]


@dataclass(frozen=True)
class CommandEvent:
    command: str
    confidence: float
    timestamp: float
    latency_ms: float


def _default_dummy_predict(audio_1s: np.ndarray) -> tuple[str, float]:
    return "_bilinmeyen_", 0.0


def _rms_energy(audio_1s: np.ndarray) -> float:
    if audio_1s.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio_1s, dtype=np.float32))))


class LiveVoiceListener:
    """Real-time microphone listener emitting deduplicated Turkish maze commands."""

    def __init__(
        self,
        model: Any | None = None,
        predict_fn: PredictFn | None = None,
        sample_rate: int = SAMPLE_RATE,
        window_samples: int = NUM_SAMPLES,
        hop_sec: float = 0.2,
        energy_threshold: float = 0.015,
        confidence_threshold: float = 0.75,
        cooldown_sec: float = 1.0,
        device: int | str | None = None,
    ) -> None:
        self.model = model
        if predict_fn is not None:
            self.predict_fn: PredictFn = predict_fn
        elif model is not None and hasattr(model, "predict"):
            self.predict_fn = model.predict
        elif callable(model):
            self.predict_fn = model
        else:
            self.predict_fn = _default_dummy_predict

        self.sample_rate = int(sample_rate)
        self.window_samples = int(window_samples)
        self.hop_sec = float(hop_sec)
        self.energy_threshold = float(energy_threshold)
        self.confidence_threshold = float(confidence_threshold)
        self.cooldown_sec = float(cooldown_sec)
        self.device = device

        self._ring_buffer: deque[float] = deque(maxlen=self.window_samples)
        self._buffer_lock = threading.Lock()
        self._command_queue: queue.Queue[CommandEvent] = queue.Queue()

        self._stream: sd.InputStream | None = None
        self._worker_thread: threading.Thread | None = None
        self._stop_event = threading.Event()

        self._last_trigger_time: float = -1e9
        self._last_triggered_cmd: str | None = None
        self.last_prediction: tuple[str, float] = ("_sessizlik_", 0.0)

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        mono = indata[:, 0] if indata.ndim > 1 else indata
        samples = np.asarray(mono, dtype=np.float32).reshape(-1)
        with self._buffer_lock:
            self._ring_buffer.extend(samples.tolist())

    def _snapshot_window(self) -> np.ndarray | None:
        with self._buffer_lock:
            if len(self._ring_buffer) < self.window_samples:
                return None
            return np.asarray(self._ring_buffer, dtype=np.float32)

    def evaluate_window(self, audio_window: np.ndarray) -> CommandEvent | None:
        """Run energy check and raw-audio model prediction on a 1s audio window."""
        t0 = time.perf_counter()
        fixed_audio = fix_length_1s(audio_window, num_samples=self.window_samples)

        if _rms_energy(fixed_audio) < self.energy_threshold:
            self.last_prediction = ("_sessizlik_", 1.0)
            return None

        raw_label, confidence = self.predict_fn(fixed_audio)
        label = str(raw_label).strip()
        if label == "saga":
            label = "sag"
        elif label == "sola":
            label = "sol"
        conf = float(confidence)
        self.last_prediction = (label, conf)

        if label not in TARGET_COMMANDS:
            return None
        if conf < self.confidence_threshold:
            return None

        now = time.monotonic()
        if (
            label == self._last_triggered_cmd
            and (now - self._last_trigger_time) < self.cooldown_sec
        ):
            return None

        self._last_triggered_cmd = label
        self._last_trigger_time = now
        with self._buffer_lock:
            self._ring_buffer.clear()

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return CommandEvent(
            command=label,
            confidence=conf,
            timestamp=now,
            latency_ms=latency_ms,
        )

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            window = self._snapshot_window()
            if window is not None:
                event = self.evaluate_window(window)
                if event is not None:
                    self._command_queue.put(event)
            self._stop_event.wait(self.hop_sec)

    def start(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        with self._buffer_lock:
            self._ring_buffer.clear()

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            callback=self._audio_callback,
            device=self.device,
        )
        self._stream.start()
        self._worker_thread = threading.Thread(
            target=self._run_loop,
            name="LiveVoiceListenerThread",
            daemon=True,
        )
        self._worker_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=1.5)
            self._worker_thread = None

    def get_command_event(
        self, block: bool = False, timeout: float | None = None
    ) -> CommandEvent | None:
        try:
            return self._command_queue.get(block=block, timeout=timeout)
        except queue.Empty:
            return None

    def get_command(self) -> str | None:
        event = self.get_command_event(block=False)
        return event.command if event is not None else None

    def record_push_to_talk(self, duration_sec: float = 1.0) -> np.ndarray:
        n_samples = int(round(self.sample_rate * duration_sec))
        recording = sd.rec(
            n_samples,
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            device=self.device,
        )
        sd.wait()
        return fix_length_1s(recording[:, 0], num_samples=self.window_samples)


def create_listener(model: Any) -> LiveVoiceListener:
    """Factory function for the game loop to instantiate and start the listener."""
    listener = LiveVoiceListener(model=model)
    listener.start()
    return listener


if __name__ == "__main__":
    t = np.linspace(0.0, 1.0, NUM_SAMPLES, endpoint=False, dtype=np.float32)
    tone = 0.25 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)

    class _MockModel:
        def predict(self, audio: np.ndarray) -> tuple[str, float]:
            assert audio.shape == (NUM_SAMPLES,), f"Expected (16000,), got {audio.shape}"
            return "sol", 0.91

    listener = LiveVoiceListener(model=_MockModel(), cooldown_sec=1.0)
    ev1 = listener.evaluate_window(tone)
    ev2 = listener.evaluate_window(tone)
    print("Event 1:", ev1)
    print("last_prediction:", listener.last_prediction)
    print("Event 2 (deduped):", ev2)