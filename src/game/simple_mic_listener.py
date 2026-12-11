"""TEMPORARY microphone listener for Day 1 (energy threshold instead of VAD).

It will be replaced by Person 2's src/audio/live_listener.py, which uses
Silero VAD. It follows the same interface:
    listener.get_command() -> str | None
and additionally exposes listener.last_prediction = (label, confidence).

How it works: audio arrives in 100 ms blocks. When a block is louder than
`energy_threshold`, it records 0.3 s pre-roll + 1.0 s after the onset
(1.3 s), picks the 1 s window (16000 samples) with the highest energy so the
word is centred and not clipped, calls model.predict(audio), and queues the
label if confidence >= `confidence_threshold`.

With save_dir set, every classified clip is written as
<save_dir>/<nnnn>_<label>_<conf>.wav for debugging.

With latency_log set, one CSV row per classified clip is appended:
    capture_ms : onset block arrived -> 1.3 s capture complete
    predict_ms : model.predict() duration
    queue_ms   : prediction ready -> game took the command (get_command)
    total_ms   : onset -> game took the command (the object moves in that frame)
The onset is the arrival time of the first loud 100 ms block, so the real
start of the word can be up to ~100 ms earlier.
"""
from __future__ import annotations

import collections
import os
import queue
import threading
import time
from datetime import datetime

import numpy as np

from .commands import label_to_action, normalize_label
from .results_log import append_result

SAMPLE_RATE = 16000
NUM_SAMPLES = 16000
BLOCK = 1600  # 100 ms
PREROLL_BLOCKS = 3  # 0.3 s before the onset
CAPTURE_SAMPLES = PREROLL_BLOCKS * BLOCK + NUM_SAMPLES  # 1.3 s
WINDOW_HOP = 160  # 10 ms search step for the best 1 s window


def best_window(audio: np.ndarray, n: int = NUM_SAMPLES, hop: int = WINDOW_HOP) -> np.ndarray:
    """Return the n-sample window of `audio` with the highest energy."""
    if len(audio) <= n:
        return np.pad(audio, (0, n - len(audio)))
    energy = np.concatenate([[0.0], np.cumsum(audio.astype(np.float64) ** 2)])
    starts = np.arange(0, len(audio) - n + 1, hop)
    sums = energy[starts + n] - energy[starts]
    start = int(starts[int(np.argmax(sums))])
    return audio[start:start + n]


class SimpleMicListener:
    def threshold_for(self, label: str) -> float:
        return self.class_thresholds.get(normalize_label(label), self.confidence_threshold)

    def __init__(
        self,
        model,
        confidence_threshold: float = 0.7,
        energy_threshold: float = 0.02,
        cooldown_sec: float = 0.3,
        device=None,
        verbose: bool = True,
        save_dir: str | None = None,
        latency_log: str | None = None,
        class_thresholds: dict[str, float] | None = None,
    ):
        self.model = model
        self.confidence_threshold = confidence_threshold
        # per-command overrides, e.g. {"sol": 0.5}: "sol" has few training samples
        self.class_thresholds = dict(class_thresholds or {})
        self.energy_threshold = energy_threshold
        self.cooldown_blocks = int(round(cooldown_sec * SAMPLE_RATE / BLOCK))
        self.device = device
        self.verbose = verbose
        self.save_dir = save_dir
        self.latency_log = latency_log
        self._clip_index = 0
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        self.last_prediction: tuple[str, float] | None = None
        # items: (label, conf, t_onset, t_captured, t_predicted)
        self._commands: queue.Queue[tuple] = queue.Queue()
        # items: (arrival_time, block)
        self._blocks: queue.Queue[tuple[float, np.ndarray]] = queue.Queue()
        self._stop = threading.Event()
        self._stream = None
        self._worker = None

    # ---------------------------------------------------------------- public
    def start(self) -> "SimpleMicListener":
        import sounddevice as sd

        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=BLOCK,
            device=self.device, callback=self._callback,
        )
        self._stream.start()
        self._start_worker()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()

    def get_command(self) -> str | None:
        try:
            label, conf, t_onset, t_captured, t_predicted = self._commands.get_nowait()
        except queue.Empty:
            return None
        self._log_latency(label, conf, True, t_onset, t_captured, t_predicted, time.monotonic())
        return label

    # --------------------------------------------------------------- private
    def _start_worker(self) -> None:
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def _callback(self, indata, frames, time_info, status) -> None:
        self._blocks.put((time.monotonic(), indata[:, 0].copy()))

    def _run(self) -> None:
        preroll = collections.deque(maxlen=PREROLL_BLOCKS)
        segment: list[np.ndarray] = []
        cooldown = 0
        t_onset = 0.0
        while not self._stop.is_set():
            try:
                t_block, block = self._blocks.get(timeout=0.2)
            except queue.Empty:
                continue
            if cooldown > 0:
                cooldown -= 1
                preroll.append(block)
                continue
            if segment:
                segment.append(block)
                if sum(len(b) for b in segment) >= CAPTURE_SAMPLES:
                    audio = best_window(np.concatenate(segment)).astype(np.float32)
                    segment = []
                    preroll.clear()
                    self._classify(audio, t_onset, t_block)
                    cooldown = self.cooldown_blocks
                continue
            rms = float(np.sqrt(np.mean(block ** 2)))
            if rms >= self.energy_threshold:
                segment = list(preroll) + [block]
                t_onset = t_block
            else:
                preroll.append(block)

    def _classify(self, audio: np.ndarray, t_onset: float = 0.0, t_captured: float = 0.0) -> None:
        try:
            label, conf = self.model.predict(audio)
            t_predicted = time.monotonic()
        except Exception as exc:  # keep the game running if the model fails
            print(f"[mic] predict error: {exc!r}")
            return
        conf = float(conf)
        self.last_prediction = (label, conf)
        accepted = conf >= self.threshold_for(label) and label_to_action(label) is not None
        if self.verbose:
            print(f"[mic] {label:>12s}  {conf:.2f}  {'OK' if accepted else 'rejected'}")
        if self.save_dir:
            import soundfile as sf

            self._clip_index += 1
            name = f"{self._clip_index:04d}_{label}_{conf:.2f}.wav"
            sf.write(os.path.join(self.save_dir, name), audio, SAMPLE_RATE)
        if accepted:
            self._commands.put((label, conf, t_onset, t_captured, t_predicted))
        else:
            self._log_latency(label, conf, False, t_onset, t_captured, t_predicted, None)

    def _log_latency(self, label, conf, accepted, t_onset, t_captured, t_predicted, t_consumed) -> None:
        if not self.latency_log:
            return
        ms = lambda a, b: round((b - a) * 1000.0, 1)
        append_result(self.latency_log, {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "label": label,
            "confidence": round(conf, 4),
            "accepted": accepted,
            "capture_ms": ms(t_onset, t_captured),
            "predict_ms": ms(t_captured, t_predicted),
            "queue_ms": ms(t_predicted, t_consumed) if t_consumed is not None else "",
            "total_ms": ms(t_onset, t_consumed) if t_consumed is not None else "",
        })
