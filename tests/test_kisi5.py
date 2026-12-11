"""Tests for the game logic and the evaluation pipeline (Person 5).

    python -m pytest tests -q
"""
from __future__ import annotations

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pandas as pd
import soundfile as sf

from src.eval.evaluate import evaluate
from src.eval.audio_io import load_audio, read_manifest
from src.eval.noise_eval import mix_at_snr
from src.eval.results_table import build_table, to_markdown
from src.game.commands import TARGET_COMMANDS, display_name, label_to_action, normalize_label, tr_upper
from src.game.maze import Maze, OPPOSITE
from src.game.state import GameState


# ---------------------------------------------------------------- maze
def test_maze_is_perfect_and_solvable():
    for size in [(5, 5), (8, 8), (12, 12)]:
        for seed in range(20):
            m = Maze(*size, seed=seed)
            edges = sum(len(m.open_dirs[r][c]) for r in range(m.rows) for c in range(m.cols)) // 2
            assert edges == m.rows * m.cols - 1  # spanning tree
            path = m.shortest_path()
            assert path[0] == m.start and path[-1] == m.exit
            for r in range(m.rows):  # walls are symmetric
                for c in range(m.cols):
                    for d in m.open_dirs[r][c]:
                        nr, nc = m.neighbor((r, c), d)
                        assert OPPOSITE[d] in m.open_dirs[nr][nc]


def test_same_seed_same_maze():
    assert Maze(8, 8, seed=3).open_dirs == Maze(8, 8, seed=3).open_dirs


# ---------------------------------------------------------------- commands
def test_label_mapping():
    assert label_to_action("sol") == "left"
    assert label_to_action("sola") == "left"  # old spelling still works
    assert normalize_label("aşağı") == "asagi" and normalize_label("sağa") == "sag"
    assert display_name("asagi") == "AŞAĞI" and display_name("right") == "SAĞ"
    assert label_to_action("left") == "left"  # English AST
    assert label_to_action("SAĞ") == "right"
    assert label_to_action("_bilinmeyen_") is None
    assert normalize_label("marvin") == "_bilinmeyen_"
    assert normalize_label("_silence_") == "_sessizlik_"
    assert tr_upper("yukarı") == "YUKARI"


# ---------------------------------------------------------------- game logic
def test_follow_shortest_path_wins_with_keyboard():
    m = Maze(8, 8, seed=1)
    st = GameState(m)
    path = m.shortest_path()
    for a, b in zip(path, path[1:]):
        action = next(d for d in m.open_dirs[a[0]][a[1]] if m.neighbor(a, d) == b)
        assert st.apply_action(action, 1.0, slide=False) == "moved"
    assert st.won and st.steps == len(path) - 1 and st.wall_hits == 0


def test_wall_hit_and_slide():
    m = Maze(12, 12, seed=5)
    st = GameState(m, stop_at_junctions=False)
    blocked = next(d for d in ["up", "left"] if not m.can_move(m.start, d))
    assert st.apply_action(blocked, 0.0, slide=True) == "blocked"
    assert st.wall_hits == 1
    d = next(iter(m.openings(m.start)))
    st.apply_action(d, 1.0, slide=True)
    t = 1.0
    for _ in range(50):
        t += 1.0
        st.update(t)
    # slid until a wall (or the exit)
    assert st.moving is None
    assert st.won or not m.can_move(st.pos, d)


def test_game_smoke_headless(tmp_path):
    from src.game.game import MazeGame
    from src.game.listeners import QueueListener

    listener = QueueListener()
    game = MazeGame(listener, difficulty=1, seed=2, log_path=str(tmp_path / "log.csv"))
    listener.push("sol", 0.91)
    for _ in range(5):
        game.step()
    assert game.heard[0] == "sol" and abs(game.heard[1] - 0.91) < 1e-9
    # force a win and check the log is written
    path = game.maze.shortest_path()
    for a, b in zip(path, path[1:]):
        action = next(d for d in game.maze.open_dirs[a[0]][a[1]] if game.maze.neighbor(a, d) == b)
        game.state.apply_action(action, 10.0, slide=False)
    game.step()
    log = pd.read_csv(tmp_path / "log.csv")
    assert len(log) == 1 and log["steps"].iloc[0] == len(path) - 1


# ---------------------------------------------------------------- evaluation
FREQS = {c: 300 + 150 * i for i, c in enumerate(TARGET_COMMANDS)}


class ToneModel:
    """Decodes the sine frequency used to synthesize the test clips."""

    def predict(self, audio):
        spec = np.abs(np.fft.rfft(audio))
        f = np.argmax(spec) * 16000 / len(audio)
        label = min(FREQS, key=lambda c: abs(FREQS[c] - f))
        return label, 0.99


def make_manifest(tmp_path) -> str:
    rows = []
    t = np.arange(16000) / 16000
    for c, f in FREQS.items():
        for k in range(3):
            n = 12000 if k == 0 else 16000  # one short clip -> padding
            path = tmp_path / f"{c}_{k}.wav"
            sf.write(path, (0.3 * np.sin(2 * np.pi * f * t[:n])).astype(np.float32), 16000)
            rows.append({"path": path.name, "label": c, "speaker_id": f"s{k}", "source": "own", "split": "test"})
    rows.append({"path": "unused.wav", "label": "sol", "speaker_id": "x", "source": "own", "split": "train"})
    csv = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    return str(csv)


def test_evaluate_pipeline(tmp_path):
    df = read_manifest(make_manifest(tmp_path), "test")
    assert len(df) == 15
    assert load_audio(df["path"][0]).shape == (16000,)
    out = tmp_path / "results"
    r = evaluate(ToneModel(), df, "CNN (sadece Türkçe)", str(out))
    assert r["accuracy"] == 1.0 and r["macro_f1"] == 1.0
    assert (out / "eval_cnn_sadece_turkce_cm.png").exists()
    table = build_table(str(out))
    assert "CNN (sadece Türkçe)" in to_markdown(table)


def test_mix_at_snr():
    rng = np.random.default_rng(0)
    clean = (0.1 * np.sin(np.linspace(0, 200, 16000))).astype(np.float32)
    mixed = mix_at_snr(clean, 10.0, rng, [])
    noise = mixed - clean
    snr = 10 * np.log10(np.mean(clean ** 2) / np.mean(noise ** 2))
    assert abs(snr - 10.0) < 0.1


def test_best_window_centres_word():
    from src.game.simple_mic_listener import best_window

    audio = np.zeros(20800, dtype=np.float32)
    audio[14000:19000] = 0.5  # loud "word" near the end of the 1.3 s capture
    win = best_window(audio)
    assert win.shape == (16000,)
    assert np.sum(win ** 2) == np.sum(audio ** 2)  # the whole word is inside


def test_mic_listener_latency_log(tmp_path):
    import time as _time

    from src.eval.dummy_models import ConstantModel
    from src.game.simple_mic_listener import BLOCK, SimpleMicListener

    log = tmp_path / "lat.csv"
    listener = SimpleMicListener(ConstantModel("sol"), verbose=False, latency_log=str(log))
    listener._start_worker()
    quiet = np.zeros(BLOCK, dtype=np.float32)
    loud = np.full(BLOCK, 0.1, dtype=np.float32)
    t0 = _time.monotonic()
    for i, block in enumerate([quiet] * 3 + [loud] * 5 + [quiet] * 12):
        listener._blocks.put((t0 + i * 0.1, block))
    deadline = _time.monotonic() + 3
    cmd = None
    while cmd is None and _time.monotonic() < deadline:
        cmd = listener.get_command()
        _time.sleep(0.01)
    listener._stop.set()
    assert cmd == "sol"
    row = pd.read_csv(log).iloc[0]
    assert bool(row["accepted"]) and abs(row["capture_ms"] - 900.0) < 1.0  # onset block + 9 more blocks


def test_class_thresholds():
    from src.game.main import parse_class_thresholds
    from src.game.simple_mic_listener import SimpleMicListener

    assert parse_class_thresholds(None) == {"sol": 0.5}
    assert parse_class_thresholds(["sola=0.4", "dur=0.6"]) == {"sol": 0.4, "dur": 0.6}
    assert parse_class_thresholds(["none"]) == {}
    lst = SimpleMicListener(model=None, confidence_threshold=0.7, class_thresholds={"sol": 0.5})
    assert lst.threshold_for("sol") == 0.5
    assert lst.threshold_for("sola") == 0.5
    assert lst.threshold_for("sag") == 0.7
