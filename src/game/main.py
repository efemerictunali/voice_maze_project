"""Entry point.

Run from the repo root:
    python -m src.game.main                                  # keyboard only
    python -m src.game.main --model src.eval.dummy_models:RandomModel --mic
    python -m src.game.main --model <module:factory> --mic   # e.g. Person 4's AST
    python -m src.game.main --model <module:factory> --listener src.audio.live_listener:create_listener  # Person 2
    python -m src.game.main --seed 7 --difficulty 2 --player Ayse --mode klavye   # user test
"""
from __future__ import annotations

import argparse

from .game import MazeGame
from .commands import TARGET_COMMANDS, normalize_label
from .listeners import NullListener
from .model_loader import load_object


def parse_args():
    p = argparse.ArgumentParser(description="Sesle kontrol edilen labirent")
    p.add_argument("--difficulty", type=int, choices=[1, 2, 3], default=2)
    p.add_argument("--seed", type=int, default=None, help="same seed = same maze (user test)")
    p.add_argument("--player", default="anonim")
    p.add_argument("--mode", default=None, help="label written to the log: ses / klavye")
    p.add_argument("--model", default=None, help="module:factory returning an object with predict(audio)")
    p.add_argument("--mic", action="store_true", help="use the temporary SimpleMicListener with --model")
    p.add_argument("--listener", default=None,
                   help="module:factory returning a started object with get_command(); "
                        "called as factory(model) when --model is given, else factory()")
    p.add_argument("--threshold", type=float, default=None,
                   help="confidence threshold (default: 0.7, or the listener's own threshold)")
    p.add_argument("--class-threshold", action="append", default=None, metavar="CMD=VALUE",
                   help="per-command threshold, repeatable (default: sol=0.5); "
                        "e.g. --class-threshold sol=0.45 --class-threshold dur=0.6")
    p.add_argument("--energy", type=float, default=0.02, help="RMS threshold of the temporary mic listener")
    p.add_argument("--save-clips", default=None, help="dir to save every 1 s clip the mic listener classifies")
    p.add_argument("--latency-log", default=None, help="CSV for end-to-end latency of the mic listener")
    p.add_argument("--log", default="results/user_test.csv")
    p.add_argument("--no-junction-stop", action="store_true", help="slide until a wall, ignore junctions")
    return p.parse_args()


# "sol" has only 41 Turkish training samples, so its confidence stays lower than
# the other commands even when it is right (test-set precision 1.00).
DEFAULT_CLASS_THRESHOLDS = {"sol": 0.5}


def parse_class_thresholds(items: list[str] | None) -> dict[str, float]:
    """['sol=0.5', 'dur=0.6'] -> {'sol': 0.5, 'dur': 0.6}; None -> defaults."""
    if items is None:
        return dict(DEFAULT_CLASS_THRESHOLDS)
    out: dict[str, float] = {}
    for item in items:
        if item.lower() == "none":
            continue  # --class-threshold none disables the defaults
        cmd, _, value = item.partition("=")
        canonical = normalize_label(cmd)
        if canonical not in TARGET_COMMANDS or not value:
            raise SystemExit(f"--class-threshold: expected CMD=VALUE with CMD in {TARGET_COMMANDS}, got {item!r}")
        out[canonical] = float(value)
    return out


def main():
    args = parse_args()
    listener = NullListener()
    stopper = None
    threshold = args.threshold if args.threshold is not None else 0.7
    class_thresholds = parse_class_thresholds(args.class_threshold)
    if args.listener:
        import importlib

        module_name, attr = args.listener.split(":", 1)
        factory = getattr(importlib.import_module(module_name), attr)
        listener = factory(load_object(args.model)) if args.model else factory()
        stopper = getattr(listener, "stop", None)
        # one threshold for both the listener and the on-screen bar
        if hasattr(listener, "confidence_threshold"):
            if args.threshold is not None:
                listener.confidence_threshold = args.threshold
            threshold = listener.confidence_threshold
    elif args.model:
        model = load_object(args.model)
        if args.mic:
            from .simple_mic_listener import SimpleMicListener

            listener = SimpleMicListener(
                model,
                confidence_threshold=threshold,
                energy_threshold=args.energy,
                save_dir=args.save_clips,
                latency_log=args.latency_log,
                class_thresholds=class_thresholds,
            ).start()
            stopper = listener.stop
    mode = args.mode or ("klavye" if isinstance(listener, NullListener) else "ses")
    game = MazeGame(
        listener,
        difficulty=args.difficulty,
        seed=args.seed,
        player=args.player,
        mode=mode,
        threshold=threshold,
        class_thresholds=class_thresholds,
        log_path=args.log,
        stop_at_junctions=not args.no_junction_stop,
    )
    try:
        game.run()
    finally:
        if stopper:
            stopper()


if __name__ == "__main__":
    main()
