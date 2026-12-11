"""Command vocabulary shared by the game and the evaluation code.

Labels follow Person 1's canonical list (data/validate_and_standardize_manifest.py):
ASCII labels yukari, asagi, sag, sol, dur, _bilinmeyen_, _sessizlik_.
The spoken words are "yukarı", "aşağı", "sağ", "sol", "dur"; DISPLAY_NAMES holds
how they are written on screen. Aliases (Turkish spelling, English) keep working.
"""
from __future__ import annotations

TARGET_COMMANDS = ["yukari", "asagi", "sag", "sol", "dur"]
UNKNOWN = "_bilinmeyen_"
SILENCE = "_sessizlik_"
ALL_CLASSES = TARGET_COMMANDS + [UNKNOWN, SILENCE]

# canonical label -> game action
COMMAND_TO_ACTION = {
    "yukari": "up",
    "asagi": "down",
    "sag": "right",
    "sol": "left",
    "dur": "stop",
}
# how each label is written on screen
DISPLAY_NAMES = {
    "yukari": "YUKARI",
    "asagi": "AŞAĞI",
    "sag": "SAĞ",
    "sol": "SOL",
    "dur": "DUR",
    UNKNOWN: "?",
    SILENCE: "…",
}
ACTION_TO_COMMAND = {a: c for c, a in COMMAND_TO_ACTION.items()}

# alternative spellings / English labels (e.g. the English AST model) -> action
WORD_TO_ACTION = {
    "yukarı": "up", "yukari": "up", "up": "up",
    "aşağı": "down", "asagi": "down", "down": "down",
    "sağa": "right", "saga": "right", "sağ": "right", "sag": "right", "right": "right",
    "sola": "left", "sol": "left", "left": "left",
    "dur": "stop", "stop": "stop",
}
SPECIAL_ALIASES = {
    "_unknown_": UNKNOWN, "unknown": UNKNOWN, "bilinmeyen": UNKNOWN,
    "_silence_": SILENCE, "silence": SILENCE, "sessizlik": SILENCE,
    "_background_noise_": SILENCE,
}


def tr_lower(text: str) -> str:
    return text.replace("I", "ı").replace("İ", "i").lower()


def tr_upper(text: str) -> str:
    return text.replace("i", "İ").replace("ı", "I").upper()


def normalize_label(raw) -> str:
    """Map any model output label to one of ALL_CLASSES."""
    if raw is None:
        return SILENCE
    key = tr_lower(str(raw).strip())
    if key in ALL_CLASSES:
        return key
    if key in WORD_TO_ACTION and WORD_TO_ACTION[key] in ACTION_TO_COMMAND:
        return ACTION_TO_COMMAND[WORD_TO_ACTION[key]]
    if key in SPECIAL_ALIASES:
        return SPECIAL_ALIASES[key]
    return UNKNOWN


def display_name(raw) -> str:
    """Screen text of any label: 'asagi' -> 'AŞAĞI', 'left' -> 'SOL'."""
    label = normalize_label(raw)
    return DISPLAY_NAMES.get(label, tr_upper(label))


def label_to_action(raw) -> str | None:
    """'sola' -> 'left', 'dur' -> 'stop', non-commands -> None."""
    return COMMAND_TO_ACTION.get(normalize_label(raw))
