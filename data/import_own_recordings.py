"""Import our own recordings (e.g. WhatsApp voice notes) into the project.

Input: one folder per speaker, e.g. ~/Desktop/kisi_07/*.ogg (any format soundfile
reads: ogg/opus, wav, flac, mp3). Each file holds ONE command word.

For every file:
  * decode -> mono -> 16 kHz float32
  * centre the word in a 1 s window (16000 samples, pad if shorter)
  * peak-normalise to 0.9 (some phones clip at 1.0)
  * label: from the file name if it contains a command (e.g. "sol_1.ogg"),
    otherwise suggested by the current CNN; suggestions under --min-conf are
    skipped and listed so a human can rename the file and run again
  * write data/processed/own_recordings/<speaker>/<label>_<n>.wav

Writes data/manifest_own.csv (path, label, speaker_id, source, split) and
data/manifest_tr_combined.csv = manifest_tr_public.csv + own train rows,
own rows repeated --repeat times (oversampling; train.py augments each copy
with a random time shift and noise, so copies are not identical).

Run from the repo root:
    python data/import_own_recordings.py ~/Desktop/kisi_07 ~/Desktop/kisi_08 --split train
"""
from __future__ import annotations

import argparse
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.game.commands import ALL_CLASSES, TARGET_COMMANDS, normalize_label  # noqa: E402
from src.game.simple_mic_listener import best_window  # noqa: E402

SR = 16000
OUT_DIR = Path("data/processed/own_recordings")
OWN_MANIFEST = Path("data/manifest_own.csv")
PUBLIC_MANIFEST = Path("data/manifest_tr_public.csv")
COMBINED_MANIFEST = Path("data/manifest_tr_combined.csv")
AUDIO_EXT = {".ogg", ".opus", ".wav", ".flac", ".mp3", ".m4a"}


def to_16k_1s(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SR:
        audio = resample_poly(audio, SR, sr).astype(np.float32)
    if len(audio) < SR:
        pad = SR - len(audio)
        audio = np.pad(audio, (pad // 2, pad - pad // 2))
    else:
        audio = best_window(audio, SR)  # 1 s window with the most energy
    peak = float(np.abs(audio).max())
    if peak > 0:
        audio = audio * (0.9 / peak)
    return audio.astype(np.float32)


def label_from_name(name: str) -> str | None:
    stem = unicodedata.normalize("NFC", Path(name).stem).lower()
    for token in stem.replace("-", "_").replace(" ", "_").split("_"):
        # normalize_label maps ANY unknown word to _bilinmeyen_, so only accept
        # tokens that are a command word (or an explicit class name) themselves
        label = normalize_label(token)
        if label in TARGET_COMMANDS or token in ALL_CLASSES:
            return label
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+", help="one folder per speaker; folder name = speaker_id")
    p.add_argument("--split", default="train", choices=["train", "val", "test"])
    p.add_argument("--source", default="own_whatsapp")
    p.add_argument("--min-conf", type=float, default=0.7, help="min CNN confidence for auto labels")
    p.add_argument("--repeat", type=int, default=5, help="copies of each own train row in the combined manifest")
    args = p.parse_args()

    from src.models.scratch.predict import load_model

    model = load_model()
    rows, skipped = [], []
    for folder in map(Path, args.folders):
        speaker = folder.name
        files = sorted(f for f in folder.iterdir() if f.suffix.lower() in AUDIO_EXT)
        counter: dict[str, int] = {}
        for f in files:
            audio = to_16k_1s(f)
            label = label_from_name(f.name)
            how = "file name"
            if label is None:
                label, conf = model.predict(audio)
                how = f"CNN {conf:.2f}"
                if conf < args.min_conf or label not in ALL_CLASSES:
                    skipped.append(f"{f}  (CNN: {label} {conf:.2f})")
                    continue
            counter[label] = counter.get(label, 0) + 1
            out = OUT_DIR / speaker / f"{label}_{counter[label]}.wav"
            out.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out), audio, SR, subtype="PCM_16")
            rows.append({"path": out.as_posix(), "label": label, "speaker_id": speaker,
                         "source": args.source, "split": args.split})
            print(f"{speaker:10s} {f.name[:40]:40s} -> {label:12s} ({how})")

    new = pd.DataFrame(rows, columns=["path", "label", "speaker_id", "source", "split"])
    if OWN_MANIFEST.exists():  # replace rows of re-imported speakers, keep the rest
        old = pd.read_csv(OWN_MANIFEST)
        new = pd.concat([old[~old.speaker_id.isin(new.speaker_id)], new], ignore_index=True)
    new.to_csv(OWN_MANIFEST, index=False)

    public = pd.read_csv(PUBLIC_MANIFEST)
    own_train = new[new.split == "train"]
    own_rest = new[new.split != "train"]
    combined = pd.concat([public] + [own_train] * args.repeat + [own_rest], ignore_index=True)
    combined.to_csv(COMBINED_MANIFEST, index=False)

    print(f"\n{len(rows)} clips imported -> {OWN_MANIFEST} ({len(new)} rows total)")
    print(new.groupby(["split", "label"]).size().to_string())
    print(f"{COMBINED_MANIFEST}: {len(combined)} rows (own train rows x{args.repeat})")
    if skipped:
        print("\nSKIPPED (put the word in the file name, e.g. sol_1.ogg, and run again):")
        print("\n".join("  " + s for s in skipped))


if __name__ == "__main__":
    main()
