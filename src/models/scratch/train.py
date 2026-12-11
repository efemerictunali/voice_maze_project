import argparse
from pathlib import Path
import random
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchaudio

from src.models.scratch.model import KeywordCNN

# Person 1's canonical labels (data/validate_and_standardize_manifest.py).
# manifest_en.csv is ALREADY mapped to these labels (up -> yukari ...), so the
# English pre-training and the Turkish fine-tuning use the same 7 classes.
CANONICAL_CLASSES = ["yukari", "asagi", "sag", "sol", "dur", "_bilinmeyen_", "_sessizlik_"]
EN_CLASSES = CANONICAL_CLASSES
TR_CLASSES = CANONICAL_CLASSES

SAMPLE_RATE = 16000
TARGET_SAMPLES = 16000


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ManifestSpeechDataset(Dataset):
    def __init__(self, manifest_csv: str, split: str, classes: list[str], augment: bool = False):
        df = pd.read_csv(manifest_csv)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.label_to_idx = {c: i for i, c in enumerate(classes)}
        unknown_labels = set(self.df["label"]) - set(self.label_to_idx)
        if unknown_labels:
            raise ValueError(f"{manifest_csv} [{split}] has labels not in the class list: {sorted(unknown_labels)}")
        if len(self.df) == 0:
            raise ValueError(f"{manifest_csv} has no rows with split == {split!r}")
        print(f"[{split}] {len(self.df)} samples: {self.df['label'].value_counts().to_dict()}")
        self.augment = augment

        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_fft=400,
            hop_length=160,
            n_mels=40,
        )
        self.freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param=6)
        self.time_mask = torchaudio.transforms.TimeMasking(time_mask_param=15)

    def __len__(self) -> int:
        return len(self.df)

    def _load_audio(self, path: str, label: str) -> torch.Tensor:
        if label in ("_silence_", "_sessizlik_") and (not path or path == "NONE" or not Path(path).exists()):
            return torch.randn(1, TARGET_SAMPLES) * 0.002

        # soundfile instead of torchaudio.load: new torchaudio versions need torchcodec for load()
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        waveform = torch.from_numpy(data.mean(axis=1)).unsqueeze(0)  # mono (1, N)
        if sr != SAMPLE_RATE:
            waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)

        num_samples = waveform.shape[1]
        if num_samples < TARGET_SAMPLES:
            waveform = torch.nn.functional.pad(waveform, (0, TARGET_SAMPLES - num_samples))
        elif num_samples > TARGET_SAMPLES:
            start = random.randint(0, num_samples - TARGET_SAMPLES) if self.augment else (num_samples - TARGET_SAMPLES) // 2
            waveform = waveform[:, start : start + TARGET_SAMPLES]

        if self.augment:
            gain = random.uniform(0.8, 1.2)
            waveform = waveform * gain
            if random.random() < 0.5:
                waveform = waveform + torch.randn_like(waveform) * random.uniform(0.001, 0.01)

        return waveform

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        label_str = row["label"]
        waveform = self._load_audio(str(row["path"]), label_str)

        mel = self.mel_transform(waveform)
        log_mel = torch.log(mel + 1e-6)
        log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)

        if self.augment:
            log_mel = self.freq_mask(log_mel)
            log_mel = self.time_mask(log_mel)

        return log_mel, self.label_to_idx[label_str]


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * y.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def compute_class_weights(ds: "ManifestSpeechDataset", classes: list[str], mode: str) -> torch.Tensor:
    """Loss weights against class imbalance (e.g. 'sol' has 41 samples, 'sag' 752).

    none: all 1.  sqrt: (max_count / count) ** 0.5 (mild, default).  full: max_count / count.
    Classes without training samples get weight 1 (they never appear in a batch).
    """
    counts = ds.df["label"].value_counts()
    n = torch.tensor([float(counts.get(c, 0)) for c in classes])
    if mode == "none":
        return torch.ones(len(classes))
    present = n > 0
    ratio = torch.ones(len(classes))
    ratio[present] = n[present].max() / n[present]
    w = ratio.sqrt() if mode == "sqrt" else ratio
    w[~present] = 1.0
    return w / w[present].mean()  # mean weight 1 over present classes keeps the loss scale


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = EN_CLASSES if args.mode == "pretrain" else TR_CLASSES

    train_ds = ManifestSpeechDataset(args.manifest, split="train", classes=classes, augment=not args.no_aug)
    val_ds = ManifestSpeechDataset(args.manifest, split="val", classes=classes, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = KeywordCNN(num_classes=len(classes), base_channels=args.channels).to(device)

    if args.mode == "finetune" and args.pretrained:
        ckpt = torch.load(args.pretrained, map_location=device)
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, len(classes)).to(device)
        print(f"Loaded pretrained weights from {args.pretrained}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    class_weights = compute_class_weights(train_ds, classes, args.balance).to(device)
    if args.balance != "none":
        print("[balance] class weights:", {c: round(float(w), 2) for c, w in zip(classes, class_weights)})
    # class weights only in training; validation keeps the plain loss
    train_criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = train_criterion(logits, y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * y.size(0)
            train_correct += (logits.argmax(dim=1) == y).sum().item()
            train_total += y.size(0)

        scheduler.step()
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        train_acc = train_correct / max(train_total, 1)

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {train_loss / max(train_total, 1):.4f}, Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}"
        )

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": classes,
                    "val_acc": best_val_acc,
                    "channels": args.channels,
                },
                out_path,
            )

    print(f"Eğitim tamamlandı. En iyi Val Acc: {best_val_acc:.4f} -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Scratch Keyword Spotting CNN")
    parser.add_argument("--mode", choices=["pretrain", "finetune"], required=True)
    parser.add_argument("--manifest", type=str, required=True, help="Path to manifest CSV")
    parser.add_argument("--pretrained", type=str, default=None, help="Path to en_pretrained.pt")
    parser.add_argument("--output", type=str, required=True, help="Output .pt checkpoint path")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--no-aug", action="store_true", help="Disable data augmentation for ablation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--balance", choices=["none", "sqrt", "full"], default="none",
                        help="class-weighted loss against imbalance (sqrt recommended for Turkish)")
    train(parser.parse_args())
