# Dosya: voice-maze/data/validate_and_standardize_manifest.py
import os
import sys
import shutil
import pandas as pd
import soundfile as sf

DEFAULT_MANIFEST_PATH = os.path.join("data", "manifest_en.csv")

REQUIRED_COLUMNS = ["path", "label", "speaker_id", "source", "split"]
VALID_SPLITS = {"train", "val", "test"}

# Ortak kanonik sinif listesi (0..6 indeks sirasiyla)
CANONICAL_LABELS = [
    "yukari",       # 0
    "asagi",        # 1
    "sag",          # 2
    "sol",          # 3
    "dur",          # 4
    "_bilinmeyen_", # 5
    "_sessizlik_",  # 6
]

# Hem Ingilizce hem Turkce varyasyonlari ortak etiketlere esleyen sozluk
LABEL_MAPPING = {
    "up": "yukari",
    "yukari": "yukari",
    "down": "asagi",
    "asagi": "asagi",
    "right": "sag",
    "sag": "sag",
    "saga": "sag",
    "left": "sol",
    "sol": "sol",
    "sola": "sol",
    "stop": "dur",
    "dur": "dur",
    "_bilinmeyen_": "_bilinmeyen_",
    "_sessizlik_": "_sessizlik_",
}


def validate_and_standardize(manifest_path=DEFAULT_MANIFEST_PATH, check_files_on_disk=True):
    print("==========================================")
    print(f"MANIFEST DOGRULAMA VE STANDARDIZASYON: {manifest_path}")
    print("==========================================")

    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Manifest dosyasi bulunamadi: {manifest_path}")

    df = pd.read_csv(manifest_path)
    print(f"Toplam satir sayisi: {len(df)}")

    # 1. Sutun kontrolu
    if list(df.columns) != REQUIRED_COLUMNS:
        raise ValueError(f"Sutun isimleri veya sirasi hatali! Beklenen: {REQUIRED_COLUMNS}, Mevcut: {list(df.columns)}")
    print("[OK] Sutun isimleri ve sirasi dogru: path, label, speaker_id, source, split")

    # 2. Eksik deger (NaN / bos) kontrolu
    null_counts = df.isnull().sum()
    if null_counts.any():
        raise ValueError(f"Eksik (NaN) degerler bulundu:\n{null_counts[null_counts > 0]}")
    print("[OK] Eksik (NaN) deger yok.")

    # 3. Gecerli split kontrolu
    invalid_splits = set(df["split"].unique()) - VALID_SPLITS
    if invalid_splits:
        raise ValueError(f"Gecersiz split degerleri bulundu: {invalid_splits}")
    print("[OK] Tum split degerleri gecerli (train, val, test).")

    # 4. Konusmaci sizintisi (Speaker Leakage) kontrolu
    speaker_splits = df.groupby("speaker_id")["split"].nunique()
    leaked_speakers = speaker_splits[speaker_splits > 1]
    if len(leaked_speakers) > 0:
        print(f"[UYARI] {len(leaked_speakers)} konusmaci birden fazla split icinde yer aliyor!")
        print(leaked_speakers.head(10))
    else:
        print("[OK] Konusmaci sizintisi (speaker leakage) YOK. Her speaker_id yalnizca tek bir split icinde.")

    # 5. Etiket standardizasyonu (up->yukari, right->sag, left->sol vb.)
    unmapped = set(df["label"].unique()) - set(LABEL_MAPPING.keys())
    if unmapped:
        raise ValueError(f"Eslesmeyen bilinmeyen etiketler var: {unmapped}")

    # Her manifest icin kendi adinda yedek olustur
    base, ext = os.path.splitext(manifest_path)
    backup_path = f"{base}_raw_labels{ext}"
    if not os.path.exists(backup_path):
        shutil.copy2(manifest_path, backup_path)
        print(f"[BILGI] Orijinal etiketli dosya yedeklendi: {backup_path}")

    df["label"] = df["label"].map(LABEL_MAPPING)
    assert set(df["label"].unique()).issubset(set(CANONICAL_LABELS))
    print("[OK] Tum etiketler ortak 7 sinifa standartlastirildi.")

    # 6. Path ve ses formati kontrolu
    if check_files_on_disk:
        missing_files = [p for p in df["path"] if not os.path.exists(p)]
        if missing_files:
            raise FileNotFoundError(f"{len(missing_files)} ses dosyasi diskte bulunamadi! Ornek: {missing_files[:3]}")
        print(f"[OK] Diskteki tum {len(df)} ses dosyasinin yolu dogrulandi.")

        # Rastgele 20 dosyada 16 kHz / mono / 16000 ornek kontrolu
        sample_paths = df["path"].sample(n=min(20, len(df)), random_state=42)
        for p in sample_paths:
            info = sf.info(p)
            if info.samplerate != 16000 or info.channels != 1 or info.frames != 16000:
                raise ValueError(f"Hatali ses formati ({p}): sr={info.samplerate}, ch={info.channels}, frames={info.frames}")
        print("[OK] Orneklenen ses dosyalarinin formati dogru (16 kHz, mono, 16000 ornek).")

    # Standartlastirilmis manifesti kaydet
    df.to_csv(manifest_path, index=False)
    print(f"\n[BASARILI] Standartlastirilmis manifest kaydedildi: {manifest_path}")

    print("\n--- Standart Sinif ve Split Dagilimi ---")
    ct = pd.crosstab(df["label"], df["split"], margins=True)
    ordered_rows = [lbl for lbl in CANONICAL_LABELS if lbl in ct.index] + ["All"]
    available_cols = [c for c in ["train", "val", "test", "All"] if c in ct.columns]
    print(ct.loc[ordered_rows, available_cols])
    print("==========================================")


if __name__ == "__main__":
    target_manifest = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MANIFEST_PATH
    validate_and_standardize(target_manifest)
