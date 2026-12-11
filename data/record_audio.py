# Dosya: voice-maze/data/record_audio.py
import os
import time
import random
import numpy as np
import sounddevice as sd
import soundfile as sf

SAMPLE_RATE = 16000
DURATION = 1.5  # 1.5 saniye kayıt (sonra enerji merkezine göre 1.0 sn kırpılacak)

# Kesinleşen 5 komut: (etiket, ekranda_görünecek_yazı)
COMMANDS = [
    ("yukari", "YUKARI"),
    ("asagi", "AŞAĞI"),
    ("sag", "SAĞ"),
    ("sol", "SOL"),
    ("dur", "DUR"),
]

# _bilinmeyen_ sınıfı için komutlara benzeyen şaşırtmacalı kelimeler
UNKNOWN_WORDS = [
    "SAAT", "SORUN", "YUKARIDA", "SOLUCAN", "DURAK",
    "SAĞLAM", "AŞAĞIDA", "SOLUK", "DURUM", "YUKARISI"
]

def record_clip(duration=DURATION, fs=SAMPLE_RATE):
    """Mikrofondan 16 kHz mono float32 ses kaydeder."""
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype="float32")
    sd.wait()
    return audio.squeeze()

def main():
    print("==========================================")
    print("   VOICE-MAZE TÜRKÇE SES KAYIT ARACI")
    print("==========================================")
    
    speaker_id = input("Konuşmacı ID girin (ör. kisi01): ").strip().lower()
    if not speaker_id:
        speaker_id = "kisi01"
        
    print("\nNe kaydetmek istiyorsunuz?")
    print("1 - Sadece 5 Ana Komut (yukari, asagi, sag, sol, dur) [Varsayılan]")
    print("2 - Sadece _bilinmeyen_ kelimeler (saat, sorun, solucan vb.)")
    print("3 - Sadece _sessizlik_ (hiç konuşmadan 10 adet oda sesi)")
    mode = input("Seçiminiz (1/2/3): ").strip()
    
    out_dir = os.path.join("data", "raw_recordings", speaker_id)
    os.makedirs(out_dir, exist_ok=True)
    
    tasks = []
    if mode == "2":
        repeats = int(input("Her bilinmeyen kelimeden kaç tekrar? (ör. 2): ").strip() or "2")
        for word in UNKNOWN_WORDS:
            for _ in range(repeats):
                tasks.append(("_bilinmeyen_", f"{word} (bilinmeyen kelime)"))
    elif mode == "3":
        count = int(input("Kaç adet sessizlik kaydı alınsın? (ör. 10): ").strip() or "10")
        for _ in range(count):
            tasks.append(("_sessizlik_", "[SESSİZ KALIN - ODA SESİ]"))
    else:
        repeats = int(input("Her komuttan kaç tekrar alınsın? (ör. 20): ").strip() or "20")
        for label, display in COMMANDS:
            for _ in range(repeats):
                tasks.append((label, display))
                
    # Rastgele sıraya diz (kişi ezbere ritim tutturmasın)
    random.shuffle(tasks)
    
    # Mevcut dosya numaralarının üzerine yazmamak için sayaçları başlat
    counters = {}
    for existing in os.listdir(out_dir):
        if existing.endswith(".wav"):
            lbl = existing.split(f"_{speaker_id}_")[0]
            counters[lbl] = counters.get(lbl, 0) + 1

    print(f"\nToplam {len(tasks)} kayıt alınacak.")
    print("Kayıt klasörü:", out_dir)
    input("\nHazır olduğunuzda ENTER tuşuna basın...")
    
    idx = 0
    while idx < len(tasks):
        label, display = tasks[idx]
        print(f"\n[{idx + 1}/{len(tasks)}] Sıradaki kelime:  >>>  {display}  <<<")
        time.sleep(0.6)
        print("3...", end=" ", flush=True)
        time.sleep(0.4)
        print("2...", end=" ", flush=True)
        time.sleep(0.4)
        print("1...", end=" ", flush=True)
        time.sleep(0.3)
        print(" KONUŞUN!")
        
        audio = record_clip()
        max_amp = float(np.max(np.abs(audio)))
        
        # Ses çok kısık geldiyse uyar (sessizlik modu hariç)
        if label != "_sessizlik_" and max_amp < 0.02:
            print(f" UYARI: Ses çok düşük algılandı (seviye={max_amp:.4f}). Mikrofonu kontrol edin.")
            retry = input("Bu kaydı tekrarlamak ister misiniz? (e/h - varsayılan e): ").strip().lower()
            if retry != "h":
                continue
                
        counters[label] = counters.get(label, 0) + 1
        filename = f"{label}_{speaker_id}_{counters[label]:03d}.wav"
        filepath = os.path.join(out_dir, filename)
        
        sf.write(filepath, audio, SAMPLE_RATE, subtype="FLOAT")
        print(f"Kaydedildi: {filename} (ses seviyesi: {max_amp:.3f})")
        idx += 1

    print("\n Tebrikler! Tüm kayıtlar tamamlandı.")

if __name__ == "__main__":
    main()
