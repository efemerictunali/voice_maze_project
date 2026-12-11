# Kişi 1 manifestleri (2026-12-10)

Kaynak: Masaüstü `kişi1_manifest/` (manifest_master_all.csv + drive zip). Dosyalar değiştirilmeden kopyalandı.

| Dosya | Satır | İçerik |
|---|---|---|
| manifest_own_kisi1.csv | 810 | Kendi kayıtlarımız, kisi01–kisi06 |
| manifest_master_tr.csv | 5158 | Türkçe hazır veri (= data/manifest_tr_public.csv, birebir aynı) + own + aug + 180 bg sessizlik |
| manifest_master_all.csv | 30469 | manifest_en.csv (data/ altındakiyle aynı) + manifest_master_tr.csv |

Konuşmacı bazlı bölme (kendi kayıtlarımız):
- train: kisi01, kisi02, kisi03, kisi06 (590)
- val: kisi04 (110)
- test: kisi05 (110 = her komuttan 20 + 10 sessizlik; _bilinmeyen_ yok)

WhatsApp kayıtları (kisi_07–kisi_11, data/manifest_own.csv) ayrı kişiler ve sadece train'de; çakışma yok.

## EKSİK: ses dosyaları
Manifestlerdeki şu yollar diskte yok, Kişi 1'den istenmeli:
- data/processed/own_recordings/<label>/*.wav (810)
- data/processed/augmented_tr/<label>/*.wav (323)
- data/processed/en_speech_commands/_sessizlik_/*.wav (bg sessizlik)

Gelince proje köküne aynı yollarla koy, sonra:

    python data/validate_and_standardize_manifest.py data/kisi1/manifest_own_kisi1.csv
    python -m src.eval.evaluate --model src.models.scratch.predict:load_model --name "CNN (İngilizce → Türkçe)" --manifest data/kisi1/manifest_own_kisi1.csv --audio-root .

## Güncelleme (2026-12-11): own_recordings (2).zip geldi
- 560 wav geldi, data/processed/own_recordings/<label>/ altına kondu (kisi01–05). kisi06 (250 train) hâlâ yok.
- Mevcut olanlar: manifest_own_kisi1_available.csv (560 satır, doğrulandı).
- Eğitim manifesti: data/manifest_tr_combined_v2.csv = manifest_tr_combined + kisi01–03 train ×3 + kisi04 val + kisi05 test.
- Oyun CNN'i (weights/en_tr_cnn.pt) bununla yeniden eğitildi; eski sürüm en_tr_cnn_v2_whatsapp.pt.
- Sonuçlar: results/own_test (kisi05), results/own_val (kisi04; v3 CNN için val olarak kullanıldı, tam bağımsız değil).
