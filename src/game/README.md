# Kişi 5 — Oyun, entegrasyon, değerlendirme

Tüm komutlar repo kökünden çalıştırılır (Python 3.11).

```bash
pip install -r requirements-kisi5.txt
```

## Oyun (`src/game/`)
| Dosya | İçerik |
|---|---|
| `maze.py` | DFS recursive backtracking ile rastgele, her zaman çözülebilir labirent + BFS en kısa yol |
| `state.py` | pygame'siz oyun mantığı (hareket, duvar, süre, adım) |
| `game.py` | Pygame arayüzü: "SOLA – %91" göstergesi, DUVAR uyarısı, sayaçlar, KAZANDIN ekranı, 3 seviye |
| `commands.py` | Sınıf listesi + etiket eşleme (`left` → `sola`, `sağ` → `sağa`). Komut listesi kesinleşince sadece burası değişir |
| `listeners.py` | `get_command()` arayüzünü sağlayan test listener'ları |
| `simple_mic_listener.py` | GEÇİCİ mikrofon dinleyici (enerji eşiği). Kişi 2'nin `live_listener`'ı gelince kullanılmaz |
| `model_loader.py` | `module:factory` biçiminden `predict(audio)` sağlayan modeli yükler |
| `main.py` | Giriş noktası |

Hareket kuralı: ok tuşu = 1 hücre. Sesli komut = cisim o yönde kayar; duvara, kavşağa/dönemece, çıkışa gelince ya da "dur" denince durur (konuşma ~1 sn gecikmeli olduğu için her hücreye ayrı komut çok yavaş olurdu). `--no-junction-stop` ile sadece duvarda durur.

```bash
python -m src.game.main                                   # klavye (WASD/X ile sesli komut simülasyonu)
python -m src.game.main --model src.eval.dummy_models:RandomModel --mic   # mikrofon hattı testi
python -m src.game.main --model <Kişi4_modülü>:<factory> --mic           # Gün 1 akşamı: AST
python -m src.game.main --listener src.audio.live_listener:<factory>     # Gün 3: Kişi 2
```

## Değerlendirme (`src/eval/`)
```bash
python -m src.eval.evaluate --model <module:factory> --name "CNN (sadece Türkçe)" --manifest data/manifest.csv
python -m src.eval.results_table                     # results/results_table.md
python -m src.eval.noise_eval --model "Ad=<module:factory>" --noise-dir <gürültü_klasörü>
python -m src.eval.user_test_summary                 # results/user_test.csv özet + grafik
python -m src.eval.latency_summary --log results/latency.csv   # uçtan uca gecikme özeti
```

Oyunun mikrofon seçenekleri: `--latency-log results/latency.csv` her komutun uçtan uca gecikmesini kaydeder; `--save-clips results/clips` modele giden her 1 sn sesi wav olarak kaydeder (hata ayıklama).
Kullanıcı testi protokolü: `report/kisi5_kullanici_testi.md`.
Gecikme = `predict()` çağrısının CPU'da medyan süresi (öznitelik çıkarımı dahil, ilk 3 çağrı ısınma).

Kullanıcı testi (aynı labirent için aynı `--seed`):
```bash
python -m src.game.main --seed 7 --difficulty 2 --player Ayse --mode klavye
python -m src.game.main --seed 7 --difficulty 2 --player Ayse --mode ses --listener ...
```

Testler: `python -m pytest tests -q`
