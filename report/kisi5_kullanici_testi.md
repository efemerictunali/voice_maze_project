# Mini kullanıcı testi protokolü (Kişi 5)

**Amaç:** Aynı labirentin sesle ve klavyeyle çözülme süresini, adım sayısını ve duvara çarpma sayısını karşılaştırmak.

## Sabitler
| | Değer | Neden |
|---|---|---|
| Test labirenti | Orta (8×8), `--seed 4` | En kısa yol 30 adım, 15 dönüş. 200 rastgele 8×8 labirentin medyanı (30 adım) ile aynı, yani tipik bir labirent |
| Alıştırma labirenti | Kolay (5×5), `--seed 13` | Katılımcı komutları ve kayma kuralını öğrensin. Sonuçları kayda girmez |
| Sesli modda model | Gün 3'teki Türkçe model (gelmezse İngilizce AST; raporda belirtilir) | |
| Güven eşiği | 0,7 (varsayılan) | |
| Katılımcı sayısı | 3–4 | |

## Sıra dengeleme (öğrenme etkisi)
Aynı labirent iki kez çözüldüğü için ikinci denemede yol hatırlanır. Bu etkiyi dengelemek için katılımcıların yarısı klavyeyle, yarısı sesle başlar:

| Katılımcı | 1. deneme | 2. deneme |
|---|---|---|
| K1 | klavye | ses |
| K2 | ses | klavye |
| K3 | klavye | ses |
| K4 | ses | klavye |

## Adımlar (her katılımcı için yaklaşık 5 dakika)
1. Kuralları anlat: ok tuşu 1 adım ilerletir; sesli komutta cisim kavşağa, dönemece ya da duvara kadar kayar; "dur" durdurur.
2. Alıştırma: klavyeyle ve sesle birer kez 5×5 labirent çözülür. Bu oyunların kaydı ayrı dosyaya gider:
   ```bash
   cd "/Users/efemerictunali/Desktop/veri madenciliği proje" && /opt/anaconda3/envs/voicemaze/bin/python -m src.game.main --difficulty 1 --seed 13 --log results/alistirma.csv --model <MODEL> --mic
   ```
3. Test, klavye:
   ```bash
   cd "/Users/efemerictunali/Desktop/veri madenciliği proje" && /opt/anaconda3/envs/voicemaze/bin/python -m src.game.main --difficulty 2 --seed 4 --player K1 --mode klavye --log results/kullanici_testi.csv
   ```
4. Test, ses (gecikme de kaydedilir):
   ```bash
   cd "/Users/efemerictunali/Desktop/veri madenciliği proje" && /opt/anaconda3/envs/voicemaze/bin/python -m src.game.main --difficulty 2 --seed 4 --player K1 --mode ses --log results/kullanici_testi.csv --model <MODEL> --mic --latency-log results/gecikme_kullanici_testi.csv
   ```
   `<MODEL>` yerine kullanılan modelin yolunu yaz, örneğin `src.models.pretrained.ast_model:load_model`. Kişi 2'nin listener'ı hazırsa `--model ... --mic` yerine `--listener ...` kullanılır.
5. Süre ilk hareketle başlar ve çıkışa varınca durur. Oyun sonucu kendisi kaydeder. Bir oyunda 5 dakikayı geçen katılımcı "tamamlanamadı" olarak not edilir.
6. Her katılımcıya kısa bir soru sor ve cevabı aşağıdaki tabloya yaz: "Sesle oynamak ne kadar kolaydı? (1–5)"

## Sonuçların özeti
```bash
cd "/Users/efemerictunali/Desktop/veri madenciliği proje" && /opt/anaconda3/envs/voicemaze/bin/python -m src.eval.user_test_summary --log results/kullanici_testi.csv
```
```bash
cd "/Users/efemerictunali/Desktop/veri madenciliği proje" && /opt/anaconda3/envs/voicemaze/bin/python -m src.eval.latency_summary --log results/gecikme_kullanici_testi.csv
```

Not: `results/user_test.csv` dosyasında daha önceki deneme oyunları var; kullanıcı testi bu yüzden ayrı bir dosyaya (`kullanici_testi.csv`) yazılır.

## Gözlem notları
| Katılımcı | Sıra | Kolaylık (1–5) | Not (ör. tanınmayan komut, aksan, gürültü) |
|---|---|---|---|
| K1 | klavye → ses | | |
| K2 | ses → klavye | | |
| K3 | klavye → ses | | |
| K4 | ses → klavye | | |
