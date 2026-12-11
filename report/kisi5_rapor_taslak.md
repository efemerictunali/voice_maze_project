# Rapor taslağı — Oyun, Sistem Entegrasyonu ve Değerlendirme (Kişi 5)

> Köşeli parantez içindeki `[...]` alanlar sonuçlar gelince doldurulacak. Bölüm numaraları, Kişi 1'in birleştireceği ana rapora göre değiştirilebilir.

---

## 1. Uygulama: Sesle Kontrol Edilen Labirent Oyunu

### 1.1 Sistem mimarisi
Geliştirilen anahtar kelime tanıma (keyword spotting) modelinin gerçek zamanlı çalışabildiğini göstermek için Pygame tabanlı bir labirent oyunu tasarlanmıştır. Sistem birbirinden bağımsız üç bileşenden oluşur:

1. **Dinleyici (listener):** Mikrofondan gelen sesi izler, konuşma bölümlerini tespit eder ve 16 kHz, tek kanallı, 1 saniyelik (16000 örnek) ses parçalarını sınıflandırıcıya iletir.
2. **Sınıflandırıcı:** Bu parçayı bir komut etiketine ve güven değerine eşler.
3. **Oyun:** Kabul edilen komutu bir harekete dönüştürür.

Bileşenler arasında iki sabit arayüz tanımlanmıştır:

- `predict(audio) → (etiket, güven)`
- `get_command() → komut | None`

Bu tasarım sayesinde farklı modeller (sıfırdan eğitilmiş CNN, önceden eğitilmiş AST) oyunda ya da değerlendirme betiklerinde kod değişikliği yapılmadan, yalnızca model yolu verilerek değiştirilebilmektedir. Modellerin farklı etiket kümeleri (örneğin İngilizce Speech Commands etiketleri) ortak Türkçe sınıf kümesine eşlenir. Hedef komutlar dışındaki her çıktı `_bilinmeyen_` sınıfına atanır.

### 1.2 Labirent üretimi
Labirentler, derinlik öncelikli arama (DFS) tabanlı yinelemeli geri izleme (recursive backtracking) algoritmasıyla üretilmektedir. Algoritma başlangıç hücresinden başlar. Ziyaret edilmemiş komşulardan birini rastgele seçer, aradaki duvarı kaldırır ve o hücreye ilerler. Ziyaret edilmemiş komşu kalmadığında yığından geri döner.

Ortaya çıkan yapı, ızgara grafının bir kapsayan ağacıdır (spanning tree). Bu nedenle *m×n* boyutlu bir labirentte tam olarak *mn − 1* geçit bulunur ve herhangi iki hücre arasında tek bir yol vardır ("mükemmel labirent"). Bu özellik her labirentin çözülebilir olmasını garanti eder; birim testlerde 60 farklı labirent üzerinde doğrulanmıştır.

En kısa yol, oyuncu performansına referans olması için genişlik öncelikli arama (BFS) ile hesaplanır. Labirentler rastgele tohum (seed) ile üretildiğinden aynı labirent tekrar üretilebilir; kullanıcı testinde bu özellik kullanılmıştır. Üç zorluk seviyesi tanımlanmıştır: 5×5, 8×8 ve 12×12. 200 rastgele 8×8 labirentte en kısa yol uzunluğunun medyanı 30 adımdır (en az 14, en çok 52).

### 1.3 Hareket modeli ve tasarım gerekçesi
Sesli kontrolün doğasında yaklaşık 1 saniyelik bir gecikme vardır (bkz. Bölüm 2.4). Bu yüzden her hücre için ayrı komut gerektiren bir hareket modeli, sesli oyunu aşırı yavaşlatacaktır. Bu sorunu aşmak için iki ayrı hareket kuralı uygulanmıştır:

- **Klavye:** Her tuş basımı cismi bir hücre ilerletir.
- **Sesli komut:** Cisim söylenen yönde kaymaya başlar. Duvara, kavşağa, dönemece ya da çıkışa ulaştığında veya "dur" komutu alındığında durur.

Kavşaklarda otomatik durma, oyuncunun karar vermesi gereken her noktada kontrolün oyuncuya geçmesini sağlar. Böylece bir komutun gerektiğinden fazla ilerleme riski ortadan kalkar. Ön denemede, en kısa yolu 38 adım olan bir 8×8 labirent sesle 18 komutla çözülmüştür; yani komut başına ortalama 2,1 hücre ilerlenmiştir. [Kullanıcı testinden gelen ortalama komut/adım oranı ile güncellenecek.]

### 1.4 Güven eşiği ve geri bildirim
Sınıflandırıcının güven değeri, önceden belirlenmiş bir eşiğin (varsayılan 0,7) altında kalan tahminler ile hedef komut olmayan tahminler oyunda harekete dönüştürülmez. Bu yöntem, yanlış komutların yol açacağı istenmeyen hareketleri azaltır; bedeli, bazı doğru komutların reddedilmesidir.

Arayüzün yan panelinde son duyulan komut ve güven değeri ("SOLA – %91") bir güven çubuğu ile birlikte gösterilir. Çubuk üzerinde eşik değeri de işaretlidir. Kabul edilen komutlar güven düzeyine göre renklendirilir, reddedilen tahminler gri gösterilir. Bu gösterge hem kullanıcıya anlık geri bildirim sağlar hem de modelin gerçek zamanlı davranışını doğrudan gözlemlenebilir kılar.

Arayüzde ayrıca şu öğeler bulunur: süre ve adım sayacı, en kısa yol uzunluğu, duvara çarpma sayacı ve görsel uyarı, son komutların geçmişi ve oyun sonu ekranı.

### 1.5 Konuşma tespiti
[Nihai sistemde Kişi 2'nin Silero VAD tabanlı dinleyicisi kullanılmaktadır; ayrıntılar ilgili bölümde.] Prototip aşamasında, ses enerjisi (RMS) eşiğine dayalı basit bir dinleyici kullanılmıştır. Bu dinleyici 100 ms'lik bloklarda enerjiyi izler. Eşik aşıldığında 0,3 s öncesini ve yaklaşık 1,0 s sonrasını içeren 1,3 s'lik bir parça kaydeder. Bu parça içinden enerjisi en yüksek 1 s'lik pencereyi seçerek kelimenin pencereye ortalanmasını sağlar.

---

## 2. Değerlendirme Yöntemi

### 2.1 Test seti
Tüm modeller aynı Türkçe test seti üzerinde değerlendirilmiştir. Test seti konuşmacı bazlı ayrılmıştır, yani test setindeki konuşmacıların hiçbiri eğitimde yer almamıştır [ayrıntılar: Veri bölümü]. Test seti [N] örnekten, [K] konuşmacıdan ve 7 sınıftan oluşmaktadır: 5 komut ile `_bilinmeyen_` ve `_sessizlik_`.

### 2.2 Sınıflandırma metrikleri
- **Doğruluk (accuracy):** Doğru sınıflandırılan örneklerin oranı.
- **Makro F1:** Her sınıf için ayrı hesaplanan F1 skorlarının ağırlıksız ortalaması. Sınıf dağılımı dengesiz olabileceğinden (özellikle `_bilinmeyen_` sınıfı), az örnekli sınıflardaki başarısızlığı gizlememesi için ana metrik olarak makro F1 raporlanmıştır.
- **Karışıklık matrisi:** Satır bazında normalize edilmiştir (her satır gerçek sınıfın tahminlere dağılımını gösterir). Hangi komut çiftlerinin karıştırıldığını incelemek için kullanılmıştır.

Ayrıca her veri kaynağı için ayrı doğruluk hesaplanmıştır (örneğin kendi kayıtlarımız ile hazır veri setleri).

### 2.3 Model boyutu ve çıkarım süresi
Parametre sayısı modelin tüm eğitilebilir ve sabit parametrelerinin toplamıdır. Çıkarım süresi, `predict()` çağrısının (öznitelik çıkarımı dahil) test setindeki her örnek için ölçülen süresinin medyanıdır. Ölçüme ilk 3 ısınma çağrısı dahil edilmemiştir.

Tüm ölçümler oyunun çalışacağı ortamı temsil etmesi için GPU kullanılmadan, tek bir dizüstü bilgisayarda CPU üzerinde yapılmıştır (Apple M4 Pro, 24 GB RAM). Örneğin önceden eğitilmiş AST modeli 85,4 milyon parametre içermektedir.

### 2.4 Uçtan uca gecikme
Kullanıcı deneyimini belirleyen süre, yalnızca modelin çıkarım süresi değil, kelimenin söylenmesinden cismin hareket etmesine kadar geçen toplam süredir. Bu süre üç bileşene ayrılarak ölçülmüştür:

1. **Kayıt süresi:** Konuşmanın tespit edildiği andan 1 s'lik ses parçasının tamamlanmasına kadar.
2. **Çıkarım süresi.**
3. **Kuyruk süresi:** Tahminin oyun döngüsü tarafından alınmasına kadar; oyun 60 FPS'te çalıştığından en fazla yaklaşık 17 ms.

Önceden eğitilmiş AST modeli ve gerçek mikrofonla oynanan bir oyunda, kabul edilen 23 komut üzerinden ölçüm alınmıştır. Bu ölçümde toplam gecikmenin medyanı 965 ms olarak bulunmuştur (p95: 976 ms):

| Bileşen | Medyan süre |
|---|---|
| Kayıt | 900 ms |
| Çıkarım | 59 ms |
| Kuyruk | 5 ms |

Bu sonuç, gecikmenin yaklaşık %93'ünün modelden değil, 1 saniyelik sabit pencerenin dolmasını beklemekten kaynaklandığını göstermektedir. Dolayısıyla daha küçük bir model kullanmak toplam gecikmeyi sınırlı ölçüde azaltacaktır; gecikmeyi belirgin biçimde düşürmek için pencerenin kısaltılması ya da akış (streaming) tabanlı bir tanıma yaklaşımı gerekir. Tespit anı, eşiği aşan ilk 100 ms'lik bloğun geldiği an olarak alındığından, kelimenin gerçek başlangıcı bu andan en fazla yaklaşık 100 ms önce olabilir. [Türkçe modelle kullanıcı testinde alınan ölçümle güncellenecek.]

### 2.5 Gürültüye dayanıklılık
Modellerin gürültülü ortamdaki başarısını ölçmek için test örnekleri farklı sinyal-gürültü oranlarında (SNR) gürültüyle karıştırılmıştır: temiz, 20, 10, 5, 0 ve −5 dB. Temiz sinyal gücü *P_s*, gürültü gücü *P_n* olmak üzere gürültü şu katsayı ile ölçeklenmiştir:

*α = √( P_s / (P_n · 10^(SNR/10)) )*

Gürültü kaynağı olarak [Kişi 2'nin gürültü seti / Speech Commands arka plan gürültüleri] kullanılmıştır. Tüm modellerin aynı gürültülü örnekler üzerinde karşılaştırılması için her SNR seviyesinde sabit rastgele tohum kullanılmıştır.

### 2.6 Kullanıcı testi
Sistemin pratik kullanılabilirliğini ölçmek için [3–4] katılımcıyla küçük bir kullanıcı testi yapılmıştır. Her katılımcı aynı 8×8 labirenti (en kısa yol 30 adım) hem klavyeyle hem sesle çözmüştür. Aynı labirentin ikinci kez çözülmesinden doğan öğrenme etkisini dengelemek için katılımcıların yarısı klavyeyle, yarısı sesle başlamıştır (sıra dengeleme). Ölçülen değerler şunlardır:
- çözüm süresi,
- adım sayısı,
- duvara çarpma sayısı,
- verilen komut sayısı.

Test öncesinde her katılımcıya farklı bir 5×5 labirentte alıştırma yaptırılmıştır.

---

## 3. Sonuçlar (doldurulacak)

### 3.1 Model karşılaştırması
| Model | Accuracy | Makro F1 | Parametre | Gecikme (ms) |
|---|---|---|---|---|
| CNN (sadece Türkçe) | [ ] | [ ] | [ ] | [ ] |
| CNN (İngilizce → Türkçe) | [ ] | [ ] | [ ] | [ ] |
| AST (hazır) | [ ] | [ ] | 85,4 M | [ ] |
| AST (Türkçe ince ayar) | [ ] | [ ] | [ ] | [ ] |

`python -m src.eval.results_table` komutunun çıktısı buraya yapıştırılacak.

**Yorum için sorulacak sorular:**
1. İngilizce ön eğitim, sadece Türkçe eğitime göre ne kadar fark yarattı? Bu fark transfer öğrenmenin etkisini gösterir.
2. CNN ile AST arasındaki başarı farkı, aradaki parametre ve gecikme farkını haklı çıkarıyor mu?
3. Hazır İngilizce AST, Türkçe komutlarda ne ölçüde başarılı ya da başarısız oldu? Örneğin "sola" ile "sağa" karışıyor mu?
4. Karışıklık matrisinde en çok karıştırılan sınıf çiftleri hangileri? Bu karışıklık akustik benzerlikle açıklanabilir mi?

### 3.2 Gürültü
[noise_plot.png] Hangi SNR seviyesinden itibaren başarı belirgin şekilde düşüyor ve modeller arasında sıralama değişiyor mu?

### 3.3 Kullanıcı testi
[user_test_plot.png ve özet tablo] Sesle çözüm klavyeye göre ne kadar uzun sürdü? Bu farkın ne kadarı tanıma hatalarından (reddedilen ya da yanlış komutlar), ne kadarı yapısal gecikmeden (yaklaşık 1 s) kaynaklanıyor?

---

## 4. Sınırlılıklar
- Kullanıcı testi az sayıda katılımcıyla yapılmıştır; sonuçlar istatistiksel genelleme için değil, sistemin uygulanabilirliğini göstermek için sunulmaktadır.
- Uçtan uca gecikme şu ana kadar tek bir konuşmacı ve İngilizce AST modeliyle ölçülmüştür [Türkçe model ve kullanıcı testi ölçümleriyle güncellenecek].
- Parametre sayısı ve gecikme tek bir donanımda ölçülmüştür; daha düşük donanımlı bilgisayarlarda çıkarım süresi daha uzun olacaktır.
