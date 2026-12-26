# Proje durumu

Son güncelleme: 27 Aralık 2026 · Sürüm 0.11.1 · Faz 11.1 yazılımı tamamlandı, gerçek ekran doğrulaması bekliyor

## Şu an

- ChessVisionNetV1 üç artırma profiliyle eğitildi. Üç model de 975 **sentetik doğrulama** karesinin tamamını doğru bildi.
- Bu tavan etkisidir, profiller sıralanamadı. Ön aday: Deney C (STANDARD), epoch 28.
- C, ayrılmış 975 **sentetik test** karesinde de 0 hata yaptı. Bölüm bir kez açıldı, yeni model için bağımsız sayılmaz.
- **Faz 8.2:** Yeni temalarda üç model de hatasız. Yeni taş çizimlerinde C dolu karelerin %81,6–82,2'sini, tahtaların %20,5–22,0'ını doğru okudu. A ve B belirgin biçimde daha kötü.
- **Faz 8.3:** 15 gerçek ekran görüntüsünde (hepsi başlangıç konumu) C, doğrulanmış kutuyla taşların %76,9'unu, uçtan uca %60,4'ünü doğru okudu. **Hiçbir tahta eksiksiz okunamadı.** 12 / 15 tahta bulundu.
- Asıl sınır taş çizimidir: bilinen taşlar aynı gerçek zeminlerde %99–100 okunuyor. C ayrıca taş dokulu bir temada bütün boş kareleri taş sandı.
- **Faz 8.4.1:** Tek yeşil-krem tema için veri toplama aracı, 31 + 10 konumluk plan ve depo hazır. Veri hazır: `specialist_v1_7341191cc44c`, 16 gerçek (5 eğitim, 1 doğrulama, 10 son ölçüm) ve 25 çizilmiş tahta.
- **Faz 8.4.2:** Altı özel ağ (sıfırdan ve ince ayar, üçer tohum) ve şablon eşleştirme, ayrılmış 10 gerçek tahtada bir kez ölçüldü. Hepsi 640 / 640 kare, 10 / 10 tahta. Model C 607 / 640 kare, 0 / 10 tahta, 20 şahın 20'si yanlış. Tek tema ve 640 pikselde geçerlidir, farklı kare sayısı 84'tür. Genelleme garantisi değildir.
- **Faz 9:** `chessvision live` özel modeli canlı pencereye bağlar. Çizilmiş 580 görüntü ve 10 dizide CNN ile yanlış onay görülmedi. Bellekten beslenen pencerede GPU ile saniyede 23 tanıma, ortanca 50 ms. **Fiziksel ekranla ölçüm yok.** Proje sahibi elle denedi (hamleler, hızlı gezinme, rok, sekme değişimi). Ön gözlemdir, sayım yoktur.
- **Faz 10:** Canlı pencere oyunu yasal hamlelerle takip eder, tam FEN, dallı geçmiş, oturum ve PGN üretir. Resimsiz 200 rastgele oyunda 24.209 geçişin 24.199'u doğru, 899 yanlış okumanın 0'ı oyuna girdi. Çizilmiş 488 konumda 488 doğru FEN (bağımsız değil). Proje sahibi gerçek ekranda bir kez gösterdi: 20 yarım hamlenin 20'si görüldü, eşitleme kaybı 0. Tek gösterimdir, doğruluk ölçümü değildir.
- **Faz 11:** Yerel Stockfish 19 takip edilen veya elle alınan konumu inceler, yalnızca kullanıcı başlatınca. Gerçek motorla sınandı. Varsayılan 4 iş parçacığı, 256 MiB, 1 saniye. Konum değişiminden ilk satırlara ortanca 24 ms. **Fiziksel ekran takibiyle birlikte denenmedi.**
- **Faz 11.1:** Proje sahibi gerçek tahtada `Qxf7#` matının onaylanmadığını bildirdi. Çizilmiş rozetlerle üretildi: ağ doğruydu, kenar denetimi rozeti tutulan taş sanıyordu. Düzeltildi, çizilmiş 60 matın 60'ı doğru. **Gerçek ekranda doğrulanmadı.**
- Birincil özel aday: `fine_tune_seed123`. Seçim doğrulama kaybıyla yapıldı, doğruluk farkı yok. Deney: `%LOCALAPPDATA%\ChessVision\specialist\experiments\phase842_20261226_184525_8ef216`.
- Özelleşmiş veri: `%LOCALAPPDATA%\ChessVision\specialist`. Referans `external_data\specialist\reference.png`.
- Çalışma: `%LOCALAPPDATA%\ChessVision\experiments\phase7_20261226_131019_5491ee`. Aday dosya `C_standard\best.pt`.
- Değerlendirme: `%LOCALAPPDATA%\ChessVision\evaluations`, veri `styles_v1_20261226_144346_f9cfb503`. Gerçek görüntüler `evaluations\real`, referans `real_v1_6575c3f0`.

## Fazlar

| Faz | Durum | Kanıt veya açık kalan |
|---|---|---|
| 0 Kurulum | Tamamlandı | |
| 1 Yakalama | Yazılım uygulandı | Fiziksel ekran testi atlanıyor, kıyaslama kaydı yok |
| 2 Tespit | Uygulandı | Sentetik ölçüm var. Kullanıcı gerçek tahtada çalıştığını bildirdi, sistematik ölçüm yok |
| 3 Izgara | Uygulandı | Küçük konum hatası hizayı belirgin bozuyor |
| 4 Veri | Tamamlandı | [Rapor](faz_4_raporu.md) |
| 5 Artırma | Tamamlandı | [Rapor](faz_5_raporu.md) |
| 6 CNN | Tamamlandı | [Rapor](faz_6_raporu.md) |
| 7 Eğitim | Tamamlandı | [Rapor](faz_7_raporu.md) |
| 8.1 Bağımsız test | Tamamlandı | [Rapor](faz_8_1_raporu.md) |
| 8.2 Görülmemiş stil | Tamamlandı | [Rapor](faz_8_2_raporu.md) |
| 8.3 Gerçek görüntü | Tamamlandı | [Rapor](faz_8_3_raporu.md). Tek konum, tek yön |
| 8.4.1 Özelleşmiş veri | Tamamlandı | [Rapor](faz_8_4_1_raporu.md). Doğrulama tek tahta |
| 8.4.2 Özel model | Tamamlandı | [Rapor](faz_8_4_2_raporu.md). Doğrulama ve son ölçüm tavanda |
| 9 Canlı tanıma | Yazılım tamamlandı | [Rapor](faz_9_raporu.md). Fiziksel ekranda sistematik ölçüm yok |
| 10 Oyun takibi ve FEN | Tamamlandı | [Rapor](faz_10_raporu.md). Gerçek ekranda tek elle gösterim |
| 11 Stockfish analizi | Yazılım tamamlandı | [Rapor](faz_11_raporu.md). Fiziksel ekranla birlikte denenmedi |
| 11.1 Rozetler ve oyun sonu | Yazılım tamamlandı | [Rapor](faz_11_1_raporu.md). Gerçek ekranda doğrulanmadı |
| 12–15 | Başlanmadı | [Yol haritası](ROADMAP.md) |

## Karar bekleyenler

1. **Mat denemesi:** Aynı maç gerçek ekranda yinelenmeli, olmazsa mat ekranında `S` ile teşhis kaydı alınmalı. Adımlar [Faz 11.1 raporunda](faz_11_1_raporu.md).
2. **Analiz denemesi:** Proje sahibi analiz sayfasını gerçek ekran takibiyle denemeli. Adımlar [Faz 11 raporunda](faz_11_raporu.md). Ardından Faz 12 onay bekler.
3. **Genel 8.4:** Yeni özgün taş çizimleri ve dokulu zeminlerle yeni bir veri sürümü ve en az üç tohumla eğitim. Kapsamı onay bekliyor.
4. **Referans:** 8.3 etiketleri yapay zekâ asistanının görsel incelemesiyle onaylandı. Proje sahibi `evaluate real --annotate` ile denetleyebilir.
5. **Lisans:** Proje lisansı seçilmedi. `chess` GPL-3.0-or-later olduğundan GPL-3.0-or-later öneriliyor. Stockfish (GPL-3.0) ayrı programdır, depoya girmez, paketlemeden önce incelenmeli.

## Bilinen sorunlar

- Üç veya daha çok yarım hamle kaçarsa takip eşitlemeyi kaybeder, nadiren kısa ve yanlış bir açıklama bulur (turuncu görünür). PGN önceden alınırsa bütün konumlar bilinir.
- Süreyle sınırlı ve çok iş parçacıklı analiz aynı sonucu yinelemez. 6 iş parçacığı canlı pencerede çizimi ve hamle kararını yavaşlatır.
- Kare ortasında 150 ms'den uzun tutulan taş canlı tanımada yanlış onay üretebilir. Tahtaya çizilen oklar kararsız durumu uzatabilir.
- Özel modeller yalnızca yeşil-krem temada ölçüldü. Ayrılmış 10 tahta artık görüldü, yeni model için bağımsız sayılmaz.
- Sabit temada kareler konumlar arasında piksel piksel ortaktır (referansta 64 karenin 32'si farklı). Aynı boyutta ölçüm genellemeyi göstermez.
- Model yeni taş çizimlerine zayıf genelliyor. Gerçek görüntüde en zayıf sınıf siyah şah (C, 1 / 15). Sentetikte en zayıf stil `contour`, en zayıf sınıf beyaz kale (C, D4 recall %43).
- Algılayıcı, kenarı kırpılmış 15 görüntünün 3'ünü bulamadı. Nedeni sınanmadı.
- Doğrulama bölümü eğitimle aynı 10 temayı ve 5 taş stilini paylaşıyor. Test bölümü de aynı plandan geliyor.
- Epoch başına karışıklık matrisi saklanmıyor. 3–12. epoch'taki geçici düşüşler geriye dönük incelenemiyor.
- `.venv` OneDrive klasörü içinde ve birkaç GB. OneDrive çalışırsa eşitlemeye kalkabilir.
- C: diskinde yaklaşık 22 GB boş yer var. Full veri üretiminden önce kontrol edilmeli.
- Windows'ta worker açılışı ilk epoch'u 19–21 saniyeye çıkarıyor. Dört worker toplam yaklaşık 5 GB özel bellek kullanıyor.
- Pilotun kaynak raporunda `training_ready=false` yazıyor. Geçerli karar dış denetim kaydındadır (`verified=true`).
