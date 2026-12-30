# Deneyler

Ham JSON kayıtları `%LOCALAPPDATA%\ChessVision\model_runs` altındadır (proje OneDrive'daysa). Aşağıdakiler **ölçüm**, "Planlanan" bölümü **hedeftir**.

## Tamamlanan tanılama deneyleri (Faz 6)

| Kimlik | Soru | Veri | Sonuç |
|---|---|---|---|
| F6-1 | CPU ve GPU aynı logiti veriyor mu? | Sentetik ve eğitim, batch 1–128 | Göreli fark 1,4·10⁻⁶ (tam float32), 2,7·10⁻⁴ (varsayılan TF32) |
| F6-2 | Gradyan her parametreye ulaşıyor mu? | 26 eğitim karesi | 26/26 parametre, ilk kayıp 2,556 (ln 13 = 2,565) |
| F6-3 | Ağ küçük kümeyi ezberleyebiliyor mu? | 39 eğitim karesi, artırma yok | Eval doğruluğu 30. adımda %100 |
| F6-4 | Checkpoint aynı tahmini veriyor mu? | 32 eğitim karesi | Aynı GPU'da bit düzeyinde özdeş |

F6-3 **ezberleme** denetimidir. Doğrulama ve test bölümleri kullanılmadı. Üretim modeli kaydedilmedi. Kıyaslamalar [Faz 6 raporundadır](faz_6_raporu.md).

## Faz 7 kontrollü deneyleri

Çalışma `phase7_20261226_131019_5491ee`, 26 Aralık 2026. Kayıtlar `%LOCALAPPDATA%\ChessVision\experiments` altındadır. Tek değişken artırma profilidir, tohum 42'dir.

| | A NONE | B LIGHT | C STANDARD |
|---|---:|---:|---:|
| Tamamlanan epoch | 30 | 30 | 30 |
| Seçilen epoch | 30 | 30 | 28 |
| Doğrulama hatası (975 kare) | 0 | 0 | 0 |
| Doğrulama makro F1 | 1,00000 | 1,00000 | 1,00000 |
| Doğrulama kaybı | 0,000254 | 0,000231 | 0,000159 |
| Eğitim süresi | 1 dk 46 sn | 1 dk 46 sn | 1 dk 49 sn |

**Yorum.** Profiller ayrıştırılamadı (tavan etkisi). C yalnızca kayıpla seçilen ön adaydır. Ayrıntı: [Faz 7 raporu](faz_7_raporu.md).

### Sabit tutulanlar

Başlangıç ağırlıkları (`63ad5a795128…`), veri imzası, normalizasyon, örnek sırası, öğrenme oranları, dropout akışı, FP32, TF32 kapalı, batch 64. Karşılaştırma komutu sıra veya öğrenme oranı farklıysa hata verir.

### Ek ölçüm: doğrulama ne kadar kolay?

Ham pikselde en yakın eğitim karesi 975 doğrulama karesinin 662'sini doğru bilir (%67,90). İki bölüm aynı 10 temayı ve 5 taş stilini paylaşır.

## Faz 8.1 bağımsız test

Seçilen C modeli test bölümünde bir kez ölçüldü: 975 sentetik karede 0 hata, makro F1 1,00000, kayıp 0,000169. A ve B ölçülmedi. Ayrıntı: [Faz 8.1 raporu](faz_8_1_raporu.md).

## Faz 8.2 görülmemiş stil

Veri `styles_v1_20261226_144346_f9cfb503`: 200 yeni konum, dört eşleşmiş alan, 800 tahta. Modeller değişmedi. Dolu kare doğruluğu ve tam tahta:

| Alan | A | B | C |
|---|---:|---:|---:|
| D1 bilinen taş, bilinen tema | %100 / %100 | %100 / %100 | %100 / %100 |
| D2 yeni taş, bilinen tema | %64,7 / %0,0 | %70,6 / %2,5 | %82,2 / %20,5 |
| D3 bilinen taş, yeni tema | %100 / %100 | %100 / %100 | %100 / %100 |
| D4 yeni taş, yeni tema | %65,8 / %1,0 | %71,7 / %4,0 | %81,6 / %22,0 |

**Yorum.** Kayıp taş biçiminden geliyor, temadan değil. C − A farkı D4'te 15,8 puan (konum düzeyinde %95 aralık 13,8; 17,9. Stil düzeyinde 4,6; 27,1). Tek tohum olduğu için artırmanın üstünlüğü kesinleşmedi. Ayrıntı: [Faz 8.2 raporu](faz_8_2_raporu.md).

## Faz 8.3 gerçek görüntü

Referans `real_v1_6575c3f0`: 15 tam tahta (hepsi başlangıç konumu), 39 taş önizlemesi, 37 boş zemin. Modeller değişmedi. Dolu kare doğruluğu:

| Koşul | A | B | C |
|---|---:|---:|---:|
| Kontrol: bilinen taş, gerçek zemin | %100,0 | %100,0 | %99,0 |
| R-A: referans kutu | %45,0 | %50,4 | %76,9 |
| R-B: uçtan uca (12 / 15 tahta bulundu) | %36,7 | %41,2 | %60,4 |

**Yorum.** Tam okunan tahta yok. Asıl neden taş çizimidir. C ayrıca taş dokulu bir temada bütün boş kareleri at sandı. Ayrıntı: [Faz 8.3 raporu](faz_8_3_raporu.md).

## Hipotezler (sınanmadı)

| Hipotez | Nasıl sınanır? |
|---|---|
| Artırma, görülmemiş taş stillerinde yarar sağlar (8.2 tek tohumla uyumlu) | Aynı 8.2 verisi, üç profil, en az üç tohum |
| Model taş rengini kısmen kenar çizgisinden okur | Aynı silüet, değişen kenar kalınlığı |
| Kale, taban ve gövde oranından tanınır | Aynı kale, tabanlı ve tabansız |
| Daha çok taş çizimi, daha çok temadan yararlıdır | Aynı örnek sayısında iki eğitim sürümü ve yeni ölçüm stilleri |
| 3–12. epoch'taki doğrulama düşüşleri BatchNorm birikmiş istatistiklerinden gelir | Ağırlıkları saklayıp istatistikleri yeniden hesaplamak |
| Beyaz taşlardaki sık kırpılma retleri beyaz taş başarısını düşürür | Hata üretebilen daha zor bir kümede ret ve hata ilişkisi |
| Haçlı ve iki loblu şah çizimi eklemek şah recall'unu düzeltir | Yalnızca şah çizimleri eklenmiş veri sürümü, yeni ölçüm stilleri |
| STANDARD artırma dokulu boş karelerde hayalet taşı artırır | Aynı dokular, A ve C, en az üç tohum |
| Tahta kenarından kırpılan görüntü tespiti bozar | Aynı sentetik tahta, 0–6 piksel kırpma |
| Özel model ve şablon 320–500 piksellik gerçek tahtalarda hata yapmaya başlar | Yeni gerçek görüntüler, önceden dondurulmuş aynı modeller |
| Sıfırdan eğitimdeki erken düşüşler yüksek öğrenme oranından gelir | Isınmalı plan, aynı üç tohum |
| Daha küçük bir ağ aynı sonucu verir | Kanal sayısı azaltılmış ağ, aynı protokol |

## Faz 8.4.1 tanılama

Model C, özelleşmiş temanın referans ekranında 27 / 32 dolu ve 32 / 32 boş kareyi doğru bildi. Görüntü 8.3'teki `boards_13` ile neredeyse aynı olduğundan yeni bir kanıt değildir. Şablon eşleştirme ve özelleşmiş CNN henüz ölçülmedi. Veri `specialist_v1_7341191cc44c`: eğitim 744, doğrulama 520, son ölçüm 640 piksellik tahtalar.

Ölçümden önce yazılan hipotez: sabit temada şablon eşleştirme, eğitimde görülen boyutlarda Model C'den iyi olur. Görülmeyen boyutta üstünlüğü azalır.

## Faz 8.4.2 · Özel model

Deney `phase842_20261226_184525_8ef216`. Protokol eğitimden, seçim son ölçümden önce donduruldu. On ayrılmış gerçek tahta (640 kare, 84 farklı, 640 piksel) bir kez açıldı.

| Yöntem | Doğrulama (64 kare) | Son ölçüm | Eksiksiz tahta |
|---|---:|---:|---:|
| Model C | ölçülmedi | 607 / 640 | 0 / 10 |
| Sıfırdan, tohum 42, 123, 2026 | 64, 64, 64 | 640, 640, 640 | 10, 10, 10 |
| İnce ayar, tohum 42, 123, 2026 | 64, 64, 64 | 640, 640, 640 | 10, 10, 10 |
| Şablon eşleştirme (MSE) | 64 | 640 | 10 |

**Hipotezin sonucu.** Şablon eşleştirme Model C'den iyi çıktı. İkinci yarı doğrulanmadı: eğitimde görülmeyen 520 ve 640 pikselde de hatasız kaldı. Farkın daha küçük boyutta ortaya çıkıp çıkmadığı ölçülmedi.

**Yorum.** Özel yöntemler tavandadır, birbirlerine göre sıralanamaz. Ayrıntı: [Faz 8.4.2 raporu](faz_8_4_2_raporu.md).

## Faz 8.5 ve 9 · Canlı tanıma tanılaması

Ağırlıklar değişmedi. 580 çizilmiş görüntü ve on çizilmiş dizi, eğitim tahtalarının taşlarıyla üretildi, bağımsız ölçüm değildir. CNN boyut, büyütme ve vurgu değişimlerinde hata yapmadı. Havadaki taşı 143 kez altındaki karede duruyor sandı, bu yüzden kenar ve yer denetimi eklendi. Eşikler aynı görüntülerle seçildi. Ayrıntı: [Faz 9 raporu](faz_9_raporu.md).

Ölçümden önce yazılan hipotez: gerçek ekranda, 640–744 piksellik aynı temada durağan konumlar hatasız okunur. En olası sorun kararsız durumun uzun sürmesidir (oklar, imleç, animasyon). Deney: elle 20 hamle, yanlış ve kaçan onayların sayımı.

## Faz 10 · Oyun takibi

Ağ kullanmayan ölçüm: tohum 2026, 200 rastgele oyun, 15.775 yarım hamle, 13 hata türü. Kabul edilen 24.209 geçişin 24.199'u doğru, 899 yanlış okumadan 0'ı kabul edildi. Resimli ölçüm: çizilmiş 488 konumda 488 doğru tam FEN, eğitim taşlarıyla çizildiği için bağımsız değildir. Ayrıntı: [Faz 10 raporu](faz_10_raporu.md).

Fiziksel denemeden önce yazılan hipotez: elle oynanan hamleler kaçmadan bulunur, asıl sorun animasyonlu hızlı gezinmede kaçan konumlardır. PGN önceden alınırsa bu sorun kalkar. Deney: aynı oyunda PGN'li ve PGN'siz gezinme, `DESYNCHRONIZED` sayımı.

**Gözlem.** Proje sahibi gerçek ekranda bir gösterim yaptı: 20 yarım hamlenin 20'si görüldü, kurtarma ve eşitleme kaybı olmadı. Tek gösterimdir. PGN'li ve PGN'siz karşılaştırma yapılmadı, hipotez açık.

## Faz 11 · Motor ölçümleri

Ağ eğitilmedi. i5-12450H'de Stockfish 19: 1, 2, 4, 6 iş parçacığında 0,84, 1,55, 2,67, 3,54 milyon düğüm/s. Bir saniyede derinlik her konumda artmadı. 64–512 MiB tablo arasında beş saniyelik aramada hız farkı görülmedi. Canlı pencereyle 4 iş parçacığında hamle kararı 0,64–0,71 ms, 6'da 1,07–1,16 ms. Tanıma hızında iki motorsuz koşu arasındaki fark motorun etkisinden büyüktü. Ayrıntı: [Faz 11 raporu](faz_11_raporu.md).

Sınanmadan önce yazılan hipotez: gerçek ekranda da 4 iş parçacığı takipte kaçan hamle sayısını artırmaz. Deney: aynı 20 hamle, analiz kapalı ve açık, kaçan hamle sayımı.

## Faz 11.1 · Rozetler

Bildirilen hata çizilmiş rozetlerle üretildi. Ağ 64 / 64 doğruydu, ret kenar denetiminden geldi. Düzeltmeden sonra 60 / 60 rozetli mat doğru, hedefin yanında tutulan 56 taştan 0'ı kabul edildi. Bağımsız değildir. Ayrıntı: [Faz 11.1 raporu](faz_11_1_raporu.md).

Gerçek denemeden önce yazılan hipotez: gerçek rozet de aynı denetime takılıyordu ve mat bir saniye içinde `assisted` olarak onaylanır. Deney: aynı maç, olmazsa `S` kaydı.

## Karar kuralları

- 8.4.2'nin on tahtası kullanıldı. Yeni bir özel model için yeni ayrılmış tahtalar gerekir.
- Pilotun test bölümü Faz 8.1'de kullanıldı. Yeni bir model için bağımsız test sayılmaz.
- Sınıf başına 75 örnekte bir hata recall'u 1,33 puan değiştirir. Küçük farklar için en az üç tohum gerekir.
- 8.2 stilleri eğitime alınırsa veya karar onlara bakılarak verilirse bağımsız ölçüm sayılmaz.
- 8.3 görüntüleri eğitime alınmaz. Sonuçları görüldü, yeni bir modeli seçmek için kullanılırsa bağımsız sayılmaz.
- Özelleşmiş verinin `final` oturumları yalnızca son ölçümde açılır. Referans ekranı eğitime girerse `boards_13` bağımsız sayılmaz.
- Artırma ayarı sessizce değiştirilmez.
