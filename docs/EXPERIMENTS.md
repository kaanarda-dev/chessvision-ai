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

## Hipotezler (sınanmadı)

| Hipotez | Nasıl sınanır? |
|---|---|
| Artırma, görülmemiş taş stillerinde yarar sağlar | Stil ayıran veri sürümü, üç profil, en az üç tohum |
| 3–12. epoch'taki doğrulama düşüşleri BatchNorm birikmiş istatistiklerinden gelir | Ağırlıkları saklayıp istatistikleri yeniden hesaplamak |
| Beyaz taşlardaki sık kırpılma retleri beyaz taş başarısını düşürür | Hata üretebilen daha zor bir kümede ret ve hata ilişkisi |
| Daha küçük bir ağ aynı sonucu verir | Kanal sayısı azaltılmış ağ, aynı protokol |

## Karar kuralları

- Pilotun test bölümü Faz 8.1'de kullanıldı. Yeni bir model için bağımsız test sayılmaz.
- Sınıf başına 75 örnekte bir hata recall'u 1,33 puan değiştirir. Küçük farklar için en az üç tohum gerekir.
- Artırma ayarı sessizce değiştirilmez.
