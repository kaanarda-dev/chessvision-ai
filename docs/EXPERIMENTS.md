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

## Planlanan Faz 7 deneyleri

**Çalıştırılmadı.** Tek değişken artırma profilidir.

| Deney | Model | Artırma | İlk epoch bütçesi |
|---|---|---|---:|
| A | ChessVisionNetV1 | NONE | 30 |
| B | ChessVisionNetV1 | LIGHT | 30 |
| C | ChessVisionNetV1 | STANDARD | 30 |

### Aynı kalacaklar

Başlangıç ağırlıkları, veri sürümü ve imzası, eğitim ve doğrulama bölümleri, optimize edici, öğrenme oranı takvimi, batch size, örnek sırası, değerlendirme yöntemi. Bugünkü kodda bunun karşılığı:

- Ağırlıklar: `build_model(config, seed)` aynı tohumda özdeş tensör üretir.
- Sıra: `Dataset.order(epoch)` artırma profiline bağlı değildir.
- Hassasiyet: float32/AMP ve TF32 ayarı üç deneyde aynı olmalı ve kaydedilmelidir.

### Ölçülecekler

Eğitim ve doğrulama kaybı, doğruluk, makro F1, sınıf başına precision ve recall, beyaz ve siyah taş farkı, karışıklık matrisi, süre, VRAM, genelleme farkı. Artırmalı eğitimde eğitim doğruluğu zorlaştırılmış görüntülerde ölçülür. Genelleme farkı için ayrıca **artırmasız eğitim karelerinde** eval ölçümü alınmalıdır.

### Karar kuralları

- Test bölümü model seçimi bitene kadar kapalı kalır.
- Sınıf başına 75 doğrulama örneğinde bir hata recall'u 1,33 puan değiştirir. Küçük farklar için en az üç tohum gerekir.
- STANDARD retleri beyaz taşlarda daha sıktır (487/489 kırpılma). Beyaz ve siyah sonuçları ayrı raporlanır. Artırma ayarı sessizce değiştirilmez.
- Pilot sonuçları görülmeden full veri üretilmez.
