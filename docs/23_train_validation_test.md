# 23 · Eğitim, doğrulama ve test bölümleri

Bir sınavın sorularını önceden ezberleyen öğrencinin puanı, yeni bir soruyu çözme becerisini ölçmekte yetersiz kalır. Model değerlendirmesinde de aynı sorun vardır.

| Bölüm | Kullanım amacı | Pilot örnekleri |
|---|---|---:|
| Eğitim | Model parametrelerini ve ön işleme istatistiklerini öğrenmek | 4.550 |
| Doğrulama | Yöntem seçmek, hataları incelemek | 975 |
| Test | Kararlar sabitlendikten sonra sonuç bildirmek | 975 |

Örneğin her sınıfta 500 örnek varsa 500 × 0,70 = 350 tanesi eğitime gider. Kalan 150 örnek eşit bölünür. Deneme sıraları 20'li bloklarda 14, 3 ve 3 olarak karıştırılır. Her denemenin kaynağı tek bölüme atanır. Kota dolduktan sonra gelen adaylar geri çevrilebilir. Bu yüzden **kaynak tahta sayılarının** tam olarak %70, %15 ve %15 olması gerekmez.

## İki farklı araştırma sorusu

- `grouped` protokolü yeni bir oyundaki yeni konumu ölçmek için tasarlanmıştır. Aynı stil farklı bölümlerde bulunabilir.
- `style` protokolünde testte yalnızca `seal`, eğitim ve doğrulamada diğer dört stil bulunur. Bu protokol, daha önce görülmemiş bir tasarımın etkisini ölçer. Ayrı bir sürüm üretir.

Test kümesinin dosyalarını ve etiketlerini denetlemek gerekir. Test başarımına göre üretim parametrelerini veya model ayarlarını değiştirmek ise sonraki ölçümü yanıltır. Tercihleri doğrulama bölümünde yapın. Yeni bir protokole geçerken test için ayırdığınız stili önceki eğitim verilerinden de uzak tutun.

**Alıştırma.** Her sınıfta 20 örnek bulunan smoke profilinde sınıf başına 14, 3 ve 3 örnek vardır. On üç sınıf için toplamları hesaplayıp `reports/class_distribution.csv` ile karşılaştırın.

[Sonraki ders · Sınıf dengesizliği](24_class_imbalance.md)
