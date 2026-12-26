# 31 · Görüntü gürültüsü ve kalite kaybı

**Gauss gürültüsünde** her kanal değerine normal dağılımdan alınan bir sayı eklenir. Modeli X′ = X + ε, ε ∼ N(0, σ²) olarak yazabiliriz. σ = 3 için eklenen değerin yaklaşık %68 olasılıkla −3 ile +3 arasında olması beklenir. Sonuç en yakın tam sayıya yuvarlanır ve 0–255 aralığında tutulur.

Gürültü, bulanıklık ve sıkıştırma farklı etkiler oluşturur.

- 3 × 3 Gauss süzgeci komşu pikselleri ağırlıklı olarak birleştirir. İnce çizgiler yumuşar.
- Çözünürlük benzetimi kareyi 40–64 piksele alan tabanlı örneklemeyle küçültür. Ardından doğrusal veya kübik interpolasyonla 64 piksele getirir.
- JPEG kalitesi 75–100 arasında seçilir. Kodlama ve çözme bellekte yapılır. Diskteki PNG yerinde kalır.
- Gürültünün standart sapması en fazla 4 kanal birimidir.

## Ölçüme bakmak

Pilotun beyaz at örneğinde DEGRADATION görünümü JPEG kalitesi 95 ile üretildi. Gri düzey standart sapması 70,60'tan 70,63'e çıktı. Bir görüntünün sıkıştırılması her ölçütün düşeceği anlamına gelmez. Konturlara ve fark görüntüsüne birlikte bakmak gerekir.

Standart profilde en fazla bir, STRONG ve DEGRADATION profillerinde en fazla iki bozulma seçilir. Taşlı örneklerde aşırı keskinlik kaybını yakalamak için Laplasyen varyansı da karşılaştırılır. Gürültü bu ölçütü artırabildiği için tek başına keskinlik gerçek kaliteyi göstermez. Boş bir karenin doğal olarak çok düşük varyanslı olması kabul edilir.

[Normalizasyon ve standardizasyon](32_normalizasyon_ve_standardizasyon.md)
