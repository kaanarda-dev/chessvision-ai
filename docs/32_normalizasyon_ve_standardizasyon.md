# 32 · Normalizasyon ve standardizasyon

Diskteki 64 × 64 × 3 RGB görüntünün kanal değerleri uint8 türünde 0 ile 255 arasındadır. İki ayrı adımı birbirinden ayıralım.

1. **Ölçekleme** için p değerini float32'ye çevirip 255'e böleriz. x = p / 255 ile değerler 0–1 aralığına taşınır.
2. **Standardizasyon** için her kanalın eğitim ortalamasını çıkarıp eğitim standart sapmasına böleriz. z = (x − μ) / σ sonucunda negatif değerler normaldir.

Pilotun 4.550 eğitim görüntüsünde her kanal için 4.550 × 64 × 64 = 18.636.800 değer sayıldı. N değerin ortalaması μ = Σxᵢ / N, standart sapması σ = √(Σxᵢ² / N − μ²) ile hesaplanır. Yuvarlamadan kaynaklanan küçük hatalar son karekökten önce sınırlandırılır.

| Kanal | Ortalama | Standart sapma |
|---|---:|---:|
| R | 0,585573 | 0,310810 |
| G | 0,587281 | 0,273337 |
| B | 0,562853 | 0,255162 |

Kırmızı kanal için p = 128 alırsak x ≈ 0,502 ve z ≈ −0,269 olur. Görselleştirme için p ≈ 255 × (zσ + μ) ile geri döneriz. Aralığı sınırlandırır, yuvarlar ve uint8'e çeviririz.

## İşlem sırası

PNG → RGB uint8 → eğitim artırması → float32 → 255'e bölme → kanal standardizasyonu → isteğe bağlı CHW.

Gama veya JPEG işlemlerini standardizasyondan sonra uygularsak aynı matematik geçerli olmaz. `Normalizer.apply` yalnızca uint8 kabul eder. Böylece çıktısını yanlışlıkla ikinci kez girdi olarak kullanmak hata verir.

Her sürüm kendi eğitim istatistiklerini kullanır. Doğrulama ve test görüntülerini bu hesaba katmak değerlendirme dağılımını eğitim sürecine taşır. Eğitimden elde edilen değerler üç bölümde de sabit kullanılır.

[Batch ve epoch](33_batch_ve_epoch.md)
