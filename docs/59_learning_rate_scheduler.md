# 59 · Learning rate scheduler

**Scheduler** (öğrenme oranı takvimi) η değerini eğitim boyunca değiştirir. Başta büyük adımlar hızlı ilerleme sağlar. Sonda küçük adımlar iyi bir bölgenin etrafında zıplamayı azaltır.

## Cosine annealing

`η_k = η_min + ½ (η_max − η_min)(1 + cos(πk / T))`

k tamamlanan epoch sayısı, T = 30, η_max = 10⁻³, η_min = 10⁻⁵.

| Epoch | k | η |
|---:|---:|---:|
| 1 | 0 | 1,000·10⁻³ |
| 9 | 8 | 8,362·10⁻⁴ |
| 16 | 15 | 5,050·10⁻⁴ |
| 30 | 29 | 1,271·10⁻⁵ |

![Öğrenme oranı](images/phase7_learning_rate.png)

16\. epoch'ta cos(π/2) = 0 olduğundan η tam ortadadır: `(10⁻³ + 10⁻⁵)/2`. Değer 30. epoch'ta η_min'e çok yakındır ama eşit değildir. Tam 10⁻⁵, 30. epoch bittikten **sonraki** `scheduler.step()` ile oluşur ve kullanılmaz.

```python
import math

for epoch in (1, 9, 16, 30):
    k = epoch - 1
    print(epoch, 1e-5 + 0.5 * (1e-3 - 1e-5) * (1 + math.cos(math.pi * k / 30)))
```

## Sıra

Her epoch'ta önce bütün `optimizer.step()` çağrıları, sonra bir kez `scheduler.step()` yapılır. Kayıttaki `learning_rate` o epoch'ta **kullanılan** değerdir. Üç deneyde bu sütunun aynı olduğu karşılaştırma sırasında denetlenir.

## Kısa denemeler

`--epochs 3` verilirse T de 3 olur. T = 30 kalsaydı kısa eğitim hep yüksek η ile biterdi. Bunun bedeli, 3 epoch'luk bir koşunun 30 epoch'luk koşunun ilk üç epoch'uyla aynı olmamasıdır.

## Sık yapılan hatalar

- Eğitimi sürdürürken takvimin durumunu yüklememek. η yeniden 0,001'e sıçrar.
- T'den uzun eğitmek. PyTorch'ta kosinüs yeniden yükselmeye başlar.

## Kendinizi sınayın

1. Takvimin epoch toplamı neden yaklaşık `30 · (η_max + η_min)/2` değerine yakındır?
2. Durum saklanmadan 25. epoch'tan devam edilirse ne beklersiniz?

<details><summary>Yanıtlar</summary>

1. Kosinüs yarım periyotta simetriktir, ortalaması uçların ortasına yakındır. 2. η büyür, yerleşmiş ağırlıklar yeniden savrulabilir.
</details>

[Epoch ve iteration](60_epoch_ve_iteration.md)
