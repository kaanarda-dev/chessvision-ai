# 60 · Epoch ve iteration

- **Batch:** birlikte işlenen örnekler. Bizde 64.
- **Iteration** (adım): bir batch ile yapılan bir ağırlık güncellemesi.
- **Epoch:** eğitim bölümündeki her örneğin bir kez kullanılması.

`epoch başına adım = ⌈4.550 / 64⌉ = 72`, `toplam adım = 30 × 72 = 2.160`

Ağ eğitim boyunca `30 × 4.550 = 136.500` görünüm işler. Farklı özgün kare sayısı yine 4.550'dir. Artırma yeni kare değil, aynı karenin yeni görünümünü üretir.

## Her epoch gerçekten farklı mı?

Sıra `(tohum, veri sürümü, epoch)` ile belirlenir. Her epoch'taki sıra farklıdır, ama üç deneyde **aynı epoch'un sırası aynıdır**. Kod sıranın SHA-256 özetini kaydeder. Özetler deneyler arasında eşleşmezse karşılaştırma reddedilir. Her örneğin epoch başına tam bir kez geldiği de denetlenir.

Artırma profili ise görünümleri değiştirir:

| Deney | Değişmeden kalan görünüm |
|---|---:|
| A NONE | %100 |
| B LIGHT | %65,5 |
| C STANDARD | %22,6 |

## Süreler

| Ölçüm | A | B | C |
|---|---:|---:|---:|
| 1. epoch | 20,6 sn | 18,7 sn | 18,7 sn |
| Sonraki epoch ortalaması | 3,0 sn | 3,0 sn | 3,1 sn |
| Eğitim hızı, 2–30. epoch | 1.705 görüntü/sn | 1.666 görüntü/sn | 1.607 görüntü/sn |

İlk epoch yavaştır, çünkü Windows dört worker sürecini açar, önbellek ilk kez dolar ve CUDA hazırlanır. İlk epoch'un hızını sürekli hız gibi raporlamak yanıltıcı olur.

## Kaç epoch yeterli?

İlk %100 doğrulama doğruluğu A'da 3., B'de 6. ve C'de 5. epoch'ta görüldü. Sonraki epoch'larda yine düşüşler oldu. 13. epoch'tan sonra üç deney de %100'de kaldı. Bütçe önceden 30 olarak belirlendiği için erken durdurulmadı.

## Kendinizi sınayın

1. Batch 128 olsaydı epoch başına kaç adım olurdu?
2. İki deneyde epoch sayısı aynı, batch farklıysa güncelleme sayısı aynı mıdır?

<details><summary>Yanıtlar</summary>

1. ⌈4.550/128⌉ = 36. 2. Hayır. Bu yüzden batch size kontrollü deneyde sabit tutulur.
</details>

[Accuracy ve loss](61_accuracy_ve_loss.md)
