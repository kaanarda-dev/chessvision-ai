# 44 · Max pooling

**Max pooling** her küçük penceredeki en büyük değeri tutar. `MaxPool2d(2, 2)` yüksekliği ve genişliği yarıya indirir, kanal sayısını değiştirmez. Öğrenilen parametresi yoktur.

## Örnek

```text
1 3 | 2 0
4 2 | 1 5        4 5
----+----   →
0 1 | 7 2        6 7
2 6 | 3 3
```

Sol üst pencere {1, 3, 4, 2} → 4. Sağ alt pencere {7, 2, 3, 3} → 7.

![Max pooling örneği](images/cnn_max_pooling.png)

```python
import torch

x = torch.tensor([[1.0, 3, 2, 0], [4, 2, 1, 5], [0, 1, 7, 2], [2, 6, 3, 3]])
print(torch.nn.functional.max_pool2d(x[None, None], 2)[0, 0])
```

## Ne kazandırır?

- **Hesap:** Alan ¼'e iner. Kanal iki katına çıktığında `C → 2C` evrişimin yükü de sınırlı kalır.
- **Alıcı alan:** Sonraki 3 × 3 kernel girdide iki kat geniş alana bakar.
- **Küçük kaymaya dayanıklılık:** Aynı pencere içinde yer değiştiren tepe değeri çıktıyı değiştirmez. Pencere sınırını aşan kaymada çıktı değişebilir. Tam değişmezlik yoktur.

## Gradyan nasıl geçer?

Gradyan yalnızca en büyük değerin konumuna gider, diğerleri 0 alır. Örnekte sol üst çıktının gradyanı 0,3 ise yalnızca 4'ün yeri 0,3 alır.

## Projede iki tür havuzlama

| Yer | İşlem | Boyut |
|---|---|---|
| Blok 1–3 sonu | MaxPool2d(2) | 64 → 32 → 16 → 8 |
| Blok 4 sonrası | AdaptiveAvgPool2d(1, 1) | 256 × 8 × 8 → 256 × 1 × 1 |

Dördüncü blokta max pooling yoktur. Fil çizgisi gibi küçük ayrıntılar için 8 × 8 çözünürlük korunur. Genel ortalama havuzlama her kanalı tek sayıya özetler. Böylece son katman 213.005 yerine 3.341 parametre ister.

## Sık yapılan hatalar

- Çok havuzlayıp küçük ayrıntıyı kaybetmek.
- Havuzlamanın kanal sayısını azalttığını düşünmek.

## Kendinizi sınayın

1. [32, 64, 64] girdi MaxPool2d(2) sonrası ne olur?
2. Aynı 4 × 4 örnekte ortalama havuzlama sol üstte kaç verir?

<details><summary>Yanıtlar</summary>

1. [32, 32, 32]. 2. (1 + 3 + 4 + 2)/4 = 2,5.
</details>

[Batch normalization](45_batch_normalization.md)
