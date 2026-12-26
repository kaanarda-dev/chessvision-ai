# 67 · Model seçimi

**Model seçimi**, hangi deneyin hangi epoch'unun kullanılacağına karar vermektir. Kural, sonuçlar görülmeden **önce** yazılmalıdır.

## Kuralımız

1. En yüksek doğrulama makro F1
2. Eşitse en düşük doğrulama kaybı
3. Eşitse en yüksek doğrulama doğruluğu
4. Eşitse en erken epoch

```python
from chessvision.ml.training.metrics import selection_key

rows = [
    dict(epoch=1, val_macro_f1=0.9, val_loss=0.3, val_accuracy=0.9),
    dict(epoch=2, val_macro_f1=0.9, val_loss=0.2, val_accuracy=0.9),
]
print(max(rows, key=selection_key)["epoch"])  # 2
```

## Uygulama

| | NONE | LIGHT | STANDARD |
|---|---:|---:|---:|
| Makro F1'i 1,0 olan epoch sayısı | 22 | 21 | 24 |
| Seçilen epoch | 30 | 30 | 28 |
| Makro F1 | 1,00000 | 1,00000 | 1,00000 |
| Doğrulama kaybı | 0,000254 | 0,000231 | 0,000159 |

Çok sayıda epoch birinci ölçütte eşitti, kararı ikinci ölçüt verdi. Kural **C, epoch 28** modelini gösterir.

## Bu karar ne kadar güçlü?

Zayıftır. Kayıp farkı 0,0001'in altındadır ve üç model her kareye aynı etiketi verir. C, Faz 8'e taşınacak **ön adaydır**, artırmanın kazananı değildir. C'yi seçmenin makul bir yan gerekçesi, daha çeşitli görünümlerle eğitilmiş olmasıdır. Bunun gerçek ekranda yarar sağladığı **ölçülmedi**.

## Erken durdurma ne derdi?

Yedi epoch iyileşme olmazsa durma kuralı A ve B'yi 23. epoch'ta durdururdu, C'yi durdurmazdı. Bu yalnızca kaydedildi, uygulanmadı. A ve B daha sonra 0,0001'den küçük kayıp iyileşmeleri gösterdi, yani erken durdurmak kararları değiştirmezdi.

## Test bölümüyle ilişkisi

| Yapılabilir | Yapılamaz |
|---|---|
| Seçilen tek modeli Faz 8'de bir kez ölçmek | Üç modeli testte ölçüp en iyisini almak |
| Sonucu olduğu gibi raporlamak | Sonuca bakıp eğitimi tekrarlamak |

Test bölümü de aynı üretim planından gelir, yani büyük olasılıkla aynı tavanla karşılaşırız. Gerçek ekran için bilgi, görülmemiş taş stilleri ve elle doğrulanmış gerçek kareler ister.

## Kendinizi sınayın

1. Kuralı sonuçları gördükten sonra yazmak neden sorunludur?
2. Doğrulama sonucuna neden "test başarısı" denmez?

<details><summary>Yanıtlar</summary>

1. İstenen modeli seçtiren bir kural her zaman bulunabilir. 2. Epoch'u o bölüme bakarak seçtik, ölçüm bağımsız değildir.
</details>

[Sonraki ders: Alan kayması](68_domain_shift.md)
