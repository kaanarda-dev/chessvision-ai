# 57 · Learning rate

**Learning rate** (öğrenme oranı, η) her güncellemenin büyüklüğünü ölçekler. Faz 7'de başlangıç değeri `0,001`'dir.

## Çok küçük, uygun, çok büyük

`L(w) = (w − 3)²` için w₀ = 0 ile beş adım:

| η | w₅ | Yorum |
|---:|---:|---|
| 0,01 | 0,288 | Doğru yönde ama yavaş |
| 0,1 | 2,017 | Yaklaşıyor |
| 1,1 | 10,465 | Hedeften uzaklaşıyor |

```python
for lr in (0.01, 0.1, 1.1):
    w = 0.0
    for _ in range(5):
        w -= lr * 2 * (w - 3)
    print(lr, round(w, 3))
```

## AdamW'de η neyi belirler?

Düz gradyan inişinde adım `η · g` olur. AdamW gradyanı kendi ölçeğine böldüğünden adımın büyüklüğü kabaca **η kadardır**. Gradyan 0,002 de olsa 2 de olsa ilk adım yaklaşık 0,001'dir. Bu yüzden 0,001 çok farklı ağlarda makul bir başlangıç noktasıdır.

## Deneylerde gördüğümüz

Öğrenme oranının yüksek olduğu ilk 12 epoch'ta doğrulama doğruluğu üç deneyde de sert biçimde düştü. 13. epoch'tan sonra üçünde de %100'de kaldı.

| Deney | En düşük değer (3. epoch ve sonrası) | Epoch | O epoch'taki η |
|---|---:|---:|---:|
| A NONE | %55,28 | 4 | 9,76·10⁻⁴ |
| B LIGHT | %83,18 | 9 | 8,36·10⁻⁴ |
| C STANDARD | %77,74 | 3 | 9,89·10⁻⁴ |

Bu tablo η ile dalgalanmanın **aynı dönemde** görüldüğünü gösterir, nedenin η olduğunu kanıtlamaz. Eğitim ilerledikçe ağırlıklar da olgunlaşır. Ayırmak için sabit η ile ayrı bir deney gerekirdi. Faz 7'de ayar araması kapsam dışıydı, bu yüzden yapılmadı.

## Sık yapılan hatalar

- Kayıp dalgalanınca hemen mimariyi değiştirmek.
- Batch size'ı değiştirip η'yi hiç düşünmemek. Gradyan gürültüsü ve adım sayısı birlikte değişir.

## Kendinizi sınayın

1. η = 0,5 olsaydı örnek fonksiyonda w₁ kaç olurdu?
2. Gradyanı 1.000 kat büyütmek düz gradyan inişini ve AdamW'yi aynı ölçüde etkiler mi?

<details><summary>Yanıtlar</summary>

1. `0 − 0,5 · (−6) = 3`, tek adımda hedef. 2. Hayır. Düz inişte adım 1.000 kat büyür, AdamW'de neredeyse değişmez.
</details>

[Weight decay](58_weight_decay.md)
