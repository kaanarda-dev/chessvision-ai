# 51 · Gradient descent

**Gradient descent** (gradyan inişi), ağırlıkları kaybın en hızlı arttığı yönün tersine küçük adımlarla taşır.

`θ ← θ − η ∇L(θ)`

η **öğrenme oranıdır** (learning rate). Gradyan vektörü en dik artış yönünü gösterir, eksi işareti iniş sağlar.

## Adım adım

`L(w) = (w − 3)²`, türev `2(w − 3)`, w₀ = 0, η = 0,1:

| Adım | w | Gradyan | Yeni w |
|---:|---:|---:|---:|
| 1 | 0 | −6 | 0,6 |
| 2 | 0,6 | −4,8 | 1,08 |
| 3 | 1,08 | −3,84 | 1,464 |

w, 3'e yaklaşır. η = 1,1 seçilirse 0 → 6,6 → −1,32 → 8,184 olur ve uzaklaşır.

```python
w = 0.0
for _ in range(50):
    w -= 0.1 * 2 * (w - 3)
print(round(w, 3))  # 3.0
```

## Mini-batch

| Tür | Bir adımda | Pilot epoch'unda adım |
|---|---|---:|
| Tam grup | 4.550 örnek | 1 |
| Mini-batch 64 | 64 örnek | 72 (sonuncusu 6 örnek) |
| Stokastik | 1 örnek | 4.550 |

Mini-batch gradyanı tam gradyanın gürültülü tahminidir. Rastgele örneklemede gürültünün standart sapması kabaca `1/√B` ile azalır. 64'ten 256'ya çıkmak hesabı dört katına çıkarır, gürültüyü yalnızca yarılar.

Grup boyutunu değiştirmek epoch başına adım sayısını da değiştirir. Bu yüzden Faz 7 deneylerinde grup boyutu sabit kalacaktır.

## Küçük veri deneyi neyi gösterir?

39 eğitim karesini ezberletmek "gradyan, kayıp, etiket ve güncelleme birbirine doğru bağlı mı?" sorusunu yanıtlar. Ağ bunu bile yapamazsa bir hata aramak gerekir. Yapabilmesi **ezberlemedir**, genelleme değildir.

![Küçük deneyin eğrileri](images/cnn_sanity_curves.png)

| Kavram | Soru | Ölçüm |
|---|---|---|
| Ezberleme | Gördüğü örneği biliyor mu? | Eğitim doğruluğu |
| Genelleme | Görmediği örneği biliyor mu? | Doğrulama doğruluğu |

## Sık yapılan hatalar

- Kayıp NaN olduğunda yalnızca daha uzun eğitmek. Önce η düşürülür, girdiler denetlenir.
- Sinir ağında tek ve kesin bir minimum aramak. Yüzey dışbükey değildir.

## Kendinizi sınayın

1. Tabloda dördüncü adımın sonucu nedir?
2. η çok küçükse ne olur?

<details><summary>Yanıtlar</summary>

1. 1,464 + 0,1 · 3,072 = 1,7712. 2. Kararlı ama çok yavaş ilerler, süre bütçesi içinde yetersiz öğrenebilir.
</details>

[AdamW](52_adamw.md)
