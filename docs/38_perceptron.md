# 38 · Perceptron

**Perceptron**, tek nöronlu ve iki sınıflı en basit öğrenen modeldir. Ağırlıklı toplam sıfırdan büyükse 1, değilse 0 der.

`ŷ = 1  (w · x + b > 0)`,  aksi halde `ŷ = 0`

## Geometrik anlamı

`w · x + b = 0` iki boyutta bir doğru, üç boyutta düzlem, daha fazlasında hiperdüzlemdir. w bu yüzeye dik vektördür, b yüzeyi başlangıç noktasından kaydırır. Perceptron uzayı bu yüzeyle ikiye böler.

## Elle AND kapısı

w = [1, 1] ve b = −1,5 seçelim.

| x₁ | x₂ | z | ŷ |
|---:|---:|---:|---:|
| 0 | 0 | −1,5 | 0 |
| 0 | 1 | −0,5 | 0 |
| 1 | 0 | −0,5 | 0 |
| 1 | 1 | 0,5 | 1 |

## Öğrenme kuralı

Yanlış örnekte ağırlıklar hataya göre itilir:

`w ← w + η (y − ŷ) x`,  `b ← b + η (y − ŷ)`

w = [0, 0], b = 0, η = 1 ile başlayalım.

1. x = [1, 1], y = 1: z = 0, ŷ = 0, hata +1. Yeni w = [1, 1], b = 1.
2. x = [0, 1], y = 0: z = 2, ŷ = 1, hata −1. Yeni w = [1, 0], b = 0.

Doğru sınıflandırılan örnekte hata 0'dır, ağırlık değişmez.

```python
import numpy as np

X = np.array([[1, 1], [0, 1], [0, 0], [1, 0]])
y = np.array([1, 0, 0, 0])
w, b = np.zeros(2), 0.0
for epoch in range(20):
    for xi, target in zip(X, y):
        error = target - int(w @ xi + b > 0)
        w, b = w + error * xi, b + error
print([int(w @ xi + b > 0) for xi in X])  # [1, 0, 0, 0]
```

## Sınırı: XOR

XOR'da (0,1) ve (1,0) bir sınıf, (0,0) ve (1,1) diğer sınıftır. Hiçbir tek doğru bunları ayıramaz. Çözüm ara katman eklemektir. ChessVisionNet'te sekiz evrişim katmanı ve bir doğrusal katman bu nedenle art arda dizilir.

## Projedeki karşılığı

Son `Linear(256, 13)` katmanı, aynı 256 özelliğe bakan 13 doğrusal puanlayıcıdır. Perceptron'dan farkı basamak fonksiyonu yerine softmax ve cross-entropy kullanmasıdır. Basamağın türevi hemen her yerde 0 olduğu için geri yayılıma uygun değildir.

## Sık yapılan hatalar

- Doğrusal ayrılamayan veride kuralın eninde sonunda duracağını sanmak. Durmaz.
- Bias'ı unutmak. Karar yüzeyi başlangıç noktasından geçmek zorunda kalır.

## Kendinizi sınayın

1. OR kapısı için uygun bir w ve b bulun.
2. Basamak fonksiyonu neden gradyan ile öğrenmeye uygun değildir?

<details><summary>Yanıtlar</summary>

1. Örneğin w = [1, 1], b = −0,5. 2. Türevi sıfırdır, ağırlığın hangi yönde değişmesi gerektiğini söylemez.
</details>

[Ağırlık ve bias](39_agirlik_ve_bias.md)
