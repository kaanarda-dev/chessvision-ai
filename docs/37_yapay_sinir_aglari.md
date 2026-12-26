# 37 · Yapay sinir ağları

**Yapay sinir ağı**, girdiyi çıktıya dönüştüren ve sayısal ayarları (ağırlıkları) veriden öğrenen bir fonksiyondur. ChessVisionNet için girdi 64 × 64 RGB kare, çıktı 13 sınıfın puanıdır: `f(x; θ) → 13 sayı`. θ, ağdaki 1.176.557 ağırlığın tamamıdır.

## Neden kural yazmıyoruz?

"At, boynu eğik olan taştır" kuralını piksellerle yazmak zordur. Tema, taş stili ve çözünürlük değiştikçe kural bozulur. Ağda kuralı biz yazmayız. Etiketli örnekleri ve "ne kadar yanıldın" ölçüsünü (kayıp) veririz, ayarları optimizasyon bulur.

## Bir nöron ne yapar?

Nöron girdileri ağırlıklarla çarpıp toplar, bias ekler ve sonucu doğrusal olmayan bir fonksiyondan geçirir.

`z = w · x + b`, ardından `a = ReLU(z) = max(0, z)`

Örnek: x = [0,8; 0,2; 0,5], w = [0,6; −0,4; 0,9], b = −0,3

1. Çarpımlar: 0,48; −0,08; 0,45
2. Toplam: 0,85
3. Bias ile: z = 0,55
4. ReLU: a = 0,55

`w · x` lineer cebirdeki **iç çarpımdır**. Girdi, ağırlık vektörüyle aynı yöndeyse büyür. Nöron bu yüzden bir "benzerlik ölçer" gibi düşünülebilir.

## Katman bir matris çarpımıdır

Aynı girdiye bakan 13 nöronun ağırlıklarını satır satır dizersek W matrisi oluşur: `z = Wx + b`. ChessVisionNet'in son katmanında W 13 × 256, x 256 boyutludur. Çıktı 13 boyutlu olur.

```python
import torch

x = torch.tensor([0.8, 0.2, 0.5])
w = torch.tensor([0.6, -0.4, 0.9])
print(torch.relu(w @ x - 0.3))  # tensor(0.5500)
```

## Neden doğrusal olmayan fonksiyon gerekir?

İki doğrusal katman art arda gelirse `W₂(W₁x) = (W₂W₁)x` olur, yani tek katmana iner. Aradaki ReLU bu sadeleşmeyi engeller. Derinlik ancak o zaman yeni ifade gücü sağlar.

## Özelliklerin katman katman oluşması

İlk katmanlar küçük bir bölgeye bakar, kenar ve renk geçişi gibi desenlere tepki verebilir. Sonraki katmanlar bu tepkileri birleştirir. Eğitimden önce ağırlıklar rastgeledir. Bu sürümdeki ağ henüz taş kavramlarını öğrenmiş değildir.

## Sık yapılan hatalar

- Ağın "beyin gibi düşündüğünü" varsaymak. Yapılan iş matris çarpımı ve türev hesabıdır.
- Parametre sayısını başarı göstergesi saymak.
- Rastgele ağırlıklı ağın çıktısını tahmin gibi yorumlamak.

## Kendinizi sınayın

1. Yukarıdaki nöronda b = −1 olsaydı çıktı ne olurdu?
2. ReLU'ları kaldırırsak dört blokluk ağ neye dönüşürdü?
3. Son katmanın W matrisi neden 13 satırlıdır?

<details><summary>Yanıtlar</summary>

1. z = −0,15 olduğu için çıktı 0 olur. 2. Eğitim sırasındaki BatchNorm ve max pooling dışında doğrusal bir dönüşüme. 3. Her sınıf için bir puan üretildiğinden.
</details>

[Perceptron](38_perceptron.md)
