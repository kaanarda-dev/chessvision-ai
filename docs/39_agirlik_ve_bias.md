# 39 · Ağırlık ve bias

**Ağırlık** bir girdinin sonuca etkisini, **bias** girdiden bağımsız kaymayı belirler. İkisi de öğrenilen parametredir. `z = w · x + b` ifadesinde w eğimi, b eşiği ayarlar.

## Sayısal örnek

x = 0,4 ve w = 2 iken z = 0,8. b = −1 eklenirse z = −0,2 olur ve ReLU nöronu susturur. Bias, nöronun hangi düzeyden sonra tepki vereceğini kaydırır.

## ChessVisionNet'te kaç tane var?

| Bölüm | Hesap | Parametre |
|---|---|---:|
| Evrişimler | 9 × giriş × çıkış, 8 katman | 1.171.296 |
| BatchNorm | 2 × kanal, 8 katman | 1.920 |
| Son katman | 256 × 13 + 13 | 3.341 |
| Toplam | | **1.176.557** |

Evrişimlerde `bias=False` kullanılır. Hemen ardından gelen BatchNorm ortalamayı çıkarır, yani evrişimin bias'ını siler. Sonra kendi kaydırma parametresini (β) ekler. Evrişim bias'ı bu yapıda etkisizdir.

## Başlangıç ağırlıkları neden önemlidir?

**Hepsi sıfırsa** aynı katmandaki nöronlar aynı çıktıyı ve aynı gradyanı alır, hep özdeş kalır. Buna simetri sorunu denir. **Çok büyükse** sinyal katmanlarda patlar, **çok küçükse** söner.

Bağımsız, sıfır ortalamalı w ve x için `Var(z) = n · Var(w) · E[x²]`. ReLU simetrik girdinin yaklaşık yarısını sıfırlar, ikinci momenti ½ katına indirir. Varyansı korumak için gereken:

`Var(w) = 2 / n`,  yani `std = √(2 / n)`

Bu **Kaiming (He) başlatmasıdır**. Projede n olarak `fan_out = çıkış kanalı × 3 × 3` alınır. Bu seçim geri yayılan gradyanın varyansını korumayı hedefler. `fan_in` ise ileri sinyali hedefler. Aradaki farkı büyük ölçüde BatchNorm giderir.

`block4.conv2` için n = 256 × 9 = 2.304 ve std = √(2 / 2304) ≈ 0,0295.

| Parametre | Başlangıç | Gerekçe |
|---|---|---|
| Conv2d | Normal(0, √(2/fan_out)) | ReLU ile uyumlu varyans |
| BatchNorm γ, β | 1 ve 0 | Başta yalnızca normalleştirme |
| Linear ağırlığı | Normal(0, 0,01) | İlk logitler sıfıra yakın, tahmin neredeyse eşit dağılımlı |
| Linear bias | 0 | Hiçbir sınıfa önyargı yok |

Son satırların sonucu denetlenebilir: ilk kayıp `ln(13) ≈ 2,565` civarında olmalıdır.

```python
import torch
from chessvision.ml.models.registry import build_model

a, b, c = build_model(seed=42), build_model(seed=42), build_model(seed=7)
print(torch.equal(a.classifier.weight, b.classifier.weight))  # True
print(torch.equal(a.classifier.weight, c.classifier.weight))  # False
```

`build_model` kendi rastgele üretecini kullanır, genel PyTorch durumunu değiştirmez. Faz 7'deki üç deney bu sayede özdeş ağırlıklarla başlayabilir.

## Sık yapılan hatalar

- BatchNorm'dan önce bias bırakmak: 960 gereksiz parametre.
- Tüm ağırlıkları sıfırlamak.
- Tekrarlanabilirlik için yalnızca veri sırasını sabitleyip başlangıç ağırlıklarını unutmak.

## Kendinizi sınayın

1. `Conv2d(64, 128, 3, bias=False)` kaç parametre içerir?
2. İlk kayıp 2,565 yerine 9 çıkarsa ne düşünürsünüz?

<details><summary>Yanıtlar</summary>

1. 9 × 64 × 128 = 73.728. 2. Ağ rastgele olduğu halde aşırı emin yanlış tahmin yapıyor. Başlatma, girdi ölçeği veya etiketler incelenmelidir.
</details>

[Evrişim](40_convolution.md)
