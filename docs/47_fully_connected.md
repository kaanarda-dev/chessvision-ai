# 47 · Tam bağlı katman (fully connected)

**Tam bağlı katmanda** her çıktı bütün girdilere bağlıdır: `z = Wx + b`. ChessVisionNet'te evrişimlerin çıkardığı 256 özelliği 13 sınıf puanına çevirir.

## Matris olarak

W: 13 × 256, x: 256 × 1, b: 13 × 1 → z: 13 × 1. Her satır bir sınıfın "ne aradığını" anlatan vektördür. `z_c = w_c · x + b_c` satırla özelliklerin iç çarpımıdır.

## Küçük örnek

İki özellik, üç sınıf:

```text
W = [ 1  0 ]    x = [2]    b = [ 0 ]
    [ 0  1 ]        [1]        [ 0 ]
    [-1  1 ]                   [ 1 ]
```

- z₀ = 1·2 + 0·1 + 0 = 2
- z₁ = 0·2 + 1·1 + 0 = 1
- z₂ = −1·2 + 1·1 + 1 = 0

Logitler [2, 1, 0]. Sonraki derste bunları olasılığa çevireceğiz.

```python
import torch

W = torch.tensor([[1.0, 0], [0, 1], [-1, 1]])
print(W @ torch.tensor([2.0, 1]) + torch.tensor([0.0, 0, 1]))
```

PyTorch grup için satır düzeni kullanır: X `[B, 256]`, çıktı `X Wᵀ + b`, yani `[B, 13]`.

## Neden önce ortalama alıyoruz?

| Yol | Girdi | Parametre |
|---|---:|---:|
| 256 × 8 × 8 doğrudan düzleştirme | 16.384 | 213.005 |
| Global ortalama + Flatten | 256 | **3.341** |

Global ortalama konum bilgisini özetler. Taş karenin içinde bir iki piksel kaydığında özellik vektörünün daha az değişmesi beklenir. Bedeli, ince konum ilişkilerinin yalnızca evrişim katmanlarında temsil edilmesidir.

## Logit nedir?

Son katmanın ham puanına **logit** denir. Sınırı yoktur, negatif olabilir, toplamı 1 değildir. `model(x)` logit döndürür. Olasılık için ayrı `predict_probabilities(model, x)` vardır.

## Sık yapılan hatalar

- `Flatten` ile batch eksenini de düzleştirmek. `nn.Flatten()` ilk ekseni korur.
- Son katmandan sonra ReLU veya Softmax eklemek.

## Kendinizi sınayın

1. 512 özellikten 13 sınıfa kaç parametre gerekir?
2. b₂ = 3 olsaydı örnekte hangi sınıf kazanırdı?

<details><summary>Yanıtlar</summary>

1. 512 × 13 + 13 = 6.669. 2. z₂ = 2 olur, sınıf 0 ile eşitlenir.
</details>

[Softmax](48_softmax.md)
