# 40 · Evrişim (convolution)

**Evrişim**, küçük bir ağırlık matrisini (kernel) görüntü üzerinde kaydırıp her konumda iç çarpım almaktır. Aynı deseni görüntünün her yerinde aynı ağırlıklarla arar.

## Neden tam bağlı katman değil?

64 × 64 × 3 = 12.288 girdiyi 32 nörona tam bağlamak 393.216 ağırlık ister. `Conv2d(3, 32, 3)` yalnızca 3 × 3 × 3 × 32 = 864 ağırlık kullanır. İki fikir bunu sağlar:

- **Yerel bağlantı:** Kenar bulmak için uzak pikseller gerekmez.
- **Ağırlık paylaşımı:** Sol üstteki kenarla sağ alttaki kenar aynı kernel ile bulunur.

## Formül

`S(i, j) = Σₘ Σₙ I(i + m, j + n) · K(m, n) + b`

Birden fazla kanal varsa kernel de aynı derinliktedir ve kanallar üzerinden de toplanır. Matematikte evrişim kernel'i ters çevirir. PyTorch'un yaptığı işlem teknik olarak **çapraz korelasyondur**. Kernel öğrenildiği için pratikte fark etmez.

## Adım adım

```text
Görüntü parçası     Kernel (Sobel, dikey kenar)
1  2  0             -1  0  1
0  1  3             -2  0  2
2  1  1             -1  0  1
```

1. Birinci satır: 1·(−1) + 2·0 + 0·1 = −1
2. İkinci satır: 0·(−2) + 1·0 + 3·2 = 6
3. Üçüncü satır: 2·(−1) + 1·0 + 1·1 = −1
4. Toplam: **4**

Sağ taraf soldan parlak olduğu için sonuç pozitiftir. Düz bir bölgede ağırlıkların toplamı 0 olduğundan sonuç 0 çıkar.

```python
import torch
import torch.nn.functional as F

patch = torch.tensor([[1.0, 2, 0], [0, 1, 3], [2, 1, 1]])[None, None]
sobel = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]])[None, None]
print(F.conv2d(patch, sobel))  # tensor([[[[4.]]]])
```

Şekiller `[B, C, H, W]` düzenindedir. `None` ile batch ve kanal eksenleri eklendi.

![Elle yazılmış kernel ile evrişim](images/cnn_convolution.png)

Görseldeki kernel elle yazılmıştır, ağ tarafından öğrenilmemiştir.

## Projedeki kullanımı

Dört blokta ikişer 3 × 3 evrişim vardır. Art arda iki 3 × 3 katman 5 × 5'lik alan görür. C kanal için 18C² ağırlık yeter, tek 5 × 5 katman 25C² ister. Aradaki fazladan ReLU da ifade gücü katar.

İşlem yükü `H × W × k² × C_giriş × C_çıkış` MAC'tır (çarp-topla). İlk katman: 64 × 64 × 9 × 3 × 32 = 3.538.944.

## Sık yapılan hatalar

- `[H, W, C]` düzenini doğrudan vermek. PyTorch `[C, H, W]` bekler.
- "3 × 3 kernel 9 ağırlıktır" demek. Derinlik de sayılır: ilk katmanda bir kernel 27 ağırlıktır.
- Az parametreyi az işlem sanmak. Ağırlıklar her konumda yeniden kullanılır.

## Kendinizi sınayın

1. Aynı parçada kernel'in işaretini ters çevirirseniz sonuç kaç olur, ne anlama gelir?
2. `Conv2d(32, 64, 3)` 32 × 32 çıktıda kaç MAC yapar?

<details><summary>Yanıtlar</summary>

1. −4. Kenarın yönü ters aranır, ReLU sonrası 0 olur. 2. 32 × 32 × 9 × 32 × 64 = 18.874.368.
</details>

[Kernel ve özellik haritası](41_kernel_ve_feature_map.md)
