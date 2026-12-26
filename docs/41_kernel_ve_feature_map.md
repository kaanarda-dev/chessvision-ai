# 41 · Kernel ve özellik haritası

**Kernel** (filtre) aranan küçük desendir. **Özellik haritası** (feature map) kernel'in görüntünün her konumunda verdiği tepkidir. Parlak nokta "desen burada güçlü" demektir.

## Boyutlar

`Conv2d(3, 32, 3)` ağırlığı `[32, 3, 3, 3]` biçimindedir: 32 kernel, her biri 3 kanal derinliğinde, 3 × 3. Çıktı 32 haritadır: `[B, 32, 64, 64]`. Kural: **çıkış kanalı sayısı = kernel sayısı**.

| Blok | Çıktı | Kanal | Uzamsal boyut |
|---|---|---:|---|
| Girdi | 3 × 64 × 64 | 3 | Tam |
| 1 | 32 × 32 × 32 | 32 | ½ |
| 2 | 64 × 16 × 16 | 64 | ¼ |
| 3 | 128 × 8 × 8 | 128 | ⅛ |
| 4 | 256 × 8 × 8 | 256 | ⅛ |

Derinleştikçe "nerede" bilgisi azalır, "ne" bilgisi için kanal artar.

## İç çarpım olarak kernel

Kernel'i ve altındaki parçayı 27 boyutlu iki vektör gibi düşünün. Tepki `w · x = |w| |x| cos θ` olur. Parça kernel'e benzedikçe açı küçülür, tepki büyür. Parlak bölgeler |x| nedeniyle de büyük tepki verebilir. Standardizasyon ve BatchNorm bu ölçek etkisini azaltır.

## Haritaları incelemek

```powershell
.\.venv\Scripts\python.exe -m chessvision model inspect --dataset $ver
```

1–4 tuşları blokları, 5 kernel'leri, W ağırlık kaynağını değiştirir. Ara çıktılar **forward hook** ile okunur: katman çalıştığında çağrılan ve işimiz bitince kaldırılan küçük bir fonksiyon. Kaldırılmayan hook belleği doldurabilir.

```python
import torch
from chessvision.ml.diagnostics.visualization import capture
from chessvision.ml.models.registry import build_model

model = build_model().eval()
with capture(model, ["block1", "block4"]) as found, torch.inference_mode():
    model(torch.zeros(1, 3, 64, 64))
print({name: tuple(x.shape) for name, x in found.items()})
```

![Rastgele ağırlıklarla birinci blok](images/cnn_block1_random.png)

## Rastgele ağırlık uyarısı

Yukarıdaki haritalarda taşın dış hattı seçilebilir. Bunun nedeni öğrenme değildir. Rastgele kernel de girdinin uzamsal yapısını taşır. "Ağ atın başını buldu" demek için eğitilmiş model ve ölçüm gerekir. Görsellerde her harita kendi en küçük ve en büyük değerine göre ölçeklenir. İki haritanın parlaklığı birbiriyle karşılaştırılamaz.

## Sık yapılan hatalar

- Kernel ile özellik haritasını karıştırmak: biri ağırlık, diğeri çıktı.
- Tek bir güzel harita seçip ağın ne öğrendiğini anlatmak.
- 256 kanalı 256 insan kavramı sanmak.

## Kendinizi sınayın

1. `block2.conv1` ağırlığının biçimi nedir?
2. Aynı görüntü iki kez verilirse eval modunda haritalar değişir mi?

<details><summary>Yanıtlar</summary>

1. [64, 32, 3, 3]. 2. Hayır. Ağırlıklar ve BatchNorm istatistikleri sabittir, dropout kapalıdır.
</details>

[Stride ve padding](42_stride_ve_padding.md)
