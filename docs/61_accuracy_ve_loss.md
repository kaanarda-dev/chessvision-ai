# 61 · Accuracy ve loss

**Accuracy** (doğruluk) doğru tahminlerin oranıdır. **Loss** (kayıp) modelin doğru sınıfa verdiği olasılığın ne kadar düşük olduğunu ölçer. Biri kararı, diğeri kararın güvenini görür.

`doğruluk = doğru / toplam`, `kayıp = −(1/N) Σ ln p(doğru sınıf)`

## Aynı doğruluk, farklı kayıp

| Kare | Model 1: p(doğru) | Model 2: p(doğru) |
|---|---:|---:|
| 1 | 0,60 | 0,99 |
| 2 | 0,70 | 0,98 |
| Doğruluk (ikisi de en yüksek sınıf) | %100 | %100 |
| Kayıp | 0,434 | 0,015 |

## Doğruluk neden artar?

Kayıp azalırken doğru sınıfın logiti diğerlerine göre yükselir. Doğru sınıf birinci sıraya geçtiği **anda** o kare doğru sayılır. Doğruluk bu yüzden basamaklı, kayıp ise sürekli değişir. Kayıp azaldığı hâlde doğruluk bir süre sabit kalabilir.

## Doğrulama kaybı neden artabilir?

Eğitim yalnızca eğitim gruplarının kaybını azaltmayı hedefler. Doğrulama kaybı için böyle bir baskı yoktur. Deney A'da 3. epoch'tan 4.'ye:

| | Epoch 3 | Epoch 4 |
|---|---:|---:|
| Eğitim kaybı | 0,0337 | 0,0142 |
| Doğrulama kaybı | 0,0169 | 1,6740 |
| Doğrulama doğruluğu | %100 | %55,28 |

Kaybın büyüklüğü birkaç emin ve yanlış karardan da gelebilir: p = 0,001 olan tek örneğin kaybı 6,9'dur.

![Doğrulama kaybı](images/phase7_val_loss.png)

Eksen logaritmiktir. 10⁻³ ile 10⁻⁴ arasındaki fark görselde büyük görünür ama kararları etkilemez.

## Doğrulama kaybı eğitimden nasıl düşük olabilir?

Seçilen C modelinde üç ayrı sayı vardır:

| Ölçüm | Kayıp |
|---|---:|
| Eğitim, dropout açık ve artırmalı | 0,0009 |
| Aynı eğitim kareleri, eval modu ve artırmasız | 0,00015 |
| Doğrulama, eval modu | 0,00016 |

Birinci sayı daha zor koşulda ölçülür. Ayrıca epoch **boyunca** değişen ağırlıkların ortalamasıdır. Adil karşılaştırma son iki satırdır. Kod bu yüzden seçilen modeli artırmasız eğitim karelerinde yeniden ölçer.

## Kendinizi sınayın

1. Kaybı 0,00016 olan modelin doğru sınıfa verdiği olasılığın geometrik ortalaması kaçtır?
2. Yalnızca doğruluğa bakarak üç deneyi sıralayabilir miyiz?

<details><summary>Yanıtlar</summary>

1. `e^(−0,00016) ≈ 0,99984`. 2. Hayır, üçü de %100'dür.
</details>

[Precision, recall ve F1](62_precision_recall_f1.md)
