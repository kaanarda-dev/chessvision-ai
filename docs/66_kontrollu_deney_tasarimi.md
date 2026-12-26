# 66 · Kontrollü deney tasarımı

**Kontrollü deney**, sonucu etkileyebilecek etkenlerden yalnızca birini değiştirir. Fark çıkarsa onu o etkene bağlamak daha güvenli olur.

## Faz 7'nin sorusu

"Başka her şey aynıyken artırma profili doğrulama başarısını değiştirir mi?"

| Değişen | Aynı kalan ve nasıl denetlendiği |
|---|---|
| Artırma: NONE, LIGHT, STANDARD | Başlangıç ağırlıkları: tek dosya, her deneyde SHA-256 denetimi |
| | Örnek sırası: epoch başına özet karşılaştırması |
| | Öğrenme oranları: epoch başına karşılaştırma |
| | Veri imzası ve normalizasyon: her açılışta denetim |
| | Dropout: epoch'a özgü ayrı rastgelelik akışı |
| | Optimize edici ve takvim: her deneyde sıfırdan |

**Ayrı rastgelelik akışları** neden gerekli? Artırma ortak üreteçten sayı çekseydi STANDARD daha çok sayı tüketir, dropout'un göreceği sayılar da değişirdi. O zaman iki etken birlikte değişmiş olurdu.

## Üç sonucu karşılaştırmak

| | NONE | LIGHT | STANDARD |
|---|---:|---:|---:|
| Hatalı kare | 0 | 0 | 0 |
| Doğrulama kaybı | 0,00025 | 0,00023 | 0,00016 |

Üç model aynı 975 karede ölçüldüğünden eşli karşılaştırma yapılabilir: yalnızca birinin doğru bildiği kareler sayılır. Burada bu sayı her çift için 0'dır, **ayrıştıracak bilgi yoktur** (p = 1).

Buna **tavan etkisi** denir. Herkesin 100 aldığı bir sınav öğrencileri sıralayamaz. "Artırma işe yaramıyor" da denemez, "STANDARD en iyisi" de. Doğru cümle: *bu doğrulama kümesi üç profili ayırt edemedi.*

## Sıfır hata, sıfır hata oranı değildir

Bağımsız n denemede hiç hata yoksa gerçek hata oranının %95 üst sınırı yaklaşık `3/n` olur.

- Bütün bölüm: 3/975 ≈ %0,31
- Tek sınıf: 3/75 = %4

Aynı tahtadan gelen kareler bağımsız olmadığı için gerçek belirsizlik daha büyüktür. Bu sınır yalnızca **aynı dağılımdan** gelen sentetik kareler için anlamlıdır.

## Kolaylığı ölçmek

Doğrulama bölümünün ne kadar kolay olduğunu, modeli hiç kullanmadan en yakın eğitim karesine bakarak ölçtük:

```python
import numpy as np
import torch
from chessvision.dataset import manifest as io
from chessvision.ml.data.torch_dataset import open_split

root = io.default_root() / "chessvision_v1_20261225_142200_pilot_8d25734c"
data = {}
for split in ("train", "validation"):
    source = open_split(root, split, augmentation="none").source
    pixels = np.stack([source.load(i) for i in range(len(source.rows))])
    labels = np.array([r["class_id"] for r in source.rows])
    data[split] = torch.tensor(pixels).float().flatten(1), labels
(a, ya), (b, yb) = data["train"], data["validation"]
print(round((ya[torch.cdist(b, a).argmin(1).numpy()] == yb).mean(), 4))  # 0.6790
```

## Tek tohumun sınırı

Başka bir tohum başka başlangıç ağırlıkları ve başka bir sıra verir. Tek tohumla, artırmanın etkisini tohumun etkisinden ayıramayız. En az üç tohum gerekir. Tavan etkisi sürerken tohum eklemek de yetmez, önce daha zor bir doğrulama kümesi gerekir.

## Sonucu gördükten sonra ayar değiştirmemek

Sonuca bakıp ayarı değiştirmek, deneyi istenen yanıtı bulana kadar tekrarlamaya dönüşebilir. Yeni fikirler hipotez olarak yazılır ve **yeni** bir deneyde sınanır.

## Kendinizi sınayın

1. LIGHT için batch size 32 kullansaydık ne kaybederdik?
2. Üç tohumla sırasıyla 0, 1, 0 ve 1, 0, 1 hata çıksa kazanan var mıdır?

<details><summary>Yanıtlar</summary>

1. Farkın artırmadan mı batch size'dan mı geldiğini bilemezdik. 2. Bu kadar küçük fark bir kazanan göstermez.
</details>

[Model seçimi](67_model_secimi.md)
