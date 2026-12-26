# 48 · Softmax

**Softmax** logitleri toplamı 1 olan pozitif sayılara dönüştürür.

`p_i = exp(z_i) / Σ_j exp(z_j)`

## Adım adım

z = [2, 1, 0]

1. Üsler: 7,389; 2,718; 1
2. Toplam: 11,107
3. Olasılıklar: **0,665; 0,245; 0,090**

Üs alma farkları büyütür. İki sınıfın oranı `p_i / p_j = exp(z_i − z_j)` olduğundan yalnızca **farklar** önemlidir. Tüm logitlere 100 eklemek sonucu değiştirmez.

## Sayısal kararlılık

`exp(1000)` taşar. En büyük logit çıkarılırsa sonuç aynı kalır, en büyük üs 1 olur.

```python
import torch


def stable(z):
    e = (z - z.max()).exp()
    return e / e.sum()


z = torch.tensor([2.0, 1, 0])
print(stable(z), stable(z + 1000))
```

## Projedeki yeri

`forward` softmax uygulamaz. İki nedeni var:

1. `CrossEntropyLoss` içinde kararlı log-softmax zaten bulunur.
2. En büyük sınıfı bulmak için softmax gerekmez, sıralama değişmez.

Gösterim ve ileride güven eşiği için `predict_probabilities` kullanılır. Bu fonksiyon modeli geçici olarak eval moduna alır ve gradyan kaydını kapatır.

## Güven ile doğruluk aynı değildir

0,95'lik softmax "yüzde 95 doğru" anlamına gelmez. Bunun için **kalibrasyon** ölçümü gerekir. Ağ hiç görmediği bir tahtada da yüksek sayı üretebilir, çünkü 13 sınıfın toplamı her zaman 1 olmak zorundadır ve "bilmiyorum" seçeneği yoktur. Rastgele ağırlıklı ağımızın çıktısı 1/13 ≈ 0,077 civarındadır.

## Sık yapılan hatalar

- Softmax'ı iki kez uygulamak (modelde ve kayıpta).
- `dim` seçimini karıştırmak. `[B, 13]` için sınıf ekseni `dim=1`'dir.

## Kendinizi sınayın

1. Bütün logitler eşitse 13 sınıfta her olasılık kaçtır?
2. z = [2, 1, 0] iki katına çıkarsa ilk olasılık artar mı?

<details><summary>Yanıtlar</summary>

1. 1/13. 2. Evet, farklar büyür: yaklaşık 0,867.
</details>

[Cross-entropy](49_cross_entropy_loss.md)
