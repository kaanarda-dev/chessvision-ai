# 49 · Cross-entropy kaybı

**Cross-entropy**, modelin doğru sınıfa verdiği olasılığın negatif logaritmasıdır. Doğru sınıfa yüksek olasılık verildiğinde küçülür, emin olunan yanlışta hızla büyür.

`L = −ln(p_doğru) = −z_doğru + ln Σ_j exp(z_j)`

Kaynağı **en büyük olabilirliktir**: gözlenen etiketlerin olasılığını en çoklamak, logaritmalarının negatif toplamını en aza indirmekle aynıdır.

## Adım adım

Logitler [2, 1, 0], olasılıklar [0,665; 0,245; 0,090]:

| Doğru sınıf | Kayıp |
|---:|---:|
| 0 | −ln 0,665 = 0,408 |
| 1 | −ln 0,245 = 1,408 |
| 2 | −ln 0,090 = 2,408 |

Grup kaybı örneklerin ortalamasıdır.

## Başlangıç denetimi

13 sınıfa eşit olasılık veren modelin kaybı `ln 13 ≈ 2,565`'tir. Eğitimsiz ağımızın ilk kaybı buna yakın olmalıdır. `gradient-check` ikisini yan yana yazar.

## Neden logit bekler?

`log(softmax(z))` iki adımda hesaplanırsa çok küçük olasılık 0'a yuvarlanıp `−∞` verebilir. PyTorch ikisini tek kararlı ifadede birleştirir. Modele softmax eklenirse kayıp softmax'ı ikinci kez uygular. Örneğimizde ilk satırın kaybı 0,408 yerine yaklaşık 0,797 olur ve mükemmel tahminde bile sıfıra inemez.

```python
import torch
import torch.nn.functional as F

z, y = torch.tensor([[2.0, 1, 0]]), torch.tensor([0])
print(F.cross_entropy(z, y))  # 0.4076, doğru
print(F.cross_entropy(z.softmax(1), y))  # yanlış kullanım
```

Etiket `int64` sınıf numarasıdır. One-hot vektör gerekmez.

## Gradyanı çok sadedir

`∂L/∂z_i = p_i − y_i`  (y one-hot)

Doğru sınıf 0 için: [0,665 − 1; 0,245; 0,090] = [−0,335; 0,245; 0,090]. Doğru logit yukarı, diğerleri aşağı itilir. Tahmin mükemmelleştikçe gradyan sıfıra gider.

## Kayıp ve doğruluk farklı şeyler söyler

Doğruluk yalnızca en büyük sınıfa bakar. Kayıp ne kadar emin olunduğunu da ölçer. Doğruluk sabitken kayıp artıyorsa model yanlışlarında daha emin hâle geliyor olabilir. Faz 7'de ikisini birlikte izleyeceğiz.

## Sık yapılan hatalar

- Softmax çıktısı vermek.
- Etiketi float yapmak.
- Sınıf numaralarının sırasını değiştirmek. Kayıp bunu fark edemez, model yanlış adları öğrenir.

## Kendinizi sınayın

1. p_doğru = 0,5 ise kayıp kaçtır?
2. Kayıp neden 0'ın altına inemez?

<details><summary>Yanıtlar</summary>

1. 0,693. 2. Olasılık en fazla 1'dir ve −ln 1 = 0.
</details>

[Geri yayılım](50_backpropagation.md)
