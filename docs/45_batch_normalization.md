# 45 · Batch normalization

**BatchNorm**, her kanalı içinde bulunduğu gruptaki ortalama ve varyansla standartlaştırır, sonra öğrenilen ölçek ve kaydırmayı uygular.

`x̂ = (x − μ_B) / √(σ²_B + ε)`,  `y = γ x̂ + β`

Eğitim sırasında önceki katmanların ağırlıkları değiştikçe sonraki katmanın girdi ölçeği de oynar. BatchNorm bu ölçeği düzenler, daha yüksek öğrenme oranlarıyla kararlı eğitim genellikle kolaylaşır.

## Adım adım

Bir kanalın değerleri [2, 4, 6, 8], γ = 1, β = 0:

1. μ = 5
2. σ² = (9 + 1 + 1 + 9)/4 = 5, σ ≈ 2,236
3. x̂ ≈ [−1,342; −0,447; 0,447; 1,342]

2 boyutlu görüntülerde ortalama `B × H × W` değer üzerinden, **her kanal için ayrı** alınır. 32 kanalda 32 μ, 32 σ², 32 γ ve 32 β vardır.

## Eğitim ve değerlendirme modu farklıdır

| | `model.train()` | `model.eval()` |
|---|---|---|
| Kullanılan istatistik | Bu grubun μ, σ² değerleri | Birikmiş hareketli ortalama |
| Hareketli ortalama | Güncellenir | Değişmez |
| Sonuç gruptaki diğer örneklere bağlı mı? | Evet | Hayır |

PyTorch'ta `yeni = 0,9 · eski + 0,1 · grup` kullanılır. Başlangıç 0 ve 1'dir. Yukarıdaki grupta hareketli ortalama 0,5 olur. Hareketli varyans yansız tahmini (20/3 ≈ 6,667) kullanır: 0,9 + 0,667 ≈ 1,567.

```python
import torch

bn = torch.nn.BatchNorm1d(1)
print(bn(torch.tensor([[2.0], [4], [6], [8]])).flatten())
print(bn.running_mean, bn.running_var)  # 0.5 ve 1.5667
```

Tek adımdan sonra eval çıktısı bu yüzden eğitim çıktısından çok farklı olabilir. Küçük veri deneyimizde değerlendirme doğruluğunun eğitim doğruluğunu birkaç adım geriden izlemesinin olası nedeni budur.

## Projedeki etkisi

- Sekiz BatchNorm katmanı 1.920 öğrenilen parametre ve öğrenilmeyen hareketli istatistik içerir. Bu istatistikler `state_dict` ile **kaydedilir**. Checkpoint'te eksik kalırsa eval sonucu bozulur.
- Evrişimde `bias=False` yeterlidir.
- Faz 7'de grup boyutu istatistik gürültüsünü de değiştirir. Üç deneyde aynı tutulacaktır. Son küçük grup (64'lükte 6 örnek) daha gürültülüdür.

## Sık yapılan hatalar

- Tahminde `eval()` çağırmamak.
- `inference_mode()` ile `eval()` işlevini karıştırmak. İlki gradyan kaydını kapatır, katman davranışını değiştirmez.
- Doğrulama verisini train modunda geçirip hareketli istatistiği kirletmek. Bu da bir sızıntıdır.

## Kendinizi sınayın

1. γ = 2, β = 1 olsaydı örneğin ilk çıktısı ne olurdu?
2. Eval modunda tek görüntü verilebilir mi?

<details><summary>Yanıtlar</summary>

1. 2 · (−1,342) + 1 ≈ −1,683. 2. Evet, birikmiş istatistikler kullanılır.
</details>

[Dropout](46_dropout.md)
