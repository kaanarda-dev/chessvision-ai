# 56 · Training loop

**Training loop** (eğitim döngüsü), veriyi gruplar hâlinde ağdan geçirip ağırlıkları güncelleyen koddur. Bizim sürümümüz `ml/training/trainer.py` içindeki `train_epoch` işlevidir.

## Çekirdek

```python
import torch
from torch import nn

torch.manual_seed(0)
model = nn.Linear(4, 3)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
x, y = torch.randn(6, 4), torch.tensor([0, 1, 2, 0, 1, 2])

model.train()
for step in range(20):
    optimizer.zero_grad(set_to_none=True)  # 1. eski gradyanı sil
    loss = nn.functional.cross_entropy(model(x), y)  # 2. ileri geçiş
    loss.backward()  # 3. gradyan hesapla
    optimizer.step()  # 4. ağırlığı güncelle
```

`zero_grad` unutulursa PyTorch yeni gradyanı eskisinin üstüne **ekler**. Program hata vermez, eğitim sessizce bozulur.

## Kaybı doğru ortalamak

4.550 örnek 64'lük gruplara bölününce 71 tam grup ve 6 örneklik bir son grup kalır: `71 × 64 + 6 = 4.550`. Son grubu atmıyoruz (`drop_last=False`).

Grup ortalamalarının düz ortalaması 6 örneğe 64 örnek kadar ağırlık verirdi. Doğrusu örnek sayısıyla ağırlıklandırmaktır:

`L_epoch = Σ (L_grup · n_grup) / Σ n_grup`

Örnek: 3 örnekte kayıp 1,0 ve 1 örnekte 5,0 olsun. Düz ortalama 3,0, doğru ortalama `(3·1 + 1·5)/4 = 2,0`.

## Bozuk değerlere karşı koruma

Kayıp veya gradyan normu NaN ya da sonsuz olursa `optimizer.step()` çağrılmadan `NonFiniteError` oluşur. Bozuk bir güncelleme bütün ağırlıkları NaN yapabileceği için denetim güncellemeden **önce** gelir.

## CPU ve GPU eşitlemesi

GPU işleri kuyruğa alır ve Python beklemeden devam eder. `loss.item()` gibi bir çağrı kuyruğun bitmesini bekletir. Güvenlik denetimi zaten bir bekleme gerektirir. Kayıp, norm ve doğru sayısı bu yüzden **tek** aktarımda alınır, ilerleme satırı ek bekleme yaratmaz.

## Değerlendirme döngüsü

`evaluate` işlevi `model.eval()` ve `torch.inference_mode()` kullanır. Dropout kapanır, BatchNorm birikmiş istatistikleri kullanır ve ağırlık değişmez. Bir test, değerlendirmeden önceki ve sonraki ağırlıkların aynı olduğunu denetler.

## Sık yapılan hatalar

- Doğrulamadan sonra `model.train()` çağırmayı unutmak.
- `scheduler.step()` çağrısını grup başına yapmak. Bizim takvimimiz epoch başına ilerler.

## Kendinizi sınayın

1. Doğrulama sırasında `model.train()` açık kalırsa ne olur?
2. `zero_grad` unutulursa ikinci adımın gradyanı neye eşittir?

<details><summary>Yanıtlar</summary>

1. Dropout rastgele özellik siler ve BatchNorm istatistikleri doğrulama verisiyle güncellenir. Hem ölçüm bozulur hem veri sızar. 2. Birinci ve ikinci adım gradyanlarının toplamına.
</details>

[Learning rate](57_learning_rate.md)
