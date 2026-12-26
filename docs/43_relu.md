# 43 · ReLU

**ReLU** (Rectified Linear Unit) negatif değerleri sıfırlar, pozitifleri olduğu gibi geçirir.

`ReLU(x) = max(0, x)`,  türevi `x > 0 için 1`, `x < 0 için 0`

x = 0'da türev tanımsızdır. PyTorch orada 0 kullanır.

![ReLU örneği](images/cnn_relu.png)

## Neden kullanıyoruz?

1. **Doğrusallığı bozar.** Aksi halde ardışık katmanlar tek matrise iner.
2. **Gradyanı küçültmez.** Sigmoid'in türevi en çok 0,25'tir. Sekiz katmanda çarpılırsa 0,25⁸ ≈ 0,000015 olur. ReLU'nun pozitif bölgede türevi 1'dir.
3. **Ucuzdur.** Tek karşılaştırma yapar.

## Adım adım

Girdi [−2; 0,5; 3] ve üst katmandan gelen gradyan [0,1; 0,4; −0,2] olsun.

- İleri: [0; 0,5; 3]
- Geri: gradyan × türev = [0,1·0; 0,4·1; −0,2·1] = [0; 0,4; −0,2]

Negatif girdi bu örnek için öğrenme sinyali almaz.

```python
import torch

x = torch.tensor([-2.0, 0.5, 3.0], requires_grad=True)
torch.relu(x).backward(torch.tensor([0.1, 0.4, -0.2]))
print(x.grad)  # tensor([ 0.0000,  0.4000, -0.2000])
```

## Projedeki yeri

Sıra `Conv → BatchNorm → ReLU` biçimindedir. BatchNorm dağılımı sıfır çevresine getirir. Böylece değerlerin bir kısmı geçer, bir kısmı kesilir. Kaiming başlatmasındaki 2 çarpanı da ReLU'nun yarıya indirdiği ikinci momenti telafi eder.

## Ölü nöron

Bir nöron tüm örneklerde negatif kalırsa gradyanı hep 0 olur ve güncellenmez. Çok yüksek öğrenme oranı buna yol açabilir. `gradient-check` komutu her parametrenin gradyan normunu yazdırır. Tümüyle sıfır bir satır uyarı işaretidir.

## Sık yapılan hatalar

- Son katmana ReLU koymak. Negatif logitler kaybolur.
- Sıfır aktivasyonu hata sanmak. Seyreklik beklenen bir sonuçtur.

## Kendinizi sınayın

1. ReLU(−7) ve oradaki türev nedir?
2. BatchNorm ReLU'dan önce olmasa ve tüm değerler negatif olsa ne olurdu?

<details><summary>Yanıtlar</summary>

1. İkisi de 0. 2. Çıktı ve gradyan sıfırlanır, katman bu grupta öğrenemez.
</details>

[Max pooling](44_max_pooling.md)
