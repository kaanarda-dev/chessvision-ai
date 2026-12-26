# 62 · Precision, recall ve F1

Bir sınıf için:

- **Precision** (kesinlik): "at" dediklerimizin ne kadarı gerçekten at? `TP / (TP + FP)`
- **Recall** (duyarlılık): gerçek atların ne kadarını bulduk? `TP / (TP + FN)`
- **F1:** ikisinin harmonik ortalaması. `2TP / (2TP + FP + FN)`

## Elle örnek

75 gerçek beyaz atın 60'ı bulunsun, 20 başka taşa da yanlışlıkla "beyaz at" densin:

- Precision = 60/80 = 0,750
- Recall = 60/75 = 0,800
- F1 = 120/(120 + 20 + 15) = 0,774

Harmonik ortalama düşük olana yakındır. Precision 1,0 ve recall 0,1 ise F1 0,55 değil 0,182 olur.

## Makro ve ağırlıklı ortalama

**Makro F1**, sınıf F1'lerinin düz ortalamasıdır. Her sınıf eşit sayılır. **Ağırlıklı F1** örnek sayısıyla ağırlıklandırır. Gerçek bir tahtada karelerin çoğu boştur. Her kareye "boş" diyen bir model başlangıç konumunda %50 doğruluk alır, ama makro F1'i çok düşüktür. Bizim doğrulama bölümümüzde her sınıftan 75 kare olduğundan iki ortalama eşittir.

Model seçiminde ilk ölçüt olarak makro F1 bu nedenle belirlendi.

## Gerçek kayıtlardan örnek

Deney C, 9. epoch: doğruluk %79,08, makro F1 0,7312. 975 karenin 204'ü yanlış.

| Grup | Kare | Recall | Kaçırılan |
|---|---:|---:|---:|
| Beyaz taş | 450 | %54,7 | 204 |
| Siyah taş | 450 | %100 | 0 |
| Boş | 75 | %100 | 0 |

Tek bir doğruluk sayısı hataların **tamamının beyaz taşlarda** olduğunu gizlerdi. Aynı epoch'ta B'nin zayıf grubu da beyazdı (%65,3). Ancak A'da 4. epoch'ta siyah daha zayıftı (%46,9, beyaz %56,2), B'de 11. epoch'ta siyah %81,8 ve beyaz %100'dü. Yani geçici düşüşler tek bir renge bağlı değildir.

Seçilen modellerde 13 sınıfın hepsinde precision, recall ve F1 1,000'dir. Sınıf başına 75 kare olduğundan bir hata recall'u 1,33 puan değiştirirdi.

```python
from chessvision.ml.training.metrics import confusion_matrix, summarize

result = summarize(confusion_matrix([0, 0, 0, 1], [0, 0, 1, 1]))
print(result["accuracy"], round(result["macro_f1"], 4))  # 0.75 0.7333
```

## Tanımsız durum

Model bir sınıfı hiç tahmin etmezse precision 0/0 olur. Kod bunu 0 sayar. Böylece sorunlu model ödüllendirilmez.

## Kendinizi sınayın

1. FP'yi azaltmak için model daha çekingen davranırsa recall nasıl değişir?
2. Precision = recall = 0,8 ise F1 kaçtır?

<details><summary>Yanıtlar</summary>

1. Genellikle azalır, çünkü emin olunmayan gerçek örnekler de kaçırılır. 2. 0,8.
</details>

[Confusion matrix](63_confusion_matrix.md)
