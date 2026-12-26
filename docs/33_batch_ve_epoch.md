# 33 · Batch ve epoch

Bir **batch** birlikte işlenen örnek grubudur. **Batch size** bu grupta hedeflenen örnek sayısıdır. Bir **epoch** eğitim kümesi üzerinden bir geçiştir. İleride bir CNN eğitilirken ağırlıkların ne zaman güncelleneceği ayrıca seçilecektir.

## Pilotla hesaplayalım

4.550 eğitim örneğini 32'şer gruplarsak 142 × 32 = 4.544 örnek tam gruplara girer. Son grupta 6 örnek kalır.

| Ayar | Grup sayısı | Son grup | Kullanılan örnek |
|---|---:|---:|---:|
| drop_last=False | 143 | 6 | 4.550 |
| drop_last=True | 142 | 32 | 4.544 |

Tek bir tam CHW grubunun görüntü dizisi 32 × 3 × 64 × 64 × 4 = 1.572.864 bayt, yani 1,5 MiB tutar. Etiketler ayrıca 32 × 8 = 256 bayt yer kaplar. Bu hesap geçici dizileri, gelecekteki modelin belleğini ve ara katmanlarını içermez.

## Her geçişte ne değişir?

Epoch numarası hem örnek sırasının hem artırma seçimlerinin üretilmesinde kullanılır. Aynı örneğe aynı sürüm, tohum, epoch ve görünüm numarası verilirse aynı ortamda aynı sonuç alınır. Farklı numara yeni seçim olanağı sağlar. Değişmeden geçme olasılığı nedeniyle sonucun mutlaka farklı olması gerekmez.

```python
for epoch in range(2):
    for images, labels in train.batches(32, epoch=epoch):
        print(images.shape, labels.shape)
        break
```

Bu örnekte yalnızca ilk gruplar okunur. Model ağırlıkları güncellenmez. Faz 5 deneyindeki iki görünüm de iki eğitim epoch'u anlamına gelmez.

[Veri yükleme hattı](34_veri_yukleme_pipeline.md)
